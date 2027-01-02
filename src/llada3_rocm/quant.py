"""W4 g32 symmetric quantization (4.5 bit/weight) for the routed experts.

Format (per expert, fixed byte record inside one file per layer)
---------------------------------------------------------------
* symmetric, group size 32 along ``in_features``: one fp16 scale per 32 weights
  (``scale = amax / 7``); int4 two's-complement in [-8, 7], packed two per
  uint8, **low nibble = even column, high nibble = odd column**.
* record = gate_proj, up_proj, down_proj, each as
  ``packed [rows, cols//2] uint8`` followed by ``scales [rows, cols//32] fp16``.
  With hidden=2560, inter=768, group=32 every matrix is 1,105,920 bytes and an
  expert is 3,317,760 bytes (BF16 was 11,796,480).
* one file per layer: ``q4/layer_XX.q4`` = 512 expert records back to back
  (1.70 GB), plus ``q4/meta.json`` describing the layout.  Reading expert E of
  layer L is ``seek(E * expert_bytes); read(expert_bytes)``.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

import torch

GROUP = 32
QMAX = 7
MATRICES = (("gate_proj", "inter", "hidden"), ("up_proj", "inter", "hidden"), ("down_proj", "hidden", "inter"))


# --------------------------------------------------------------------------
# matrix <-> packed bytes
# --------------------------------------------------------------------------
def pack_matrix(w: torch.Tensor, group: int = GROUP) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[rows, cols]`` matrix (any float dtype) -> (packed uint8, scales fp16)."""
    if w.dim() != 2:
        raise ValueError(f"expected 2-D matrix, got {tuple(w.shape)}")
    rows, cols = w.shape
    if cols % group:
        raise ValueError(f"cols={cols} not divisible by group={group}")
    x = w.float().reshape(rows, cols // group, group)
    scale = (x.abs().amax(-1) / QMAX).clamp(min=1e-6)  # [rows, cols//group]
    q = torch.round(x / scale.unsqueeze(-1)).clamp(-8, 7).to(torch.int8).reshape(rows, cols)
    u = (q & 0x0F).to(torch.uint8)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return packed, scale.to(torch.float16).contiguous()


def unpack_matrix(packed: torch.Tensor, scales: torch.Tensor, group: int = GROUP,
                  dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Inverse of :func:`pack_matrix`."""
    rows = packed.shape[0]
    cols = packed.shape[1] * 2
    lo = (packed & 0x0F).to(torch.int8)
    hi = ((packed >> 4) & 0x0F).to(torch.int8)
    q = torch.stack([lo, hi], dim=-1).reshape(rows, cols)
    q = torch.where(q > 7, q - 16, q).to(torch.float32)
    w = q.reshape(rows, cols // group, group) * scales.float().unsqueeze(-1)
    return w.reshape(rows, cols).to(dtype)


# --------------------------------------------------------------------------
# M19: asymmetric W4 g32 ("w4g32_asym"): per-group min/max affine grid with a
# 4-bit zero point.  Record = packed + scales + zp (zp packed two per byte,
# low nibble = even group).  Measured on real experts: SQNR 20.25 -> 22.2 dB
# (+1.94 dB) for +2.8% bytes (4.625 vs 4.5 bit/weight); see docs/M19_REPORT.md.
# --------------------------------------------------------------------------
def pack_matrix_asym(w: torch.Tensor, group: int = GROUP
                     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [rows, cols] -> (packed uint8, scales fp16 [rows,G], zp uint8 [rows,ceil(G/2)]).

    Per group: unsigned 4-bit codes ``q`` in [0, 15] with
    ``x ~= (q - zp) * scale``.  Scale is first ``(max-min)/15`` with
    ``zp = round(-min/scale)``, then refined by least squares and a small
    multiplicative search (the same idea as k-quant's per-block scale search).
    """
    if w.dim() != 2:
        raise ValueError(f"expected 2-D matrix, got {tuple(w.shape)}")
    rows, cols = w.shape
    if cols % group:
        raise ValueError(f"cols={cols} not divisible by group={group}")
    G = cols // group
    x = w.float().reshape(rows, G, group)
    mn = x.amin(-1, keepdim=True)
    mx = x.amax(-1, keepdim=True)
    sc = ((mx - mn) / 15.0).clamp(min=1e-6)
    zp = torch.round(-mn / sc).clamp(0, 15)           # [rows, G, 1] float
    q = (torch.round(x / sc) + zp).clamp(0, 15)
    # least-squares scale for the chosen codes
    qm = q - zp
    denom = (qm * qm).sum(-1, keepdim=True).clamp(min=1e-9)
    sc = ((qm * x).sum(-1, keepdim=True) / denom).clamp(min=1e-6)
    best_q = None
    best_sc = None
    best_err = None
    for f in (0.97, 0.985, 1.0, 1.015, 1.03):
        s = (sc * f).clamp(min=1e-6)
        qf = (torch.round(x / s) + zp).clamp(0, 15)
        err = (((qf - zp) * s - x) ** 2).mean(-1, keepdim=True)
        if best_err is None:
            best_err, best_q, best_sc = err, qf, s
        else:
            m = err < best_err
            best_err = torch.where(m, err, best_err)
            best_q = torch.where(m, qf, best_q)
            best_sc = torch.where(m, s, best_sc)
    q = best_q.to(torch.uint8).reshape(rows, G, group)
    sc = best_sc.squeeze(-1).to(torch.float16).contiguous()   # [rows, G]
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).reshape(rows, cols // 2).contiguous()
    zpu = zp.squeeze(-1).to(torch.uint8)                        # [rows, G]
    if G % 2:
        zpu = torch.cat([zpu, torch.zeros(rows, 1, dtype=torch.uint8, device=w.device)], dim=1)
    zp_packed = (zpu[:, 0::2] | (zpu[:, 1::2] << 4)).contiguous()
    return packed, sc, zp_packed


def unpack_matrix_asym(packed: torch.Tensor, scales: torch.Tensor, zp: torch.Tensor,
                       group: int = GROUP, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Inverse of :func:`pack_matrix_asym`."""
    rows = packed.shape[0]
    cols = packed.shape[1] * 2
    G = cols // group
    lo = (packed & 0x0F).to(torch.int16)
    hi = ((packed >> 4) & 0x0F).to(torch.int16)
    q = torch.stack([lo, hi], dim=-1).reshape(rows, G, group)
    zlo = (zp & 0x0F).to(torch.int16)
    zhi = ((zp >> 4) & 0x0F).to(torch.int16)
    z = torch.stack([zlo, zhi], dim=-1).reshape(rows, -1)[:, :G].to(torch.float32)
    w = (q.to(torch.float32) - z.unsqueeze(-1)) * scales.float().unsqueeze(-1)
    return w.reshape(rows, cols).to(dtype)


# --------------------------------------------------------------------------
# Triton fused unpack (optional; gfx1151 via triton-windows)
# --------------------------------------------------------------------------
_TRITON_KERNELS = None


def _get_triton_kernels():
    global _TRITON_KERNELS
    if _TRITON_KERNELS is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _unpack_g32_kernel(packed_ptr, scales_ptr, out_ptr, C, n_groups, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            cb = tl.program_id(1)
            cols = cb * BLOCK + tl.arange(0, BLOCK)
            mask = cols < C
            byte = tl.load(packed_ptr + row * (C // 2) + cols // 2, mask=mask)
            nib = tl.where(cols % 2 == 0, byte & 0x0F, (byte >> 4) & 0x0F).to(tl.int32)
            q = tl.where(nib > 7, nib - 16, nib).to(tl.float32)
            sc = tl.load(scales_ptr + row * n_groups + cols // 32, mask=mask).to(tl.float32)
            tl.store(out_ptr + row * C + cols, (q * sc).to(tl.bfloat16), mask=mask)

        @triton.jit
        def _unpack_g32_asym_kernel(packed_ptr, scales_ptr, zp_ptr, out_ptr, C, n_groups,
                                    ZPB, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            cb = tl.program_id(1)
            cols = cb * BLOCK + tl.arange(0, BLOCK)
            mask = cols < C
            byte = tl.load(packed_ptr + row * (C // 2) + cols // 2, mask=mask)
            q = tl.where(cols % 2 == 0, byte & 0x0F, (byte >> 4) & 0x0F).to(tl.float32)
            gi = cols // 32
            zb = tl.load(zp_ptr + row * ZPB + gi // 2, mask=mask)
            z = tl.where((gi & 1) == 0, zb & 0x0F, (zb >> 4) & 0x0F).to(tl.float32)
            sc = tl.load(scales_ptr + row * n_groups + gi, mask=mask).to(tl.float32)
            tl.store(out_ptr + row * C + cols, ((q - z) * sc).to(tl.bfloat16), mask=mask)

        _TRITON_KERNELS = (triton, _unpack_g32_kernel, _unpack_g32_asym_kernel)
    return _TRITON_KERNELS


def gpu_unpack_g32(packed: torch.Tensor, scales: torch.Tensor, group: int = GROUP,
                   out: Optional[torch.Tensor] = None,
                   zp: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Fused GPU unpack: packed [rows, cols/2] uint8 + scales [rows, cols/g] fp16 -> bf16 [rows, cols].

    When ``zp`` ([rows, ceil(g/2)] uint8, M19 asym format) is given, decodes
    ``(q - zp) * scale`` instead of the two's-complement symmetric code.
    Requires contiguous inputs on a CUDA/ROCm device.  Falls back to
    :func:`unpack_matrix` / :func:`unpack_matrix_asym` when Triton is unavailable.
    """
    rows, half = packed.shape
    cols = half * 2
    if out is None:
        out = torch.empty((rows, cols), dtype=torch.bfloat16, device=packed.device)
    try:
        triton, kernel, kernel_asym = _get_triton_kernels()
    except Exception:  # noqa: BLE001
        if zp is not None:
            return unpack_matrix_asym(packed, scales, zp, group, dtype=torch.bfloat16)
        return unpack_matrix(packed, scales, group, dtype=torch.bfloat16)
    grid = (rows, triton.cdiv(cols, 512))
    if zp is not None:
        kernel_asym[grid](packed, scales, zp, out, cols, cols // group,
                          int(zp.shape[1]), BLOCK=512)
    else:
        kernel[grid](packed, scales, out, cols, cols // group, BLOCK=512)
    return out


_TRITON_GEMV = None


def _get_triton_gemv():
    global _TRITON_GEMV
    if _TRITON_GEMV is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _w4_gemv_kernel(
            x_ptr, rec_ptr, sc_ptr, slot_ptr, out_ptr,
            ROWS: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr,
            EB: tl.constexpr, POFF: tl.constexpr, SOFF: tl.constexpr,
            SHARED_X: tl.constexpr, X_STRIDE: tl.constexpr,
            BLOCK_K: tl.constexpr,
            ZOFF: tl.constexpr, ZPB: tl.constexpr,
        ):
            """y[e, row] = dot(x[e], bf16(dequant(rec[slot[e]], row))) in fp32."""
            e = tl.program_id(0)
            row = tl.program_id(1)
            slot = tl.load(slot_ptr + e)
            base = slot * EB
            p_row = rec_ptr + base + POFF + row * (K // 2)
            s_row = sc_ptr + slot * (EB // 2) + (SOFF // 2) + row * (K // GROUP)
            if SHARED_X:
                x_row = x_ptr
            else:
                x_row = x_ptr + e * X_STRIDE
            acc = tl.zeros([BLOCK_K], dtype=tl.float32)
            for k0 in tl.static_range(0, K, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                pb = tl.load(p_row + (cols // 2))
                nib = tl.where((cols & 1) == 0, pb & 0x0F, (pb >> 4) & 0x0F).to(tl.int32)
                sc = tl.load(s_row + (cols // GROUP)).to(tl.float32)
                if ZPB > 0:
                    gi = cols // GROUP
                    zb = tl.load(rec_ptr + base + ZOFF + row * ZPB + gi // 2)
                    z = tl.where((gi & 1) == 0, zb & 0x0F, (zb >> 4) & 0x0F).to(tl.float32)
                    w = (nib.to(tl.float32) - z) * sc
                else:
                    q = tl.where(nib > 7, nib - 16, nib).to(tl.float32)
                    w = q * sc
                w = w.to(tl.bfloat16).to(tl.float32)
                xv = tl.load(x_row + cols).to(tl.float32)
                acc += w * xv
            y = tl.sum(acc, axis=0)
            tl.store(out_ptr + e * ROWS + row, y.to(tl.bfloat16))

        _TRITON_GEMV = (triton, _w4_gemv_kernel)
    return _TRITON_GEMV


def gpu_w4_gemv(x: torch.Tensor, rec_u8: torch.Tensor, rec_f16: torch.Tensor,
                slots: torch.Tensor, out: torch.Tensor, *,
                rows: int, k: int, group: int, eb: int, poff: int, soff: int,
                shared_x: bool = True, block_k: int = 256,
                num_warps: int = 4, zoff: int = 0, zpb: int = 0) -> torch.Tensor:
    """Fused W4 dequant-GEMV for ``ne = slots.numel()`` experts at once.

    ``rec_u8`` is the uint8 arena (record bytes), ``rec_f16`` the same buffer
    viewed as float16 (for the scales).  ``x`` is [K] (shared_x) or [ne, K];
    ``out`` is bf16 [ne, rows].  Weights are rounded to bf16 before the
    multiply, same as unpack-then-F.linear; accumulation is fp32.
    ``zoff``/``zpb`` (M19 asym format): byte offset and per-row byte length of
    the packed 4-bit zero points inside the record; ``zpb=0`` selects the
    symmetric two's-complement code.
    """
    triton, kernel = _get_triton_gemv()
    ne = int(slots.numel())
    if zpb:
        assert zpb == (k // group + 1) // 2, (zpb, k, group)
    else:
        zoff = 0
    kernel[(ne, rows)](x, rec_u8, rec_f16, slots, out,
                       ROWS=rows, K=k, GROUP=group, EB=eb, POFF=poff, SOFF=soff,
                       SHARED_X=shared_x, X_STRIDE=k if not shared_x else 0,
                       BLOCK_K=block_k, ZOFF=int(zoff), ZPB=int(zpb),
                       num_warps=int(num_warps))
    return out


# --------------------------------------------------------------------------
# M21.2: grouped W4 GEMM for prefill MoE (expert-major)
# --------------------------------------------------------------------------
_TRITON_W4_GEMM = None


def _get_triton_w4_gemm():
    global _TRITON_W4_GEMM
    if _TRITON_W4_GEMM is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _w4_grouped_gemm_kernel(
            x_ptr, rec_ptr, sc_ptr, slot_ptr, start_ptr, end_ptr, out_ptr,
            ROWS: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr,
            EB: tl.constexpr, POFF: tl.constexpr, SOFF: tl.constexpr,
            ZOFF: tl.constexpr, ZPB: tl.constexpr,
            BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, TILE_T: tl.constexpr,
        ):
            """Y[a_e:b_e, row] = X[a_e:b_e] @ dequant(W4[slot[e], row])^T.

            One program computes a ``[TILE_T x BLOCK_N]`` output tile of expert
            ``program_id(0)``: the weight tile is read once and dequantised to
            bf16 in registers, then reused across the TILE_T token rows of that
            expert via a tensor-core dot.  No bf16 copy of the expert is ever
            written to global memory (the M21.1 unpack path wrote 3 x 26 MB per
            expert for ~14 rows of tokens).
            """
            e = tl.program_id(0)
            nb = tl.program_id(1)
            tb = tl.program_id(2)
            a = tl.load(start_ptr + e)
            b = tl.load(end_ptr + e)
            n_r = b - a
            t0 = tb * TILE_T
            if t0 < n_r:
                ts = t0 + tl.arange(0, TILE_T)
                tmask = ts < n_r
                slot = tl.load(slot_ptr + e).to(tl.int64)
                base = slot * EB
                nrows = nb * BLOCK_N + tl.arange(0, BLOCK_N)
                rmask = nrows < ROWS
                acc = tl.zeros([TILE_T, BLOCK_N], dtype=tl.float32)
                for k0 in range(0, K, BLOCK_K):
                    cols = k0 + tl.arange(0, BLOCK_K)
                    half = cols >> 1
                    gi = cols // GROUP
                    pb = tl.load(rec_ptr + base + POFF + nrows[:, None] * (K // 2) + half[None, :],
                                 mask=rmask[:, None], other=0)
                    nib = tl.where((cols[None, :] & 1) == 0, pb & 0x0F, (pb >> 4) & 0x0F).to(tl.int32)
                    sc = tl.load(sc_ptr + slot * (EB // 2) + (SOFF // 2)
                                 + nrows[:, None] * (K // GROUP) + gi[None, :],
                                 mask=rmask[:, None], other=0.0).to(tl.float32)
                    if ZPB > 0:
                        zb = tl.load(rec_ptr + base + ZOFF + nrows[:, None] * ZPB + (gi[None, :] >> 1),
                                     mask=rmask[:, None], other=0)
                        z = tl.where((gi[None, :] & 1) == 0, zb & 0x0F, (zb >> 4) & 0x0F).to(tl.float32)
                        w = (nib.to(tl.float32) - z) * sc
                    else:
                        q = tl.where(nib > 7, nib - 16, nib).to(tl.float32)
                        w = q * sc
                    w = w.to(tl.bfloat16)
                    xt = tl.load(x_ptr + (a + ts[:, None]) * K + cols[None, :],
                                 mask=tmask[:, None], other=0.0)
                    acc += tl.dot(xt, tl.trans(w))
                out_ptrs = out_ptr + (a + ts[:, None]) * ROWS + nrows[None, :]
                tl.store(out_ptrs, acc.to(tl.bfloat16), mask=tmask[:, None] & rmask[None, :])

        _TRITON_W4_GEMM = (triton, _w4_grouped_gemm_kernel)
    return _TRITON_W4_GEMM


def w4_grouped_gemm_supported() -> bool:
    """True when the M21.2 grouped W4 GEMM Triton kernel can be compiled."""
    try:
        _get_triton_w4_gemm()
        return True
    except Exception:  # noqa: BLE001
        return False


def gpu_w4_grouped_gemm(x: torch.Tensor, rec_u8: torch.Tensor, rec_f16: torch.Tensor,
                        slots: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor,
                        out: torch.Tensor, *, rows: int, k: int, group: int, eb: int,
                        poff: int, soff: int, zoff: int = 0, zpb: int = 0,
                        max_r: Optional[int] = None, block_n: int = 32, block_k: int = 64,
                        tile_t: int = 32, num_warps: int = 4) -> torch.Tensor:
    """M21.2 grouped W4 GEMM: for each batch entry ``i`` compute
    ``out[starts[i]:ends[i], :] = x[starts[i]:ends[i]] @ dequant(rec[slots[i]])^T``.

    ``x`` is bf16 ``[P, k]`` with rows grouped by expert; ``starts``/``ends``
    (int32 ``[ne]``) are absolute row spans in ``x`` and ``out``; ``rec_u8``/
    ``rec_f16`` is the packed record buffer (arena slots or a staging block) and
    ``slots[i]`` the record index inside it.  ``zoff``/``zpb`` select the M19
    asymmetric code (``zpb > 0``) or the symmetric two's complement code.
    Weights are rounded to bf16 before the multiply (same as unpack-then-linear).
    """
    triton, kernel = _get_triton_w4_gemm()
    ne = int(slots.numel())
    if ne == 0:
        return out
    if zpb:
        assert zpb == (k // group + 1) // 2, (zpb, k, group)
    else:
        zoff = 0
    if max_r is None:
        max_r = int((ends - starts).max().item())
    if max_r <= 0:
        return out
    grid = (ne, triton.cdiv(rows, block_n), triton.cdiv(max_r, tile_t))
    kernel[grid](x, rec_u8, rec_f16, slots, starts, ends, out,
                 ROWS=rows, K=k, GROUP=group, EB=eb, POFF=poff, SOFF=soff,
                 ZOFF=int(zoff), ZPB=int(zpb), BLOCK_N=block_n, BLOCK_K=block_k,
                 TILE_T=tile_t, num_warps=int(num_warps))
    return out


# --------------------------------------------------------------------------
# Triton fused RMSNorm (M18: replaces the 7-op torch LLaDA3MoeRMSNorm chain)
# --------------------------------------------------------------------------
_TRITON_RMS = None


def _get_triton_rms():
    global _TRITON_RMS
    if _TRITON_RMS is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, D, eps, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            offs = tl.arange(0, BLOCK)
            mask = offs < D
            x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            var = tl.sum(x * x, axis=0) / D
            rstd = tl.rsqrt(var + eps)
            yb = (x * rstd).to(tl.bfloat16)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0)
            out = (yb.to(tl.float32) * w.to(tl.float32)).to(tl.bfloat16)
            tl.store(y_ptr + row * D + offs, out, mask=mask)

        _TRITON_RMS = (triton, _rmsnorm_kernel)
    return _TRITON_RMS


def gpu_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float,
                out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """One-kernel RMSNorm: ``(bf16(x * rsqrt(mean(x^2) + eps))) * weight``.

    ``x`` is a contiguous bf16 CUDA tensor ``[..., D]``, ``weight`` bf16 ``[D]``.
    Mirrors the official LLaDA3MoeRMSNorm math (fp32 variance; cast back to
    bf16 before the weight multiply).
    """
    D = int(weight.numel())
    x2 = x.reshape(-1, D)
    if out is None:
        out = torch.empty_like(x2)
    triton, kernel = _get_triton_rms()
    block = triton.next_power_of_2(D)
    kernel[(x2.shape[0],)](x2, weight, out, D, float(eps), BLOCK=block, num_warps=8)
    return out


# --------------------------------------------------------------------------
# Triton int8 (W8) GEMV for the lm_head (M18c)
# --------------------------------------------------------------------------
_TRITON_W8 = None


def _get_triton_w8():
    global _TRITON_W8
    if _TRITON_W8 is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _w8_gemv_kernel(x_ptr, w_ptr, s_ptr, out_ptr, ROWS,
                            K: tl.constexpr, BLOCK_N: tl.constexpr,
                            BLOCK_K: tl.constexpr):
            pid = tl.program_id(0)
            rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
            rmask = rows < ROWS
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k0 in tl.static_range(0, K, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                x = tl.load(x_ptr + cols).to(tl.float32)
                w = tl.load(w_ptr + rows[:, None] * K + cols[None, :],
                            mask=rmask[:, None], other=0).to(tl.float32)
                acc += tl.sum(w * x[None, :], axis=1)
            scale = tl.load(s_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
            tl.store(out_ptr + rows, (acc * scale).to(tl.bfloat16), mask=rmask)

        _TRITON_W8 = (triton, _w8_gemv_kernel)
    return _TRITON_W8


# Row-per-program int8 GEMV: contiguous BLOCK_K loads of one weight row, which
# reaches ~2x the bf16 linear bandwidth on the KDA projection shapes (M19).
_TRITON_W8_ROW = None


def _get_triton_w8_row():
    global _TRITON_W8_ROW
    if _TRITON_W8_ROW is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _w8_row_kernel(x_ptr, w_ptr, s_ptr, out_ptr,
                           K: tl.constexpr, BLOCK_K: tl.constexpr):
            row = tl.program_id(0)
            acc = tl.zeros([BLOCK_K], dtype=tl.float32)
            for k0 in tl.static_range(0, K, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                w = tl.load(w_ptr + row * K + cols).to(tl.float32)
                x = tl.load(x_ptr + cols).to(tl.float32)
                acc += w * x
            s = tl.load(s_ptr + row).to(tl.float32)
            tl.store(out_ptr + row, (tl.sum(acc, axis=0) * s).to(tl.bfloat16))

        _TRITON_W8_ROW = (triton, _w8_row_kernel)
    return _TRITON_W8_ROW


def gpu_w8_gemv_row(x: torch.Tensor, wq: torch.Tensor, scale: torch.Tensor,
                    out: Optional[torch.Tensor] = None, *,
                    block_k: int = 1024, num_warps: int = 4) -> torch.Tensor:
    """y = (wq @ x) * scale for x bf16 [K], wq int8 [ROWS, K] (K power-of-2 multiple of block_k)."""
    rows, k = wq.shape
    if k % block_k:
        raise ValueError(f"K={k} must be a multiple of block_k={block_k}")
    if out is None:
        out = torch.empty((rows,), dtype=torch.bfloat16, device=wq.device)
    triton, kernel = _get_triton_w8_row()
    kernel[(rows,)](x, wq, scale, out, K=k, BLOCK_K=block_k, num_warps=num_warps)
    return out


@torch.no_grad()
def quantize_w8_rowwise(weight: torch.Tensor, chunk: int = 8192) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row absmax int8 quantization of a [ROWS, K] bf16/fp32 matrix.

    Done in row chunks: a single-shot version materialised ~5 GB of fp32
    temporaries (w.float(), .abs(), w/scale, round) which on this UMA APU also
    added ~4.6 GB to the process' host working set (DoD host<=16 GB).  Chunked
    keeps the temporaries <100 MB; the per-row result is identical.
    """
    rows, k = weight.shape
    dev = weight.device
    wq = torch.empty((rows, k), dtype=torch.int8, device=dev)
    scale = torch.empty((rows,), dtype=torch.float32, device=dev)
    for s in range(0, rows, chunk):
        e = min(rows, s + chunk)
        w = weight[s:e].detach().float()
        sc = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        wq[s:e] = torch.round(w / sc[:, None]).clamp(-127, 127).to(torch.int8)
        scale[s:e] = sc
    return wq, scale


def gpu_w8_gemv(x: torch.Tensor, wq: torch.Tensor, scale: torch.Tensor,
                out: Optional[torch.Tensor] = None, *, block_n: int = 8,
                block_k: int = 256, num_warps: int = 4) -> torch.Tensor:
    """y = (wq @ x) * scale, x bf16 [K], wq int8 [ROWS, K], out bf16 [ROWS]."""
    rows, k = wq.shape
    if out is None:
        out = torch.empty((rows,), dtype=torch.bfloat16, device=wq.device)
    triton, kernel = _get_triton_w8()
    grid = (triton.cdiv(rows, block_n),)
    kernel[grid](x, wq, scale, out, rows, K=k, BLOCK_N=block_n,
                 BLOCK_K=block_k, num_warps=num_warps)
    return out


# --------------------------------------------------------------------------
# layout (bytes offsets) for one expert record
# --------------------------------------------------------------------------
def make_layout(hidden: int = 2560, inter: int = 768, group: int = GROUP,
                experts: int = 512, fmt: str = "w4g32") -> dict:
    """Record layout. ``fmt='w4g32'`` (symmetric, M4) or ``'w4g32_asym'`` (M19)."""
    asym = fmt == "w4g32_asym"
    mats = []
    off = 0
    for name, r, c in MATRICES:
        rows = inter if r == "inter" else hidden
        cols = inter if c == "inter" else hidden
        if cols % group:
            raise ValueError(f"{name}: cols={cols} not divisible by group={group}")
        pbytes = rows * (cols // 2)
        sbytes = rows * (cols // group) * 2
        m = {
            "name": name, "rows": rows, "cols": cols,
            "packed_off": off, "packed_bytes": pbytes,
            "scales_off": off + pbytes, "scales_bytes": sbytes,
        }
        if asym:
            zbytes = rows * ((cols // group + 1) // 2)
            m["zmin_off"] = off + pbytes + sbytes
            m["zmin_bytes"] = zbytes
            off += pbytes + sbytes + zbytes
        else:
            off += pbytes + sbytes
        mats.append(m)
    return {"hidden": hidden, "inter": inter, "group": group, "experts": experts,
            "format": fmt, "matrices": mats, "expert_bytes": off}


def save_layout(layout: dict, q4_dir: str) -> None:
    os.makedirs(q4_dir, exist_ok=True)
    with open(os.path.join(q4_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(layout, f, indent=2)


def load_layout(q4_dir: str) -> dict:
    with open(os.path.join(q4_dir, "meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# expert <-> record bytes
# --------------------------------------------------------------------------
def quantize_expert(sw, layer: int, e: int, layout: dict, device: str = "cuda") -> bytes:
    """Read expert (layer, e) from BF16 shards, return its quantized record bytes."""
    asym = layout.get("format") == "w4g32_asym"
    buf = bytearray()
    for m in layout["matrices"]:
        key = f"model.layers.{layer}.mlp.experts.{e}.{m['name']}.weight"
        w = sw.tensor(key).to(device)
        if tuple(w.shape) != (m["rows"], m["cols"]):
            raise ValueError(f"{key}: shape {tuple(w.shape)} != {(m['rows'], m['cols'])}")
        if asym:
            p, s, z = pack_matrix_asym(w, layout["group"])
            buf += p.cpu().numpy().tobytes()
            buf += s.cpu().numpy().tobytes()
            buf += z.cpu().numpy().tobytes()
        else:
            p, s = pack_matrix(w, layout["group"])
            buf += p.cpu().numpy().tobytes()
            buf += s.cpu().numpy().tobytes()
    if len(buf) != layout["expert_bytes"]:
        raise AssertionError(f"record size {len(buf)} != {layout['expert_bytes']}")
    return bytes(buf)


def dequant_expert_from_record(rec: bytes, layout: dict,
                               dtype: torch.dtype = torch.bfloat16,
                               device: Optional[str] = None) -> Dict[str, torch.Tensor]:
    """Decode one expert record -> {gate_proj/up_proj/down_proj: tensor [rows, cols]}.

    The unpack runs **on ``device``** when given: unpacking 5.9M weights with
    torch elementwise ops on the CPU costs ~5.7ms, on the GPU ~0.5ms.
    """
    asym = layout.get("format") == "w4g32_asym"
    out = {}
    g = layout["group"]
    for m in layout["matrices"]:
        rows, cols = m["rows"], m["cols"]
        pb = rec[m["packed_off"]:m["packed_off"] + m["packed_bytes"]]
        sb = rec[m["scales_off"]:m["scales_off"] + m["scales_bytes"]]
        packed = torch.frombuffer(bytearray(pb), dtype=torch.uint8).reshape(rows, cols // 2)
        scales = torch.frombuffer(bytearray(sb), dtype=torch.float16).reshape(rows, cols // g)
        if asym:
            zb = rec[m["zmin_off"]:m["zmin_off"] + m["zmin_bytes"]]
            zp = torch.frombuffer(bytearray(zb), dtype=torch.uint8).reshape(rows, -1)
            if device is not None:
                packed, scales, zp = packed.to(device), scales.to(device), zp.to(device)
            out[m["name"]] = unpack_matrix_asym(packed, scales, zp, g, dtype=dtype)
        else:
            if device is not None:
                packed = packed.to(device)
                scales = scales.to(device)
            out[m["name"]] = unpack_matrix(packed, scales, g, dtype=dtype)
    return out


def read_expert_record(path: str, e: int, layout: dict) -> bytes:
    eb = layout["expert_bytes"]
    with open(path, "rb") as f:
        f.seek(e * eb)
        rec = f.read(eb)
    if len(rec) != eb:
        raise IOError(f"{path}: short read for expert {e} ({len(rec)} != {eb})")
    return rec


# --------------------------------------------------------------------------
# whole layer / whole model
# --------------------------------------------------------------------------
def q4_layer_path(q4_dir: str, layer: int) -> str:
    return os.path.join(q4_dir, f"layer_{layer:02d}.q4")


def quantize_layer(layer: int, sw, q4_dir: str, layout: dict, device: str = "cuda",
                   log=print, force: bool = False) -> str:
    """Quantize all routed experts of ``layer`` into ``q4/layer_XX.q4``."""
    os.makedirs(q4_dir, exist_ok=True)
    path = q4_layer_path(q4_dir, layer)
    n = layout["experts"]
    expected = n * layout["expert_bytes"]
    if (not force) and os.path.exists(path) and os.path.getsize(path) == expected:
        log(f"  layer {layer:2d}: exists ({expected/1e9:.2f} GB), skip")
        return path
    tmp = path + ".tmp"
    t0 = __import__("time").time()
    with open(tmp, "wb", buffering=1024 * 1024) as f:
        for e in range(n):
            f.write(quantize_expert(sw, layer, e, layout, device=device))
            if (e + 1) % 128 == 0:
                el = __import__("time").time() - t0
                log(f"  layer {layer:2d}: {e+1}/{n} experts  {el:.1f}s  ({(e+1)/el:.1f} exp/s)")
    if os.path.getsize(tmp) != expected:
        raise IOError(f"{tmp}: size {os.path.getsize(tmp)} != {expected}")
    os.replace(tmp, path)
    log(f"  layer {layer:2d}: done {expected/1e9:.2f} GB in {__import__('time').time()-t0:.1f}s -> {path}")
    return path


def quantize_model(sw, layers, q4_dir: str, layout: dict, device: str = "cuda",
                   log=print, force: bool = False) -> None:
    save_layout(layout, q4_dir)
    for L in layers:
        quantize_layer(L, sw, q4_dir, layout, device=device, log=log, force=force)
