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

        _TRITON_KERNELS = (triton, _unpack_g32_kernel)
    return _TRITON_KERNELS


def gpu_unpack_g32(packed: torch.Tensor, scales: torch.Tensor, group: int = GROUP,
                   out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Fused GPU unpack: packed [rows, cols/2] uint8 + scales [rows, cols/g] fp16 -> bf16 [rows, cols].

    Requires contiguous inputs on a CUDA/ROCm device.  Falls back to
    :func:`unpack_matrix` when Triton is unavailable.
    """
    rows, half = packed.shape
    cols = half * 2
    if out is None:
        out = torch.empty((rows, cols), dtype=torch.bfloat16, device=packed.device)
    try:
        triton, kernel = _get_triton_kernels()
    except Exception:  # noqa: BLE001
        return unpack_matrix(packed, scales, group, dtype=torch.bfloat16)
    grid = (rows, triton.cdiv(cols, 512))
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
                q = tl.where(nib > 7, nib - 16, nib).to(tl.float32)
                sc = tl.load(s_row + (cols // GROUP)).to(tl.float32)
                w = (q * sc).to(tl.bfloat16).to(tl.float32)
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
                num_warps: int = 4) -> torch.Tensor:
    """Fused W4 dequant-GEMV for ``ne = slots.numel()`` experts at once.

    ``rec_u8`` is the uint8 arena (record bytes), ``rec_f16`` the same buffer
    viewed as float16 (for the scales).  ``x`` is [K] (shared_x) or [ne, K];
    ``out`` is bf16 [ne, rows].  Weights are rounded to bf16 before the
    multiply, same as unpack-then-F.linear; accumulation is fp32.
    """
    triton, kernel = _get_triton_gemv()
    ne = int(slots.numel())
    kernel[(ne, rows)](x, rec_u8, rec_f16, slots, out,
                       ROWS=rows, K=k, GROUP=group, EB=eb, POFF=poff, SOFF=soff,
                       SHARED_X=shared_x, X_STRIDE=k if not shared_x else 0,
                       BLOCK_K=block_k, num_warps=int(num_warps))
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
                experts: int = 512) -> dict:
    mats = []
    off = 0
    for name, r, c in MATRICES:
        rows = inter if r == "inter" else hidden
        cols = inter if c == "inter" else hidden
        if cols % group:
            raise ValueError(f"{name}: cols={cols} not divisible by group={group}")
        pbytes = rows * (cols // 2)
        sbytes = rows * (cols // group) * 2
        mats.append({
            "name": name, "rows": rows, "cols": cols,
            "packed_off": off, "packed_bytes": pbytes,
            "scales_off": off + pbytes, "scales_bytes": sbytes,
        })
        off += pbytes + sbytes
    return {"hidden": hidden, "inter": inter, "group": group, "experts": experts,
            "matrices": mats, "expert_bytes": off}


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
    buf = bytearray()
    for m in layout["matrices"]:
        key = f"model.layers.{layer}.mlp.experts.{e}.{m['name']}.weight"
        w = sw.tensor(key).to(device)
        if tuple(w.shape) != (m["rows"], m["cols"]):
            raise ValueError(f"{key}: shape {tuple(w.shape)} != {(m['rows'], m['cols'])}")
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
    out = {}
    g = layout["group"]
    for m in layout["matrices"]:
        rows, cols = m["rows"], m["cols"]
        pb = rec[m["packed_off"]:m["packed_off"] + m["packed_bytes"]]
        sb = rec[m["scales_off"]:m["scales_off"] + m["scales_bytes"]]
        packed = torch.frombuffer(bytearray(pb), dtype=torch.uint8).reshape(rows, cols // 2)
        scales = torch.frombuffer(bytearray(sb), dtype=torch.float16).reshape(rows, cols // g)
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
