"""Pure-PyTorch drop-in shim for the `fla` (flash-linear-attention) symbols that
LLaDA3.0-Air-Preview's `modeling_llada3_moe_vl.py` imports at module import time.

Why this exists
---------------
The official modeling file does, at top level::

    from fla.ops.simple_gla.fused_recurrent import fused_recurrent_simple_gla
    from fla.ops.simple_gla.chunk import chunk_simple_gla
    ...
    from fla.modules import FusedRMSNormGated, ShortConvolution
    from fla.ops.kda import chunk_kda, fused_recurrent_kda
    from fla.ops.utils.index import prepare_cu_seqlens_from_mask, prepare_lens_from_mask
    from fla.utils import tensor_cache

`fla` implements its KDA / convolution / gated-RMSNorm kernels in Triton.  On this
machine (Windows + ROCm gfx1151) there is no Triton, and `fla.ops.__init__` eagerly
imports Triton, so even `import fla.ops.kda` fails before any weights are touched.

This shim provides *behaviorally equivalent* pure-PyTorch implementations for the
symbols used by the model, and can be injected into `sys.modules` so the official
modeling file imports cleanly without `fla` / Triton installed.

Semantics mirror fla-core 0.6.2:
  * KDA gate (use_gate_in_kernel=True):
      lower_bound is None : g = -exp(A_log) * softplus(g + dt_bias)
      lower_bound is set  : g = lower_bound * sigmoid(exp(A_log) * (g + dt_bias))
  * q/k L2 normalization (use_qk_l2norm_in_kernel=True), eps = 1e-6
  * beta sigmoid only when use_beta_sigmoid_in_kernel=True (modeling already applies sigmoid)
  * ShortConvolution: depthwise causal Conv1d, cache shape [N, D, W] (oldest -> newest)
  * FusedRMSNormGated: y = rmsnorm(x) * weight * act(g)
  * KDA recurrence / chunk reference adapted from fla/ops/kda/naive.py (MIT,
    Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li).

This module deliberately does not import anything from `fla`.
"""

from __future__ import annotations

import math
import sys
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "install",
    "chunk_kda",
    "fused_recurrent_kda",
    "naive_recurrent_kda",
    "naive_chunk_kda",
    "ShortConvolution",
    "FusedRMSNormGated",
    "prepare_cu_seqlens_from_mask",
    "prepare_lens_from_mask",
    "tensor_cache",
]


# --------------------------------------------------------------------------- #
# KDA gate / l2norm
# --------------------------------------------------------------------------- #
def kda_gate(
    g: torch.Tensor,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = None,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Torch equivalent of fla's fused_kda_gate (gate.py)."""
    H, K = g.shape[-2:]
    gf = g.float()
    if dt_bias is not None:
        gf = gf + dt_bias.float().view(H, K)
    if A_log is not None:
        a = A_log.float().view(H, 1).exp()
    else:
        a = 1.0
    if lower_bound is not None:
        out = lower_bound * torch.sigmoid(a * gf)
    else:
        out = -(a * F.softplus(gf))
    return out.to(output_dtype)


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)
    return (xf * rstd).to(dtype)


# --------------------------------------------------------------------------- #
# KDA naive references (pure torch, adapted from fla/ops/kda/naive.py, MIT)
# --------------------------------------------------------------------------- #
def naive_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
):
    """q,k: [B,T,H,K]; v: [B,T,HV,V]; g: [B,T,HV,K] (log decay); beta: [B,T,HV]."""
    dtype = v.dtype
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    G = HV // H
    if scale is None:
        scale = K ** -0.5

    q, k, v, g, beta = (x.to(torch.float) for x in (q, k, v, g, beta))
    q = q.repeat_interleave(G, dim=2) * scale
    k = k.repeat_interleave(G, dim=2)

    S = k.new_zeros(B, HV, K, V)
    if initial_state is not None:
        S = S + initial_state.float()
    o = torch.zeros_like(v)
    for i in range(T):
        q_i, k_i, v_i, g_i, b_i = q[:, i], k[:, i], v[:, i], g[:, i], beta[:, i]
        S = S * g_i[..., None].exp()
        pred = (k_i[..., None] * S).sum(-2)
        S = S + torch.einsum("b h k, b h v -> b h k v", b_i[..., None] * k_i, v_i - pred)
        o[:, i] = torch.einsum("b h k, b h k v -> b h v", q_i, S)
    if not output_final_state:
        S = None
    return o.to(dtype), S


def naive_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
):
    """Chunked reference; requires T % chunk_size == 0 (otherwise callers fall back to recurrent)."""
    dtype = v.dtype
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    G = HV // H
    BT = chunk_size
    NT = T // BT
    assert T % BT == 0
    if scale is None:
        scale = K ** -0.5

    q, k, v, g, beta = [x.to(torch.float) for x in (q, k, v, g, beta)]
    q = q.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4)  # [B,H,NT,BT,K]
    k = k.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4)
    v = v.reshape(B, NT, BT, HV, V).permute(0, 3, 1, 2, 4)  # [B,HV,NT,BT,V]
    g = g.reshape(B, NT, BT, HV, K).permute(0, 3, 1, 2, 4)  # [B,HV,NT,BT,K]
    beta = beta.reshape(B, NT, BT, HV).permute(0, 3, 1, 2)  # [B,HV,NT,BT]
    q = q.repeat_interleave(G, dim=1) * scale
    k = k.repeat_interleave(G, dim=1)
    g = g.cumsum(-2)

    mask = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=0)
    A = torch.zeros(*g.shape[:-1], BT, dtype=torch.float, device=q.device)
    for i in range(BT):
        k_i = k[..., i, :]
        g_i = g[..., i : i + 1, :]
        A[..., i] = torch.einsum("... c d, ... d -> ... c", k * (g - g_i).exp(), k_i)
    A = A * beta[..., None]
    A = -A.masked_fill(mask, 0)
    for i in range(1, BT):
        A[..., i, :i] = A[..., i, :i].clone() + (A[..., i, :, None].clone() * A[..., :, :i].clone()).sum(-2)
    A = (A + torch.eye(BT, dtype=torch.float, device=q.device)) * beta[..., None, :]

    w = A @ (g.exp() * k)
    u = A @ v

    S = k.new_zeros(B, HV, K, V)
    if initial_state is not None:
        S = S + initial_state.float()
    o = torch.zeros_like(v)
    mask = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(NT):
        q_i, k_i, u_i = q[:, :, i], k[:, :, i], u[:, :, i]
        g_i, w_i = g[:, :, i], w[:, :, i]
        Aqk = torch.zeros(B, HV, BT, BT, dtype=torch.float, device=q.device)
        for j in range(BT):
            k_j = k[:, :, i, j]
            g_j = g[:, :, i, j : j + 1, :]
            Aqk[..., j] = torch.einsum("... c d, ... d -> ... c", q_i * (g_i - g_j).exp(), k_j)
        Aqk = Aqk.masked_fill(mask, 0)
        v_i = u_i - w_i @ S
        o[:, :, i] = (q_i * g_i.exp()) @ S + Aqk @ v_i
        S = S * g_i[:, :, -1].exp().unsqueeze(-1)
        wdecay = (g_i[:, :, -1:] - g_i).exp() * k_i  # [B,HV,BT,K]
        S = S + wdecay.transpose(-1, -2) @ v_i
    if not output_final_state:
        S = None
    o = o.permute(0, 2, 3, 1, 4).reshape(B, NT * BT, HV, V)  # [B,H,NT,BT,V] -> [B,N*BT,H,V]
    return o.to(dtype), S


# --------------------------------------------------------------------------- #
# fla public API adapters
# --------------------------------------------------------------------------- #
def _prep_inputs(
    q, k, v, g, beta, A_log, dt_bias, scale,
    use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel,
    allow_neg_eigval, safe_gate, lower_bound,
):
    if use_qk_l2norm_in_kernel:
        q = l2norm(q)
        k = l2norm(k)
    if use_gate_in_kernel:
        if lower_bound is None and safe_gate:
            raise ValueError("`lower_bound` must be specified when `safe_gate=True` and `use_gate_in_kernel=True`.")
        g = kda_gate(g, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)
    if use_beta_sigmoid_in_kernel:
        beta = torch.sigmoid(beta.float())
        if allow_neg_eigval:
            beta = beta * 2.0
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return q, k, v, g, beta, scale


def _seq_kda(fn, q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens):
    """Apply fn (naive_*_kda) either per batch or per packed sequence."""
    if cu_seqlens is None:
        return fn(q, k, v, g, beta, scale=scale, initial_state=initial_state,
                  output_final_state=output_final_state)
    assert q.shape[0] == 1, "cu_seqlens requires packed input with B=1"
    cu = cu_seqlens.tolist()
    N = len(cu) - 1
    outs = []
    states = []
    for i in range(N):
        s, e = cu[i], cu[i + 1]
        if e <= s:
            continue
        st = initial_state[i : i + 1] if initial_state is not None else None
        o_i, S_i = fn(q[:, s:e], k[:, s:e], v[:, s:e], g[:, s:e], beta[:, s:e],
                      scale=scale, initial_state=st, output_final_state=True)
        outs.append(o_i)
        states.append(S_i)
    o = torch.cat(outs, dim=1)
    S = torch.cat(states, dim=0) if output_final_state else None
    return o, S


def _kda_entry(mode: str, q, k, v, g, beta, scale=None, initial_state=None,
               output_final_state=False, use_qk_l2norm_in_kernel=False,
               use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
               allow_neg_eigval=False, safe_gate=False, lower_bound=None,
               cu_seqlens=None, **kwargs):
    A_log = kwargs.get("A_log")
    dt_bias = kwargs.get("dt_bias")
    q, k, v, g, beta, scale = _prep_inputs(
        q, k, v, g, beta, A_log, dt_bias, scale,
        use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel,
        allow_neg_eigval, safe_gate, lower_bound,
    )
    if initial_state is not None:
        initial_state = initial_state.float()
    T = q.shape[1]
    use_chunk = (mode == "chunk") and (T % 64 == 0) and T > 0
    fn = naive_chunk_kda if use_chunk else naive_recurrent_kda
    o, S = _seq_kda(fn, q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens)
    return o, S


def chunk_kda(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
              use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
              use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, safe_gate=False,
              lower_bound=None, **kwargs):
    return _kda_entry("chunk", q, k, v, g, beta, scale=scale, initial_state=initial_state,
                      output_final_state=output_final_state,
                      use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                      use_gate_in_kernel=use_gate_in_kernel,
                      use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                      allow_neg_eigval=allow_neg_eigval, safe_gate=safe_gate,
                      lower_bound=lower_bound, **kwargs)


def fused_recurrent_kda(q, k, v, g, beta, A_log=None, dt_bias=None, scale=None,
                        initial_state=None, output_final_state=False,
                        use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
                        use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
                        lower_bound=None, safe_gate=False, cu_seqlens=None, **kwargs):
    return _kda_entry("recurrent", q, k, v, g, beta, scale=scale,
                      initial_state=initial_state, output_final_state=output_final_state,
                      use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                      use_gate_in_kernel=use_gate_in_kernel,
                      use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                      allow_neg_eigval=allow_neg_eigval, safe_gate=safe_gate,
                      lower_bound=lower_bound, cu_seqlens=cu_seqlens,
                      A_log=A_log, dt_bias=dt_bias, **kwargs)


# --------------------------------------------------------------------------- #
# ShortConvolution (pure torch depthwise causal conv with state cache)
# --------------------------------------------------------------------------- #
class ShortConvolution(nn.Conv1d):
    def __init__(self, hidden_size: int, kernel_size: int, bias: bool = False,
                 activation: Optional[str] = "silu", backend: Optional[str] = None,
                 device=None, dtype=None, **kwargs):
        super().__init__(in_channels=hidden_size, out_channels=hidden_size,
                         kernel_size=kernel_size, padding=kernel_size - 1,
                         groups=hidden_size, bias=bias, device=device, dtype=dtype)
        self.hidden_size = hidden_size
        self.activation = None
        if activation is not None:
            if activation not in ("silu", "swish"):
                raise ValueError(f"Activation `{activation}` not supported yet.")
            self.activation = activation

    def _conv(self, x: torch.Tensor, cache: Optional[torch.Tensor]):
        B, T, D = x.shape
        W = self.weight.shape[-1]
        if cache is None:
            hist = x.new_zeros(B, W - 1, D)
        else:
            hist = cache[:, :, 1:].transpose(1, 2).to(device=x.device, dtype=x.dtype)
        inp = torch.cat([hist, x], dim=1)  # [B, W-1+T, D]
        y = F.conv1d(inp.transpose(1, 2), self.weight, self.bias, groups=D)  # [B, D, T]
        y = y.transpose(1, 2)
        if self.activation in ("silu", "swish"):
            y = F.silu(y)
        new_cache = inp[:, -W:, :].transpose(1, 2).contiguous()  # [B, D, W]
        return y, new_cache

    def forward(self, x, residual=None, mask=None, cache=None, output_final_state=False,
                cu_seqlens=None, chunk_indices=None, **kwargs):
        if mask is not None:
            x = x * mask.unsqueeze(-1)
        if cu_seqlens is None:
            y, st = self._conv(x, cache)
            S = st if output_final_state else None
            return y, S
        # variable length packed input, B must be 1
        assert x.shape[0] == 1
        cu = cu_seqlens.tolist()
        outs, states = [], []
        for i in range(len(cu) - 1):
            s, e = cu[i], cu[i + 1]
            if e <= s:
                continue
            c_i = cache[i : i + 1] if cache is not None else None
            y_i, st_i = self._conv(x[:, s:e], c_i)
            outs.append(y_i)
            states.append(st_i)
        y = torch.cat(outs, dim=1)
        S = torch.cat(states, dim=0) if output_final_state else None
        return y, S


# --------------------------------------------------------------------------- #
# FusedRMSNormGated
# --------------------------------------------------------------------------- #
class FusedRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, elementwise_affine: bool = True,
                 eps: float = 1e-5, activation: str = "swish",
                 device=None, dtype=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps
        self.activation = activation
        if activation not in ("swish", "silu", "sigmoid"):
            raise ValueError(f"Unsupported activation: {activation}")
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        else:
            self.register_parameter("weight", None)
        self.register_parameter("bias", None)

    def forward(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
        dtype = x.dtype
        xf = x.float()
        gf = g.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = xf * rstd
        if self.weight is not None:
            y = y * self.weight.float()
        if self.activation in ("swish", "silu"):
            y = y * gf * torch.sigmoid(gf)
        else:  # sigmoid
            y = y * torch.sigmoid(gf)
        return y.to(dtype)


# --------------------------------------------------------------------------- #
# helpers imported by the modeling file
# --------------------------------------------------------------------------- #
def prepare_lens_from_mask(mask: torch.Tensor) -> torch.Tensor:
    return mask.sum(dim=-1, dtype=torch.int32)


def prepare_cu_seqlens_from_mask(mask: torch.Tensor, dtype=torch.int32) -> torch.Tensor:
    lens = prepare_lens_from_mask(mask)
    return F.pad(lens.cumsum(dim=0, dtype=dtype), (1, 0))


def tensor_cache(fn):
    """Minimal stand-in for fla.utils.tensor_cache (no memoisation; semantics identical)."""
    return fn


def _unavailable(name: str):
    def _fn(*args, **kwargs):
        raise NotImplementedError(f"{name} is not available in the pure-torch fla shim")
    _fn.__name__ = name
    return _fn


# --------------------------------------------------------------------------- #
# sys.modules injection
# --------------------------------------------------------------------------- #
def install(force: bool = True) -> None:
    """Register pure-torch stand-ins for `fla` in sys.modules.

    After calling this, the official modeling file's imports resolve to the shim
    even when Triton / fla are not installed.
    """
    if not force and "fla" in sys.modules and getattr(sys.modules["fla"], "__fla_shim__", False) is False:
        return

    def mod(name, package=False, **attrs):
        m = types.ModuleType(name)
        if package:
            m.__path__ = []
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    fla = mod("fla", package=True, __fla_shim__=True)
    ops = mod("fla.ops", package=True)
    kda = mod("fla.ops.kda", chunk_kda=chunk_kda, fused_recurrent_kda=fused_recurrent_kda,
              naive_recurrent_kda=naive_recurrent_kda, naive_chunk_kda=naive_chunk_kda,
              fused_kda_gate=kda_gate)
    ops_utils = mod("fla.ops.utils", package=True)
    ops_utils_index = mod("fla.ops.utils.index",
                          prepare_cu_seqlens_from_mask=prepare_cu_seqlens_from_mask,
                          prepare_lens_from_mask=prepare_lens_from_mask)
    simple_gla = mod("fla.ops.simple_gla", package=True)
    sg_rec = mod("fla.ops.simple_gla.fused_recurrent",
                 fused_recurrent_simple_gla=_unavailable("fused_recurrent_simple_gla"))
    sg_chunk = mod("fla.ops.simple_gla.chunk",
                   chunk_simple_gla=_unavailable("chunk_simple_gla"))
    modules = mod("fla.modules", FusedRMSNormGated=FusedRMSNormGated,
                  ShortConvolution=ShortConvolution)
    utils = mod("fla.utils", tensor_cache=tensor_cache)

    fla.ops = ops
    ops.kda = kda
    ops.utils = ops_utils
    ops_utils.index = ops_utils_index
    ops.simple_gla = simple_gla
    simple_gla.fused_recurrent = sg_rec
    simple_gla.chunk = sg_chunk
    fla.modules = modules
    fla.utils = utils
