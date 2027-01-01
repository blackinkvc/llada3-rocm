"""M6: LLaDA3 self-speculative decoding (BD draft preview + causal verify).

Design follows the LLaDA3 reference (SGLang ``asahi/llada3_moe``):

* **Preview (draft)**: fill one block of ``width`` positions with
  ``[pending, MASK, MASK, ...]`` and run the main model read-only in
  bidirectional mode (BiKDA for linear-attention layers, bidirectional
  attention inside the block for MLA layers).  Position 0 (pending token)
  is ignored; positions 1..width-1 give the proposal distribution Q and the
  drafted candidates.

    - KDA: short conv becomes a block-local bidir conv (4 left taps incl.
      current + 3 right taps via ``*_conv1d_right``); two scans: forward
      starts from the committed prefix state, reverse starts from zero and
      reads before updating; outputs are summed in fp32 and rounded to bf16.
      Cache/state is never modified.
    - MLA: block queries attend to all prefix keys and all block keys.

* **Verify (causal target)**: run the block ``[pending, d1..d_{w-1}]``
  causally, recording per-position KDA state snapshots and MLA block KV so
  the cache can be rolled back/advanced to exactly ``accepted + 1`` tokens.

* **Acceptance**: greedy = longest matching draft prefix + argmax bonus;
  sampling = exact speculative rejection sampling against the filtered
  target distribution P and proposal Q ((P-Q)+ residual on first rejection,
  bonus draw on full acceptance).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from . import fla_shim
from .stream_model import StreamingLLaDA3, TrackedCache, import_official

# --------------------------------------------------------------------------
# cache helpers
# --------------------------------------------------------------------------


def _cache_kda(cache, i: int):
    if cache is None or i >= len(cache.layers):
        return None, None
    lay = cache.layers[i]
    rec = lay.keys
    conv = lay.values
    if conv is not None and not isinstance(conv, (tuple, list)):
        conv = None
    return rec, conv


def _cache_mla(cache, i: int):
    if cache is None or i >= len(cache.layers):
        return None, None
    lay = cache.layers[i]
    if lay.keys is None:
        return None, None
    return lay.keys, lay.values


def _conv_hist(conv_state):
    if conv_state is None:
        return None
    return conv_state[:, :, 1:].transpose(1, 2).contiguous()  # [B,3,D]


def _conv_right_weight(rt: StreamingLLaDA3, layer_idx: int, name: str):
    d = getattr(rt, "_ss_conv_right", None)
    if d is None:
        d = {}
        rt._ss_conv_right = d
    key = (layer_idx, name)
    w = d.get(key)
    if w is None:
        w = rt._read(
            f"model.layers.{layer_idx}.attention.{name}_conv1d_right.weight"
        ).float().squeeze(1)  # [D,3] fp32
        w = w.contiguous()
        d[key] = w
    return w


# --------------------------------------------------------------------------
# KDA building blocks (bit-faithful to the official / fla_shim math)
# --------------------------------------------------------------------------


def _kda_decay_beta(attn, x):
    B, T, _ = x.shape
    if attn.no_kda_lora:
        a = attn.f_proj(x)
    else:
        a = attn.f_b_proj(attn.f_a_proj(x))
    b = attn.b_proj(x)
    H, D = attn.num_heads, attn.head_dim
    af = a.reshape(B, T, H, D).float() + attn.dt_bias.float().view(1, 1, H, D)
    rate = attn.A_log.float().exp().view(1, 1, H, 1)
    if attn.lower_bound is None:
        g = -(rate * F.softplus(af))
    else:
        g = attn.lower_bound * torch.sigmoid(rate * af)
    decay = g.exp()
    beta = torch.sigmoid(b.float())  # [B,T,H]
    return decay, beta


def _kda_out_gate(attn, x, B, T, H, D):
    if attn.no_kda_lora:
        g = attn.g_proj(x)
    else:
        g = attn.g_b_proj(attn.g_a_proj(x))
    return g.reshape(B, T, H, D)


def _kda_run(qf, kf, vf, decay, beta, state, *, reverse=False, record=False):
    """One-direction delta-rule scan.

    qf,kf: [B,T,H,K] fp32 (q pre-scaled); vf: [B,T,H,V] fp32;
    decay: [B,T,H,K] (exp of log-gate); beta: [B,T,H].
    Forward: update then read.  Reverse: read then update (block-local suffix).
    """
    B, T, H, K = qf.shape
    V = vf.shape[-1]
    if state is None:
        S = torch.zeros((B, H, K, V), dtype=torch.float32, device=qf.device)
    else:
        S = state.float()
    outs = [None] * T
    snaps = [] if record else None
    order = range(T - 1, -1, -1) if reverse else range(T)
    for t in order:
        q_t = qf[:, t]
        k_t = kf[:, t]
        v_t = vf[:, t]
        g_t = decay[:, t]
        b_t = beta[:, t]
        if reverse:
            outs[t] = (q_t[..., None] * S).sum(-2)
        S = S * g_t[..., None]
        pred = (k_t[..., None] * S).sum(-2)
        S = S + (b_t[..., None, None] * k_t[..., :, None]) * (v_t - pred)[..., None, :]
        if not reverse:
            outs[t] = (q_t[..., None] * S).sum(-2)
        if record:
            snaps.append(S.clone())
    o = torch.stack(outs, dim=1)
    if record:
        if reverse:
            snaps = snaps[::-1]
        return o, torch.stack(snaps, dim=0)  # [T,B,H,K,V]
    return o, S


def _kda_bidir_conv(rt, layer_idx, name, raw, conv_state, w_left):
    B, T, D = raw.shape
    hist = _conv_hist(conv_state)
    if hist is None:
        hist = raw.new_zeros(B, 3, D)
    ext = torch.cat([hist, raw], dim=1)  # [B,3+T,D]
    wf = w_left.reshape(D, 4).float()
    left = torch.zeros(B, T, D, dtype=torch.float32, device=raw.device)
    for j in range(4):
        left = left + ext[:, j:j + T, :].float() * wf[:, j]
    wr = _conv_right_weight(rt, layer_idx, name)
    extr = torch.cat([raw[:, 1:, :], raw.new_zeros(B, 3, D)], dim=1)  # [B,T+2,D]
    right = torch.zeros(B, T, D, dtype=torch.float32, device=raw.device)
    for j in range(3):
        right = right + extr[:, j:j + T, :].float() * wr[:, j]
    return F.silu(left + right).to(raw.dtype)


def _kda_causal_conv(mod, raw, conv_state):
    """Causal depthwise conv with silu, cache [B,D,W] (oldest -> newest).

    Pure-torch equivalent of fla's ShortConvolution (the runtime uses the real
    fla Triton kernels; this helper only runs inside preview/verify scans).
    """
    B, T, D = raw.shape
    W = mod.weight.shape[-1]
    hist = _conv_hist(conv_state)
    if hist is None:
        hist = raw.new_zeros(B, W - 1, D)
    else:
        hist = hist.to(device=raw.device, dtype=raw.dtype)
    inp = torch.cat([hist, raw], dim=1)  # [B,W-1+T,D]
    y = F.conv1d(inp.transpose(1, 2), mod.weight, mod.bias, groups=D).transpose(1, 2)
    if mod.activation in ("silu", "swish"):
        y = F.silu(y)
    new_cache = inp[:, -W:, :].transpose(1, 2).contiguous()
    return y, new_cache


def _conv_state_snapshots(raw, conv_state):
    """State after k=1..T consumed tokens: last 4 of [hist, raw[:k]]."""
    B, T, D = raw.shape
    hist = _conv_hist(conv_state)
    if hist is None:
        hist = raw.new_zeros(B, 3, D)
    full = torch.cat([hist, raw], dim=1)  # [B,3+T,D]
    rows = [full[:, k - 1:k + 3, :].transpose(1, 2).contiguous() for k in range(1, T + 1)]
    return torch.stack(rows, dim=0)  # [T,B,D,4]


def _kda_qk_preview(q, k, H, D, scale):
    """Kernel-style fp32 l2norm (no bf16 round-trip)."""
    B, T, _ = q.shape
    qf = q.reshape(B, T, H, D).float()
    kf = k.reshape(B, T, H, D).float()
    qf = qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6) * scale
    kf = kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
    return qf, kf


def _kda_qk_verify(q, k, H, D, scale):
    """Same l2norm path as fla_shim._prep_inputs (bf16 round-trip)."""
    B, T, _ = q.shape
    qh = q.reshape(B, T, H, D)
    kh = k.reshape(B, T, H, D)
    qf = fla_shim.l2norm(qh).float() * scale
    kf = fla_shim.l2norm(kh).float()
    return qf, kf


def _kda_preview_layer(attn, x, rec_state, conv_state, layer_idx, rt):
    B, T, _ = x.shape
    H, D = attn.num_heads, attn.head_dim
    cq, ck, cv = conv_state if conv_state is not None else (None, None, None)
    q_raw = attn.q_proj(x)
    k_raw = attn.k_proj(x)
    v_raw = attn.v_proj(x)
    q = _kda_bidir_conv(rt, layer_idx, "q", q_raw, cq, attn.q_conv1d.weight)
    k = _kda_bidir_conv(rt, layer_idx, "k", k_raw, ck, attn.k_conv1d.weight)
    v = _kda_bidir_conv(rt, layer_idx, "v", v_raw, cv, attn.v_conv1d.weight)
    decay, beta = _kda_decay_beta(attn, x)
    scale = D ** -0.5
    qf, kf = _kda_qk_preview(q, k, H, D, scale)
    vf = v.reshape(B, T, H, D).float()
    of, _ = _kda_run(qf, kf, vf, decay, beta, rec_state, reverse=False)
    orv, _ = _kda_run(qf, kf, vf, decay, beta, None, reverse=True)
    o = (of + orv).to(v.dtype)
    o = attn.o_norm(o, _kda_out_gate(attn, x, B, T, H, D))
    return attn.o_proj(o.reshape(B, T, H * D))


def _kda_verify_layer(attn, x, rec_state, conv_state):
    B, T, _ = x.shape
    H, D = attn.num_heads, attn.head_dim
    cq, ck, cv = conv_state if conv_state is not None else (None, None, None)
    q_raw = attn.q_proj(x)
    k_raw = attn.k_proj(x)
    v_raw = attn.v_proj(x)
    q, _ = _kda_causal_conv(attn.q_conv1d, q_raw, cq)
    k, _ = _kda_causal_conv(attn.k_conv1d, k_raw, ck)
    v, _ = _kda_causal_conv(attn.v_conv1d, v_raw, cv)
    conv_snaps = (
        _conv_state_snapshots(q_raw, cq),
        _conv_state_snapshots(k_raw, ck),
        _conv_state_snapshots(v_raw, cv),
    )
    decay, beta = _kda_decay_beta(attn, x)
    scale = D ** -0.5
    qf, kf = _kda_qk_verify(q, k, H, D, scale)
    vf = v.reshape(B, T, H, D).float()
    o, rec_snaps = _kda_run(qf, kf, vf, decay, beta, rec_state, record=True)
    o = o.to(v.dtype)
    o = attn.o_norm(o, _kda_out_gate(attn, x, B, T, H, D))
    return attn.o_proj(o.reshape(B, T, H * D)), rec_snaps, conv_snaps


# --------------------------------------------------------------------------
# MLA (gated multi-head latent attention) layers
# --------------------------------------------------------------------------


def _mla_qkv(attn, x, cos, sin, M):
    B, T, _ = x.shape
    nope = attn.qk_nope_head_dim
    rope = attn.qk_rope_head_dim
    if attn.q_lora_rank is None:
        q_states = attn.q_proj(x)
    else:
        q_states = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(x)))
    q_states = q_states.view(B, T, -1, attn.qk_head_dim).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [nope, rope], dim=-1)
    compressed_kv = attn.kv_a_proj_with_mqa(x)
    k_raw, k_rot = torch.split(compressed_kv, [attn.kv_lora_rank, rope], dim=-1)
    k_pass = attn.kv_b_proj(attn.kv_a_layernorm(k_raw)).view(
        B, T, -1, nope + attn.v_head_dim
    ).transpose(1, 2)
    k_pass, value_states = torch.split(k_pass, [nope, attn.v_head_dim], dim=-1)
    k_rot = k_rot.view(B, 1, T, rope)
    if attn.config.rope_interleave:
        q_rot, k_rot = M.apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
    else:
        q_rot, k_rot = M.apply_rotary_pos_emb(q_rot, k_rot, cos, sin)
    k_rot = k_rot.expand(*k_pass.shape[:-1], -1)
    query_states = torch.cat((q_pass, q_rot), dim=-1)
    key_states = torch.cat((k_pass, k_rot), dim=-1)
    return query_states, key_states, value_states


def _mla_finish(attn, x, out, B, T):
    out = out.transpose(1, 2).contiguous()  # [B,T,H,128]
    if attn.g_proj is not None:
        gate = attn.g_proj(x)
        gate = torch.sigmoid(gate.float()).type_as(out)
        if attn.gated_attention_proj_granularity_type == "head_wise":
            out = out * gate[:, :, :, None]
        else:
            out = out * gate.view(B, T, attn.num_heads, attn.v_head_dim)
    return attn.dense(out.reshape(B, T, -1).contiguous())


def _mla_preview_layer(attn, x, cos, sin, cache_kv, M):
    B, T, _ = x.shape
    qs, ks, vs = _mla_qkv(attn, x, cos, sin, M)
    ok, ov = cache_kv
    if ok is not None:
        K = torch.cat([ok, ks], dim=2)
        V = torch.cat([ov, vs], dim=2)
    else:
        K, V = ks, vs
    scores = torch.matmul(qs, K.transpose(2, 3)) * attn.scaling
    w = torch.softmax(scores, dim=-1, dtype=torch.float32).to(qs.dtype)
    out = torch.matmul(w, V)  # [B,H,T,128]
    return _mla_finish(attn, x, out, B, T)


def _mla_verify_layer(attn, x, cos, sin, cache_kv, M):
    B, T, _ = x.shape
    qs, ks, vs = _mla_qkv(attn, x, cos, sin, M)
    ok, ov = cache_kv
    P = 0 if ok is None else ok.shape[2]
    K = torch.cat([ok, ks], dim=2) if ok is not None else ks
    V = torch.cat([ov, vs], dim=2) if ov is not None else vs
    scores = torch.matmul(qs, K.transpose(2, 3)) * attn.scaling
    total = P + T
    qpos = torch.arange(T, device=x.device)[:, None] + P
    kpos = torch.arange(total, device=x.device)[None, :]
    mask = kpos > qpos  # [T,total]
    scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
    w = torch.softmax(scores, dim=-1, dtype=torch.float32).to(qs.dtype)
    out = torch.matmul(w, V)
    return _mla_finish(attn, x, out, B, T), ks, vs


# --------------------------------------------------------------------------
# capped draft-MoE routing (preview only: <= cap experts per block/layer)
# --------------------------------------------------------------------------


def _capped_moe(rt: StreamingLLaDA3, mlp, x, cap: int):
    """Preview-only MoE: at most ``cap`` distinct experts per layer per block."""
    gate = mlp.gate
    topk_idx, topk_weight, router_logits = gate(x)
    B, T, h = x.shape
    logits = router_logits.reshape(B * T, -1).float()
    scores = torch.sigmoid(logits)
    bias = getattr(gate, "expert_bias", None)
    routing = scores + bias.float() if bias is not None else scores
    # aggregate affinity over the whole block -> keep the top ``cap`` experts
    E = scores.shape[-1]
    cap = min(int(cap), E)
    agg = scores.sum(0)
    keep = torch.topk(agg, k=cap, dim=-1, sorted=False).indices
    mask = torch.zeros(E, dtype=torch.bool, device=scores.device)
    mask[keep] = True
    masked = routing.masked_fill(~mask.unsqueeze(0), float("-inf"))
    k = int(rt.config.num_experts_per_tok)
    _, idx = torch.topk(masked, k=k, dim=-1)
    sel = torch.gather(scores, 1, idx)
    w = sel / (sel.sum(-1, keepdim=True) + 1e-20) * float(gate.routed_scaling_factor)
    w = w.to(topk_weight.dtype)
    # ``prune=False``: the preview block only touches ``cap`` experts, so a
    # normal prefill commit would evict the rest of the shared arena.
    y = rt._prefill_moe_layer(mlp, x, idx, w, prune=False)
    if getattr(mlp.config, "num_shared_experts", None) is not None:
        y = y + mlp.shared_experts(x)
    return y


# --------------------------------------------------------------------------
# layer / model pass (shared by preview and verify)
# --------------------------------------------------------------------------


def _ss_layers(rt: StreamingLLaDA3, cache, h, position_ids, mode, width, cap=None):
    M = import_official(rt.meta_dir)
    cos, sin = rt.model.rotary_emb(h, position_ids)
    state = {"kda": {}, "mla": {}} if mode == "verify" else None
    for i, layer in enumerate(rt.layers):
        res = h
        x = layer.input_layernorm(h)
        attn = layer.attention
        if layer.attention_layer_type == "attention":
            ck, cv = _cache_mla(cache, i)
            if mode == "preview":
                y = _mla_preview_layer(attn, x, cos, sin, (ck, cv), M)
            else:
                y, ks, vs = _mla_verify_layer(attn, x, cos, sin, (ck, cv), M)
                state["mla"][i] = (ks, vs)
        else:
            rs, cs = _cache_kda(cache, i)
            if mode == "preview":
                y = _kda_preview_layer(attn, x, rs, cs, i, rt)
            else:
                y, rec_snaps, conv_snaps = _kda_verify_layer(attn, x, rs, cs)
                state["kda"][i] = (rec_snaps, conv_snaps)
        h = res + y
        res = h
        x = layer.post_attention_layernorm(h)
        if cap is not None and mode == "preview" and hasattr(layer.mlp, "_m3_layer_idx"):
            y = _capped_moe(rt, layer.mlp, x, cap)
        else:
            # route multi-token blocks through the fused spec MoE path (M6);
            # ordinary prefill / AR keeps the bit-exact M5 path.
            rt._spec_pass = True
            try:
                out = layer.mlp(x)
            finally:
                rt._spec_pass = False
            y = out[0] if isinstance(out, tuple) else out
        h = res + y.to(res.device)
    h = rt.model.norm(h)
    return h, state


@torch.inference_mode()
def preview_forward(rt: StreamingLLaDA3, cache: TrackedCache, pending_id: int,
                    width: int = 16, cap: Optional[int] = 16,
                    mask_id: Optional[int] = None):
    """Bidirectional read-only draft pass over [pending, MASK, ...]."""
    if mask_id is None:
        mask_id = int(getattr(rt.config, "mask_token_id", 156894))
    dev = rt.device
    prefix = cache.seen
    ids = torch.full((1, width), mask_id, dtype=torch.long, device=dev)
    ids[0, 0] = int(pending_id)
    h = rt.model.word_embeddings(ids)
    pos = torch.arange(prefix, prefix + width, device=dev).unsqueeze(0)
    h, _ = _ss_layers(rt, cache, h, pos, "preview", width, cap=cap)
    return h


@torch.inference_mode()
def verify_forward(rt: StreamingLLaDA3, cache: TrackedCache, tokens,
                   width: Optional[int] = None):
    """Causal target pass over [pending, d1..]; returns (hidden, state)."""
    dev = rt.device
    if not torch.is_tensor(tokens):
        tokens = torch.tensor(tokens, dtype=torch.long)
    if tokens.ndim == 1:
        tokens = tokens.unsqueeze(0)
    tokens = tokens.to(dev)
    if width is None:
        width = tokens.shape[1]
    prefix = cache.seen
    ids = tokens[:, :width]
    h = rt.model.word_embeddings(ids)
    pos = torch.arange(prefix, prefix + width, device=dev).unsqueeze(0)
    h, state = _ss_layers(rt, cache, h, pos, "verify", width, cap=None)
    return h, state


@torch.inference_mode()
def commit_verify(cache: TrackedCache, state, k: int) -> None:
    """Advance the committed cache by ``k`` tokens (1 <= k <= width)."""
    from transformers.cache_utils import DynamicLayer
    for i, (ks, vs) in state["mla"].items():
        while len(cache.layers) <= i:
            cache.layers.append(DynamicLayer())
        lay = cache.layers[i]
        if lay.keys is None:
            lay.keys = ks[:, :, :k].contiguous()
            lay.values = vs[:, :, :k].contiguous()
        else:
            lay.keys = torch.cat([lay.keys, ks[:, :, :k]], dim=2)
            lay.values = torch.cat([lay.values, vs[:, :, :k]], dim=2)
    for i, (rec_snaps, conv_snaps) in state["kda"].items():
        while len(cache.layers) <= i:
            cache.layers.append(DynamicLayer())
        lay = cache.layers[i]
        lay.keys = rec_snaps[k - 1].contiguous()
        lay.values = tuple(c[k - 1].contiguous() for c in conv_snaps)
    cache.seen += k


# --------------------------------------------------------------------------
# draft selection + speculative acceptance
# --------------------------------------------------------------------------


def _filter_logits(logits: torch.Tensor, temperature: float, top_k: int,
                   top_p: float) -> torch.Tensor:
    """Apply temperature + top_k/top_p to logits, return filtered logits (fp32).

    Mirrors ``server.pick_token``'s filtering so the self-spec proposal and
    verify distributions use the same support set as AR sampling.  ``-inf``
    marks the excluded tokens.
    """
    l = logits.float() / float(temperature)
    k = int(top_k or 0)
    if k > 0:
        k = min(k, l.shape[-1])
        thr = torch.topk(l, k, dim=-1).values[..., -1:]
        l = torch.where(l < thr, torch.full_like(l, float("-inf")), l)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        s, idx = torch.sort(l, dim=-1, descending=True)
        p = torch.softmax(s, dim=-1)
        c = torch.cumsum(p, dim=-1)
        keep = (c - p) < float(top_p)
        keep[..., 0] = True
        mask = torch.zeros_like(l, dtype=torch.bool)
        mask.scatter_(-1, idx, keep)
        l = torch.where(mask, l, torch.full_like(l, float("-inf")))
    return l


@torch.inference_mode()
def draft_from_preview(rt: StreamingLLaDA3, hidden: torch.Tensor, greedy: bool = True,
                       temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                       generator=None):
    """Pick draft candidates for the mask positions (1..W-1) of a preview pass.

    Returns ``(draft_ids [W-1] long on device, logits_or_probs [W-1, V] float)``.
    In sampling mode the second value is the proposal distribution Q (fp32
    softmax at ``temperature``); in greedy mode it is the raw logits.
    """
    logits = rt.logits(hidden[:, 1:, :]).float()[0]  # [W-1, V]
    if greedy:
        return logits.argmax(-1), logits
    l = _filter_logits(logits, temperature, top_k, top_p)
    q = torch.softmax(l, dim=-1)
    idx = torch.multinomial(q.cpu(), 1, generator=generator).squeeze(-1).to(logits.device)
    return idx, q.cpu()


@torch.inference_mode()
def accept_verify(logits_v: torch.Tensor, draft_ids: torch.Tensor,
                  q_dist: Optional[torch.Tensor], greedy: bool = True,
                  temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                  generator=None):
    """Speculative acceptance against the causal verify logits [W, V].

    Returns ``(a, seq)`` where ``a`` drafts were accepted and ``seq`` has
    ``a + 1`` tokens: the accepted drafts plus the correction/bonus token.
    """
    logits = logits_v.float().reshape(-1, logits_v.shape[-1])  # [W, V]
    W = logits.shape[0]
    d = draft_ids.tolist()
    if greedy:
        amax = logits.argmax(-1).tolist()
        a = 0
        while a < W - 1 and int(d[a]) == int(amax[a]):
            a += 1
        return a, list(d[:a]) + [int(amax[a])]
    l = _filter_logits(logits, temperature, top_k, top_p)
    p_all = torch.softmax(l, dim=-1).cpu()
    if q_dist is None:
        q_dist = p_all[:W - 1]
    u = torch.rand(W - 1, generator=generator).tolist()
    out = []
    for i in range(W - 1):
        di = int(d[i])
        p = p_all[i]
        q = q_dist[i]
        ratio = float(p[di] / q[di].clamp_min(1e-30)) if float(q[di]) > 0 else 0.0
        if u[i] < min(1.0, ratio):
            out.append(di)
            continue
        resid = (p - q).clamp_min(0.0)
        s = float(resid.sum())
        if s > 1e-12:
            t = int(torch.multinomial(resid / s, 1, generator=generator))
        else:
            t = int(torch.multinomial(p, 1, generator=generator))
        out.append(t)
        return i, out
    bonus = int(torch.multinomial(p_all[W - 1], 1, generator=generator))
    out.append(bonus)
    return W - 1, out


@torch.inference_mode()
def self_spec_generate(rt: StreamingLLaDA3, prompt_ids: Sequence[int],
                       new_tokens: int = 64, width: int = 16, cap: Optional[int] = 16,
                       greedy: bool = True, temperature: float = 1.0, top_k: int = 0,
                       top_p: float = 1.0, seed: int = 0):
    """Generate ``new_tokens`` tokens with self-speculative decoding.

    Invariant: ``cache`` holds all committed tokens before the pending token;
    each round runs one read-only bidirectional preview (draft) and one causal
    verify pass, then commits ``pending + accepted drafts`` into the cache and
    emits ``a + 1`` new tokens (drafts + correction/bonus).
    """
    prompt_ids = [int(t) for t in prompt_ids]
    cache = TrackedCache()
    if len(prompt_ids) > 1:
        _, cache = rt.forward_step(torch.tensor([prompt_ids[:-1]], dtype=torch.long), cache)
    pending = prompt_ids[-1]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    emitted: List[int] = []
    rounds: List[int] = []
    while len(emitted) < new_tokens:
        ph = preview_forward(rt, cache, pending, width=width, cap=cap)
        draft_ids, q_dist = draft_from_preview(rt, ph, greedy=greedy,
                                               temperature=temperature, top_k=top_k,
                                               top_p=top_p, generator=gen)
        inp = torch.cat([torch.tensor([[pending]], dtype=torch.long, device=draft_ids.device),
                         draft_ids.view(1, -1)], dim=1)
        vh, state = verify_forward(rt, cache, inp, width=width)
        vlogits = rt.logits(vh).float()[0]
        a, seq = accept_verify(vlogits, draft_ids, q_dist, greedy=greedy,
                               temperature=temperature, top_k=top_k, top_p=top_p,
                               generator=gen)
        commit_verify(cache, state, 1 + a)
        emitted.extend(int(t) for t in seq)
        pending = int(seq[-1])
        rounds.append(int(a))
    total_emitted = sum(r + 1 for r in rounds)
    passes = 2 * len(rounds)
    stats = {
        "rounds": len(rounds),
        "passes": passes,
        "accepts": rounds,
        "mean_accept": (sum(rounds) / len(rounds)) if rounds else 0.0,
        "emitted_total": total_emitted,
        "tpf": (total_emitted / passes) if passes else 0.0,
        "tpf_last": ((rounds[-1] + 1) / 2.0) if rounds else 0.0,
        "width": width,
        "cap": cap,
        "greedy": greedy,
    }
    return emitted[:new_tokens], stats
