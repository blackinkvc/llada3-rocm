"""M3 runtime: router-first, layer-streaming AR forward on the real LLaDA3.0-Air weights.

Design
------
* The model tree is the **official** HuggingFace implementation
  (``weights/meta/modeling_llada3_moe_vl.py``) instantiated on the ``meta``
  device: zero memory, exact same module names / math / forward code.
* Every weight stays on disk (``ShardedWeights``: safetensors header -> seek ->
  read only the requested byte range).  Nothing is materialised until needed:

  - when decoder layer *i* is about to run, its non-expert tensors
    (attention / norms / router ``gate`` / shared expert) are read from the
    shard into the module, and dropped back to ``meta`` right after the layer
    returns (``release_after_layer``);
  - MoE layers are **router-first**: ``gate`` runs on the hidden states first,
    then only the experts selected by the router (top-8) are read from disk
    (LRU cache, ``expert_cache`` entries).  The other ~504 experts of the
    layer are never touched.

* ``TrackedCache`` is a ``DynamicCache`` whose ``get_seq_length`` reports the
  number of tokens actually seen.  The official forward asks
  ``get_seq_length(layer_idx=5)`` (the first MLA layer), which is fine for the
  full 42-layer model but breaks when ``layers`` is truncated to the shards
  downloaded so far (shard 1 -> layers 0..2, no MLA layer at all).
"""
from __future__ import annotations

import copy
import importlib
import os
import sys
import time
import types
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # package import
    from .weights import ShardedWeights
    from . import quant as _quant
    from .runtime_config import RuntimeConfig
except ImportError:  # direct sys.path use (probe scripts)
    import os

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from llada3_rocm.weights import ShardedWeights  # type: ignore
    from llada3_rocm import quant as _quant  # type: ignore
    from llada3_rocm.runtime_config import RuntimeConfig  # type: ignore


DEFAULT_META_DIR = r"C:/LLaDA3-ROCm/weights/meta"
DEFAULT_SHARD_DIR = r"C:/LLaDA3-ROCm/weights/nonexpert"


# --------------------------------------------------------------------------
# official modeling import (relative imports -> needs a package stub)
# --------------------------------------------------------------------------
def import_official(meta_dir: str = DEFAULT_META_DIR):
    pkg_name = "llada3_official"
    if pkg_name in sys.modules:
        return sys.modules[f"{pkg_name}.modeling_llada3_moe_vl"]
    if meta_dir not in sys.path:
        sys.path.insert(0, meta_dir)
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [meta_dir]
    sys.modules[pkg_name] = pkg
    return importlib.import_module(f"{pkg_name}.modeling_llada3_moe_vl")


def load_text_config(meta_dir: str = DEFAULT_META_DIR, attn_implementation: str = "eager"):
    M = import_official(meta_dir)
    cfg = M.LLaDA3MoeVLConfig.from_pretrained(meta_dir)
    tc = copy.deepcopy(cfg.text_config)
    # eager -> model.forward builds the 4D additive causal mask via
    # _prepare_4d_causal_attention_mask; the MLA path always calls
    # eager_attention_forward anyway, so sdpa would give us no speed-up but a
    # mask that is None on prefill.
    tc._attn_implementation = attn_implementation
    return tc


# --------------------------------------------------------------------------
# cache with explicit token counter
# --------------------------------------------------------------------------
from transformers.cache_utils import DynamicCache  # noqa: E402


class TrackedCache(DynamicCache):
    """DynamicCache whose seq length is the number of tokens fed so far."""

    def __init__(self):
        super().__init__()
        self.seen = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:  # noqa: ARG002
        return self.seen


# --------------------------------------------------------------------------
# meta <-> device helpers
# --------------------------------------------------------------------------
def to_meta(module: nn.Module) -> None:
    """Replace every parameter of ``module`` (recursively) by an empty meta tensor."""
    for sub in module.modules():
        for name, p in list(sub._parameters.items()):
            if p is not None and p.device.type != "meta":
                sub._parameters[name] = nn.Parameter(
                    torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False
                )


class StreamStats:
    def __init__(self):
        self.t0 = time.time()
        self.bytes_read = 0
        self.reads = 0
        self.expert_bytes = 0
        self.expert_reads = 0
        self.layer_loads = 0
        self.layer_releases = 0
        self.expert_hits = 0
        self.expert_misses = 0
        self.per_layer_experts: Dict[int, set] = {}

    def snapshot(self) -> dict:
        mem = {}
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            mem = {
                "gpu_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
        hits = self.expert_hits
        misses = self.expert_misses
        total = hits + misses
        return {
            "elapsed_s": round(time.time() - self.t0, 3),
            "gb_read": round(self.bytes_read / 1e9, 3),
            "reads": self.reads,
            "expert_gb": round(self.expert_bytes / 1e9, 3),
            "expert_reads": self.expert_reads,
            "layer_loads": self.layer_loads,
            "layer_releases": self.layer_releases,
            "expert_hits": hits,
            "expert_misses": misses,
            "hit_rate": round(hits / total, 4) if total else None,
            "unique_experts_per_layer": {k: len(v) for k, v in sorted(self.per_layer_experts.items())},
            **mem,
        }


# --------------------------------------------------------------------------
# router-first MoE forward (bound onto each official SparseMoeBlock instance)
# --------------------------------------------------------------------------
class _Q4Reader:
    """Thread pool reading q4 expert records into pinned buffers.

    One record is 3.32MB; a single python thread tops out around 2GB/s on C:
    (per-call latency bound), 8 threads reach ~15GB/s, and a pinned->GPU copy
    runs at ~50-75GB/s (unified memory) versus 10GB/s for pageable memory.
    Each worker keeps its own ``FileIO`` handle (thread-local), so ``readinto``
    fills the pinned tensor memory directly (no intermediate bytes object).
    """

    def __init__(self, workers: int = 8):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        self._ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="q4read")
        self._local = threading.local()

    def _fh(self, path: str):
        fhs = getattr(self._local, "fhs", None)
        if fhs is None:
            fhs = self._local.fhs = {}
        fh = fhs.get(path)
        if fh is None:
            fh = fhs[path] = open(path, "rb", buffering=0)
        return fh

    def _read_range(self, path: str, offset: int, dst) -> None:
        fh = self._fh(path)
        fh.seek(offset)
        got = 0
        ln = len(dst)
        while got < ln:
            n = fh.readinto(dst[got:])
            if not n:
                raise IOError(f"short read {path}@{offset}")
            got += n

    def submit(self, path: str, experts: List[int], expert_bytes: int,
               pinned: torch.Tensor) -> list:
        """Start reading ``experts[i]`` into ``pinned[i*eb:(i+1)*eb]``; returns futures."""
        specs = [(e * expert_bytes, i * expert_bytes, expert_bytes)
                 for i, e in enumerate(experts)]
        return self.submit_ranges(path, specs, pinned)

    def submit_ranges(self, path: str, specs: list, pinned: torch.Tensor) -> list:
        """Read arbitrary ``(file_offset, dst_offset, length)`` ranges from ``pinned``.

        Splitting one expert record across several ranges lets a small number of
        misses saturate the drive with the whole pool (one 3.3MB read per thread
        is latency-bound at ~1.9GB/s; 8 threads reach ~15GB/s).
        """
        buf = memoryview(pinned.numpy())
        futs = []
        for off, dst_off, ln in specs:
            futs.append(self._ex.submit(self._read_range, path, off,
                                        buf[dst_off:dst_off + ln]))
        return futs


def _expert_mlp(exp, flat: torch.Tensor, lim) -> torch.Tensor:
    """Inline LLaDA3MoeMLP.forward for one expert (same ops, same order)."""
    gate = F.silu(F.linear(flat, exp.gate_proj.weight))
    up = F.linear(flat, exp.up_proj.weight)
    if lim is not None:
        gate = gate.clamp(max=lim)
        up = up.clamp(min=-lim, max=lim)
    return F.linear(gate * up, exp.down_proj.weight)


def _stream_moe_forward(self, hidden_states):
    """Router-first streaming MoE.

    Same math / accumulation order as the official ``forward + moe_infer`` (kept
    for ``patch_moe=False``), but:
    * one device->host copy of ``topk_idx`` per layer (instead of unique +
      numpy syncs), used both to pick the experts to materialise and to group
      tokens per expert;
    * the per-expert dispatch is done on the host numpy arrays with tiny
      gather / index puts, so the GPU queue never stalls mid-layer;
    * prefill (n_tok > 1) on a W4 q4 store uses the expert-major path
      (:meth:`StreamingLLaDA3._prefill_moe_layer`): parallel reads into pinned
      memory, batched H2D, inline GPU unpack + MLP per expert.
    """
    identity = hidden_states
    bsz, seq_len, h = hidden_states.shape
    _t0 = time.perf_counter()
    topk_idx, topk_weight, router_logits = self.gate(hidden_states)  # router-first
    pool = self._m3_pool
    li = self._m3_layer_idx
    rt = pool.rt
    prof = getattr(rt, "_moe_prof", None)  # optional host-time breakdown (M18 probes)
    if prof is not None:
        prof["gate"] += time.perf_counter() - _t0
    n_tok, k = topk_idx.shape
    if (n_tok > 1 and getattr(rt, "spec_fused_moe", False)
            and getattr(rt, "_spec_pass", False)
            and rt.arena is not None and rt.q4_dir is not None
            and n_tok <= int(getattr(rt, "spec_max_tokens", 32))):
        y = rt._spec_moe_layer(self, hidden_states, topk_idx, topk_weight)
        if self.config.num_shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y, (router_logits.view(bsz, seq_len, -1), topk_idx.view(bsz, seq_len, -1))
    if n_tok > 1 and rt.prefill_expert_major and rt.q4_dir is not None:
        y = rt._prefill_moe_layer(self, hidden_states, topk_idx, topk_weight)
        if self.config.num_shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y, (router_logits.view(bsz, seq_len, -1), topk_idx.view(bsz, seq_len, -1))

    if prof is not None:
        _ts = time.perf_counter()
    idx_cpu = topk_idx.cpu().numpy()
    if prof is not None:
        prof["sync"] += time.perf_counter() - _ts
    flat = hidden_states.reshape(-1, h)
    if n_tok == 1:
        # decode fast path: every selected expert sees the same single token, so
        # no per-expert gather index tensors (== no tiny H2D copies per expert).
        order = idx_cpu[0].tolist()  # k distinct expert ids, in k order
        exps = self.experts
        lim = self.expert_swiglu_limit
        uniq = list(dict.fromkeys(order))
        out_by_e = {}
        arena = getattr(rt, "arena", None)
        outs = None
        if arena is not None:
            k_exp = int(rt.config.num_experts_per_tok)
            if (getattr(rt, "use_expert_graph", False) and len(uniq) == k_exp
                    and flat.dtype == torch.bfloat16):
                # M5f: all-hit/miss bookkeeping on the host, then a captured CUDA
                # graph runs the 8 packed experts (gather -> unpack -> MLP).
                hit_e = []
                miss_e = []
                for e in uniq:
                    if arena.lookup(li, e) < 0:
                        miss_e.append(e)
                    else:
                        hit_e.append(e)
                if prof is not None:
                    _tsub = time.perf_counter()
                futs = rt._decode_submit_misses(li, miss_e) if miss_e else None
                if prof is not None:
                    prof["submit"] += time.perf_counter() - _tsub
                for e in hit_e:
                    arena.touch(li, e)
                if (miss_e and hit_e and rt.use_fused_gemv
                        and getattr(rt, "overlap_miss_compute", False)):
                    # M15b: run the hit experts on the GPU while the read threads
                    # fetch the missed records, then replay the misses; the two
                    # partial outputs are re-ordered into routing order (every
                    # expert output is computed identically to the k-expert graph
                    # since gpu_w4_gemv is grid=(n_experts, rows), bit-identical).
                    rows_h = [arena.lookup(li, e) for e in hit_e]
                    rt._run_expert_graph_sub(li, rows_h, flat, lim, 0)
                    rt._decode_load_misses_packed(li, miss_e, futs)
                    rows_m = [arena.lookup(li, e) for e in miss_e]
                    rt._run_expert_graph_sub(li, rows_m, flat, lim, 1)
                    nh = len(hit_e)
                    pos_h = {e: i for i, e in enumerate(hit_e)}
                    pos_m = {e: nh + i for i, e in enumerate(miss_e)}
                    perm = torch.tensor(
                        [pos_h[e] if e in pos_h else pos_m[e] for e in order],
                        dtype=torch.long, device=flat.device)
                    outs = torch.cat([rt._g_y[:nh], rt._g_y2[:len(miss_e)]],
                                     dim=0)[perm]
                else:
                    if miss_e:
                        if prof is not None:
                            _tl = time.perf_counter()
                        rt._decode_load_misses_packed(li, miss_e, futs)
                        if prof is not None:
                            prof["load"] += time.perf_counter() - _tl
                    rows = [arena.lookup(li, e) for e in order]
                    rt._run_expert_graph(li, rows, flat, lim, topk_weight)
                    if rt._expert_graph_fused.get(li, False):
                        # M18a: the graph already produced weighted expert sum
                        # + shared expert (+ add) in one replay -> final MoE y.
                        pool.trim(li)
                        return rt._g_yout, (router_logits.view(bsz, seq_len, -1),
                                             topk_idx.view(bsz, seq_len, -1))
                    outs = rt._g_y  # [k, 1, h]
            else:
                # M5e eager packed path (fallback / non-bf16 / duplicate experts)
                miss_e = []
                hit_slots = {}
                for e in uniq:
                    s = arena.lookup(li, e)
                    if s >= 0:
                        hit_slots[e] = s
                    else:
                        miss_e.append(e)
                futs = rt._decode_submit_misses(li, miss_e) if miss_e else None
                for e, s in hit_slots.items():
                    arena.touch(li, e)
                    out_by_e[e] = rt._packed_expert_mlp(li, s, flat, lim)
                if miss_e:
                    out_by_e.update(rt._decode_finish_misses_packed(li, miss_e, futs, flat, lim))
                outs = torch.stack([out_by_e[e] for e in order], dim=0)  # [k, 1, h]
        elif rt.q4_dir is not None and rt.decode_batched_load:
            # M5c: split this layer's k experts into hits (compute right away
            # from the arena) and misses; the misses' 3.3MB records are read in
            # parallel into pinned memory *while* the hit experts run on the
            # GPU, then one pinned->GPU block copy + GPU unpack materialises
            # them (same bf16 weights -> bit-identical to per-expert loading).
            miss_e = []
            for e in uniq:
                if pool.is_loaded(li, e):
                    pool.touch(li, e)
                    out_by_e[e] = _expert_mlp(exps[e], flat, lim)
                else:
                    miss_e.append(e)
            if miss_e:
                futs = rt._decode_submit_misses(li, miss_e)
                for e in miss_e:
                    pool.register_miss(li, e)  # weights arrive in _decode_finish_misses
                rt._decode_finish_misses(li, miss_e, futs)
                for e in miss_e:
                    out_by_e[e] = _expert_mlp(exps[e], flat, lim)
        else:
            seen = set()
            for e in order:
                if e not in seen:
                    pool.ensure(li, e)
                    seen.add(e)
            for e in uniq:
                out_by_e[e] = _expert_mlp(exps[e], flat, lim)
        if outs is None:
            outs = torch.stack([out_by_e[e] for e in order], dim=0)  # [k, 1, h]
        y = (outs.type(topk_weight.dtype) * topk_weight.reshape(k, 1, 1)).sum(dim=0).type(flat.dtype)
        y = y.view(bsz, seq_len, h)
        pool.trim(li)
    else:
        uniq = np.unique(idx_cpu)
        for e in uniq.tolist():
            pool.ensure(li, e)
        y = torch.empty((n_tok, k, h), dtype=flat.dtype, device=flat.device)
        dev = flat.device
        for e in uniq.tolist():
            rows, ks = np.nonzero(idx_cpu == e)
            xe = flat[torch.as_tensor(rows, device=dev)]
            ye = self.experts[e](xe)
            y[torch.as_tensor(rows, device=dev), torch.as_tensor(ks, device=dev)] = ye
        y = (y.type(topk_weight.dtype).mul_(topk_weight.unsqueeze(-1)).sum(dim=1)
             .type(flat.dtype).view(bsz, seq_len, h))
        pool.trim(li)
    if self.config.num_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y, (router_logits.view(bsz, seq_len, -1), topk_idx.view(bsz, seq_len, -1))


class ExpertLRU:
    """Materialised router experts, LRU-evicted back to meta.

    Two eviction policies:
    * global (``per_layer_capacity is None``): one LRU over all (layer, expert)
      slots, capacity ``capacity``;
    * per-layer quota (``per_layer_capacity = q``): each MoE layer keeps its own
      LRU of at most ``q`` experts, so a layer's hot set is not evicted by the
      other 39 layers sweeping through the arena every forward.
    """

    def __init__(self, rt: "StreamingLLaDA3", capacity: int,
                 per_layer_capacity: Optional[int] = None):
        self.rt = rt
        self.capacity = max(1, int(capacity))
        self.per_layer_capacity = int(per_layer_capacity) if per_layer_capacity else None
        self.lru: "OrderedDict[tuple, None]" = OrderedDict()
        self.by_layer: Dict[int, "OrderedDict[int, None]"] = {}

    def _prefix(self, layer_idx: int, e: int) -> str:
        return f"model.layers.{layer_idx}.mlp.experts.{e}."

    def is_loaded(self, layer_idx: int, e: int) -> bool:
        return (layer_idx, e) in self.lru

    def ensure(self, layer_idx: int, e: int) -> None:
        key = (layer_idx, e)
        if key in self.lru:
            self.lru.move_to_end(key)
            if self.per_layer_capacity:
                self.by_layer[layer_idx].move_to_end(e)
            self.rt.stats.expert_hits += 1
            return
        if self.rt.q4_dir is not None:
            self.rt._load_expert_q4(layer_idx, e)
        else:
            mod = self.rt.layers[layer_idx].mlp.experts[e]
            self.rt._load_into(mod, self._prefix(layer_idx, e), kind="expert")
        self.register_miss(layer_idx, e)

    def register_miss(self, layer_idx: int, e: int) -> None:
        """Bookkeeping for a miss whose weights were loaded outside ``ensure``."""
        self.rt.stats.expert_misses += 1
        self.rt.stats.per_layer_experts.setdefault(layer_idx, set()).add(e)
        self.lru[(layer_idx, e)] = None
        if self.per_layer_capacity:
            self.by_layer.setdefault(layer_idx, OrderedDict())[e] = None

    def touch(self, layer_idx: int, e: int) -> None:
        """Count a hit on an already-materialised expert (recency update + stats)."""
        self.lru.move_to_end((layer_idx, e))
        if self.per_layer_capacity:
            self.by_layer[layer_idx].move_to_end(e)
        self.rt.stats.expert_hits += 1

    def commit_prefill(self, layer_idx: int, desired_order: List[int],
                       fixed: Optional[List[int]] = None) -> None:
        """After an expert-major prefill layer, keep exactly ``desired_order``.

        ``desired_order`` lists the experts to retain in LRU order (least
        recently / least used first).  Experts of this layer that were
        materialised transiently are not in the pool at all; this only evicts
        stale cached entries and registers the newly kept ones.
        """
        if not self.per_layer_capacity:
            self.trim()
            return
        want = set(desired_order)
        d = self.by_layer.setdefault(layer_idx, OrderedDict())
        for e in list(d.keys()):
            self.lru.pop((layer_idx, e), None)
            if e not in want:
                to_meta(self.rt.layers[layer_idx].mlp.experts[e])
        for e in desired_order:
            self.lru[(layer_idx, e)] = None
            self.lru.move_to_end((layer_idx, e))
        self.by_layer[layer_idx] = OrderedDict((e, None) for e in desired_order)

    def trim(self, layer_idx: Optional[int] = None) -> None:
        """Evict least-recently-used experts down to the capacity/quota.

        Must not run while a forward is still using the experts (a prefill of
        N tokens can touch up to 8N distinct experts); the MoE forward calls
        this right after the experts were consumed.  With a per-layer quota,
        ``layer_idx`` limits the scan to that layer (the only one that grew).
        """
        if self.per_layer_capacity:
            cap = self.per_layer_capacity
            if layer_idx is not None:
                pairs = [(layer_idx, self.by_layer.get(layer_idx))]
            else:
                pairs = list(self.by_layer.items())
            for l, d in pairs:
                if d is None:
                    continue
                while len(d) > cap:
                    ex, _ = d.popitem(last=False)
                    self.lru.pop((l, ex), None)
                    to_meta(self.rt.layers[l].mlp.experts[ex])
            return
        while len(self.lru) > self.capacity:
            (l, ex), _ = self.lru.popitem(last=False)
            to_meta(self.rt.layers[l].mlp.experts[ex])

    def drop_layer(self, layer_idx: int) -> None:
        for key in [k for k in self.lru if k[0] == layer_idx]:
            self.lru.pop(key)
            to_meta(self.rt.layers[layer_idx].mlp.experts[key[1]])
        self.by_layer.pop(layer_idx, None)

    def loaded(self) -> List[tuple]:
        return list(self.lru.keys())


class PackedExpertArena:
    """Per-layer LRU arena of **packed W4** expert records kept on the GPU (M5e).

    A packed record is 3.32MB (vs 11.8MB as unpacked bf16), so the same GPU
    budget holds ~3.5x more experts per layer (208 slots/layer = 27.6GB).
    A hit is unpacked on demand into a small shared scratch (3 bf16 matrices)
    right before the MLP runs; the unpack is the same Triton kernel / same
    bytes as the per-expert loader, so results stay bit-identical.

    Drop-in for :class:`ExpertLRU` on the read path: ``is_loaded`` /
    ``lookup`` / ``touch`` / ``alloc`` / ``commit_prefill`` / ``trim``
    (no-op: eviction happens at ``alloc``/``commit_prefill`` time).
    """

    def __init__(self, rt: "StreamingLLaDA3", per_layer_capacity: int, expert_bytes: int,
                 device: torch.device):
        self.rt = rt
        self.capacity = max(1, int(per_layer_capacity))
        self.per_layer_capacity = self.capacity
        self.eb = int(expert_bytes)
        self.device = device
        self.moe_layers = [i for i, l in enumerate(rt.layers) if hasattr(l.mlp, "experts")]
        self.idx = {l: i for i, l in enumerate(self.moe_layers)}
        # M21.2b: one allocation per layer (208 x 3.3MB = 690MB each).  A single
        # contiguous [40, 208, eb] tensor (27.6GB) measured ~5x slower to read
        # on this box (grouped W4 GEMM on a 690MB batch: 84 ms vs 15.7 ms);
        # 40 separate 690MB allocations read at full speed.
        if getattr(rt.rc, "arena_split", True):
            self.slots = [
                torch.empty((self.capacity, self.eb), dtype=torch.uint8, device=device)
                for _ in self.moe_layers
            ]
        else:
            self.slots = torch.empty((len(self.moe_layers), self.capacity, self.eb),
                                     dtype=torch.uint8, device=device)
        self.by_layer: Dict[int, "OrderedDict[int, int]"] = {l: OrderedDict() for l in self.moe_layers}
        self._free: Dict[int, List[int]] = {l: list(range(self.capacity - 1, -1, -1))
                                            for l in self.moe_layers}
        # M22.2: per-layer "fixed" experts (prompt-adaptive residency).  Fixed
        # experts are never chosen as LRU victims during decode; only the
        # elastic remainder of the pool is evicted.  Set by commit_prefill.
        self.fixed: Dict[int, set] = {l: set() for l in self.moe_layers}
        self.m22_miss_stats = {"miss_evict_fixed_skipped": 0}

    # ---- queries --------------------------------------------------------
    def slot_view(self, layer_idx: int) -> torch.Tensor:
        return self.slots[self.idx[layer_idx]]

    def lookup(self, layer_idx: int, e: int) -> int:
        return self.by_layer[layer_idx].get(e, -1)

    def is_loaded(self, layer_idx: int, e: int) -> bool:
        return e in self.by_layer[layer_idx]

    def loaded(self) -> List[tuple]:
        return [(l, e) for l, d in self.by_layer.items() for e in d]

    # ---- mutations ------------------------------------------------------
    def touch(self, layer_idx: int, e: int) -> None:
        """Recency update + hit stat for an already-present expert."""
        self.by_layer[layer_idx].move_to_end(e)
        self.rt.stats.expert_hits += 1

    def alloc(self, layer_idx: int, e: int, protect=None) -> int:
        """Give ``e`` a slot (counts a miss): free slot, else evict LRU ``not in protect``.

        M22.2: the layer's fixed set (prompt-adaptive residency) is skipped when
        choosing a victim, so only elastic slots are evicted during decode.  If
        every remaining slot is fixed/protected the fixed protection is ignored
        before giving up (e.g. mid-prefill when a new prompt's ``protect`` set
        overlaps an old prompt's fixed set).
        """
        d = self.by_layer[layer_idx]
        if self._free[layer_idx]:
            slot = self._free[layer_idx].pop()
        else:
            fixed = self.fixed.get(layer_idx, ())
            victim = None
            for k in d:
                if (protect is None or k not in protect) and k not in fixed:
                    victim = k
                    break
            if victim is None and fixed:
                for k in d:
                    if protect is None or k not in protect:
                        victim = k
                        break
            if victim is None:
                raise RuntimeError(f"packed arena full of protected experts (layer {layer_idx})")
            slot = d.pop(victim)
        d[e] = slot
        self.rt.stats.expert_misses += 1
        self.rt.stats.per_layer_experts.setdefault(layer_idx, set()).add(e)
        return slot

    def commit_prefill(self, layer_idx: int, desired_order: List[int],
                       fixed: Optional[List[int]] = None) -> None:
        """After an expert-major prefill layer, keep exactly ``desired_order``.

        ``desired_order`` is least-important-first (LRU order: front evicted
        first).  ``fixed`` (M22.2) lists the experts to pin as the layer's
        fixed set; ``None`` keeps the previous fixed set (backward compatible).
        """
        d = self.by_layer[layer_idx]
        want = set(desired_order)
        for e in list(d.keys()):
            if e not in want:
                self._free[layer_idx].append(d.pop(e))
        missing = [e for e in desired_order if e not in d]
        if missing:
            raise RuntimeError(f"packed arena commit: no slot for {missing[:4]}")
        self.by_layer[layer_idx] = OrderedDict((e, d[e]) for e in desired_order)
        if fixed is not None:
            self.fixed[layer_idx] = set(int(e) for e in fixed) & want

    def trim(self, layer_idx: Optional[int] = None) -> None:
        """No-op: the packed arena evicts at alloc/commit time (kept for API parity)."""
        return

    def drop_layer(self, layer_idx: int) -> None:
        d = self.by_layer.get(layer_idx)
        if d is None:
            return
        self._free[layer_idx].extend(d.values())
        self.by_layer[layer_idx] = OrderedDict()
        self.fixed[layer_idx] = set()

    def ensure(self, layer_idx: int, e: int) -> None:
        raise RuntimeError("packed arena: experts are loaded through the packed paths")


def _w8_launch_cfg(rows: int, k: int) -> Tuple[int, int]:
    """Triton W8 row-GEMV launch config for a [rows, k] int8 weight (M19/M22.1).

    Returns ``(block_k, num_warps)`` or ``(0, 0)`` when no power-of-two
    block_k <= 512 divides ``k`` (the kernel needs a static loop bound).
    """
    bk, nw = (512, 2) if rows >= k else (256, 4)
    if k % bk:
        bk = next((b for b in (256, 128, 64, 32) if k % b == 0), 0)
        if not bk:
            return 0, 0
    return bk, nw


class _W8Linear(nn.Module):
    """M19: row-wise int8 weight for single-token decode, bf16 fallback otherwise.

    Replaces an ``nn.Linear`` inside the KDA attention so the six big
    projections (q/k/v/f/g/o) inside the 35 per-layer decode graphs read half
    the bytes: on this APU a cold bf16 ``F.linear`` at M=1 costs 125-144 us per
    4096x2560 / 2560x4096 matrix (146-168 GB/s) while the row-per-program int8
    GEMV takes 44-58 us (182-237 GB/s).  Only the int8 weight + per-row fp32
    scale are kept (frees ~2.2 GB of resident GPU memory); prefill and
    multi-token steps (prefill, self-spec blocks, vision) dequantise on the
    fly and use the regular bf16 linear.
    """

    def __init__(self, wq: torch.Tensor, scale: torch.Tensor, *,
                 block_k: int, num_warps: int):
        super().__init__()
        self.out_features = int(wq.shape[0])
        self.in_features = int(wq.shape[1])
        self.register_buffer("w8", wq)
        self.register_buffer("scale", scale)
        self.block_k = int(block_k)
        self.num_warps = int(num_warps)

    @property
    def weight(self) -> torch.Tensor:
        return self.w8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.in_features
        rows = self.out_features
        if (x.is_cuda and x.dtype == torch.bfloat16
                and x.shape[-1] == k and x.numel() == k):
            xv = x.reshape(-1)
            if not xv.is_contiguous():
                xv = xv.contiguous()
            y = _quant.gpu_w8_gemv_row(xv, self.w8, self.scale,
                                       block_k=self.block_k,
                                       num_warps=self.num_warps)
            return y.view(*x.shape[:-1], rows)
        w = (self.w8.float() * self.scale[:, None]).to(torch.bfloat16)
        return F.linear(x, w, None)


class StreamingLLaDA3:
    """Layer-streaming text-only AR runtime for LLaDA3.0-Air-Preview."""

    def __init__(
        self,
        meta_dir: str = DEFAULT_META_DIR,
        shard_dir: Optional[str] = None,
        layer_limit: Optional[int] = None,
        device: str = "cuda",
        expert_cache: int = 64,
        per_layer_cache: Optional[int] = None,
        release_after_layer: bool = True,
        resident_layers: bool = False,
        patch_moe: bool = True,
        install_hooks: Optional[bool] = None,
        shard_names: Optional[List[str]] = None,
        q4_dir: Optional[str] = None,
        packed_arena: Optional[bool] = None,
        rc: Optional[RuntimeConfig] = None,
    ):
        _t_all = time.perf_counter()
        self.init_timings: Dict[str, float] = {}
        self.rc = RuntimeConfig.from_env() if rc is None else rc
        self.meta_dir = meta_dir
        self.shard_dir = shard_dir or DEFAULT_SHARD_DIR
        self.device = torch.device(device)
        self.stats = StreamStats()
        # Prefer the index that lives next to the shards (the compact "nonexpert"
        # pack has its own weight_map); fall back to the model dir for plain
        # shard directories without an index.
        _idx_dir = self.shard_dir if os.path.exists(
            os.path.join(self.shard_dir, "model.safetensors.index.json")) else meta_dir
        self.sw = ShardedWeights(_idx_dir, shard_dir=self.shard_dir)
        self.q4_dir = q4_dir
        self.q4_layout = _quant.load_layout(q4_dir) if q4_dir is not None else None
        self._q4_fhs: Dict[int, object] = {}
        if self.q4_layout is not None:
            L = self.q4_layout
            self.q4_eb = int(L["expert_bytes"])
            self.q4_group = int(L["group"])
            # M19: "w4g32_asym" records carry a packed 4-bit zero-point block
            # (zmin) after the scales; older "w4g32" records have none.
            self.q4_asym = L.get("format") == "w4g32_asym"
            self._q4_mats = tuple(
                (m["name"] + ".weight", m["packed_off"], m["packed_bytes"],
                 m["scales_off"], m["scales_bytes"],
                 m.get("zmin_off", 0), m.get("zmin_bytes", 0),
                 m.get("rows"), m.get("cols"))
                for m in L["matrices"]
            )
            # (name, poff, pbytes, soff, sbytes, zoff, zpb, rows, cols); zpb is
            # the per-row byte length of the zero-point block (0 when sym).
            self._q4_mats = tuple(
                (n, po, pb, so, sb, zo, (zb // rows if zb else 0), rows, cols)
                for (n, po, pb, so, sb, zo, zb, rows, cols) in self._q4_mats
            )
        self.init_timings["index_q4_layout"] = time.perf_counter() - _t_all
        _t = time.perf_counter()
        self._missing_shards = set()
        if shard_names is not None:
            # explicit shard subset (for partial-weight tests)
            self._allowed = set(shard_names)
        else:
            self._allowed = None

        _t = time.perf_counter()
        tc = load_text_config(meta_dir)
        self.config = tc
        M = import_official(meta_dir)
        with torch.device("meta"):
            model = M.LLaDA3MoeModel(tc)
        if layer_limit is not None:
            model.layers = nn.ModuleList(list(model.layers)[:layer_limit])
        model.eval()  # KDA only runs 'fused_recurrent' in eval mode
        self.model = model
        self.layers = model.layers
        self.num_layers = len(model.layers)
        self.hidden_size = tc.hidden_size
        self.vocab_size = tc.vocab_size

        # resident (tiny) pieces
        self._load_into(model.word_embeddings, "model.word_embeddings.")
        self._load_into(model.norm, "model.norm.")
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False, device="meta")
        self._load_into(self.lm_head, "lm_head.")
        # M18c: per-row int8 lm_head used for single-token (M=1) decode logits.
        # 157184 x 2560 bf16 = 0.805 GB/step (~3.7 ms, bandwidth bound); int8
        # halves it (~1.9 ms).  Profiled: top1 10/10, top5 5/5, mean|dlogit|
        # ~0.011, KL ~1e-4 on real decode hidden states (probe/m18_lmhead_w8.py).
        self._lmhead_w8 = None
        self._lmhead_w8_scale = None
        if (self.rc.lm_head_w8
                and self.device.type == "cuda"
                and self.lm_head.weight.device.type == "cuda"):
            try:
                wq, sc = _quant.quantize_w8_rowwise(self.lm_head.weight)
                self._lmhead_w8, self._lmhead_w8_scale = wq, sc
            except Exception as exc:  # noqa: BLE001
                print(f"[rt] lm_head W8 disabled: {type(exc).__name__}: {exc}", file=sys.stderr)

        # router experts: packed W4 arena (M5e) or unpacked bf16 ExpertLRU
        self.init_timings["meta_emb_lmhead"] = time.perf_counter() - _t
        _t = time.perf_counter()
        if packed_arena is None:
            packed_arena = bool(resident_layers and q4_dir is not None and self.q4_layout is not None)
        self.packed_arena = bool(packed_arena and q4_dir is not None and self.q4_layout is not None)
        if self.packed_arena and per_layer_cache is None:
            per_layer_cache = 208  # 208 x 3.32MB x 40 = 27.6GB packed slots
        if self.packed_arena:
            self.pool = PackedExpertArena(self, per_layer_cache or 208, self.q4_eb, self.device)
            self.arena: Optional[PackedExpertArena] = self.pool
        else:
            self.pool = ExpertLRU(self, expert_cache, per_layer_capacity=per_layer_cache)
            self.arena = None
        # NOTE: both streaming and eager models use the same LRU object type; the
        # eager reference simply pre-fills it (capacity = #experts) so no eviction.
        self.patch_moe = patch_moe
        self.resident_layers = resident_layers
        # M5b: expert-major prefill path (bulk parallel reads + GPU unpack)
        self.prefill_expert_major = True
        self.prefill_chunk = 32
        self._q4_reader: Optional[_Q4Reader] = None
        self._prefill_bufs: List[torch.Tensor] = []
        self._prefill_staging: Optional[torch.Tensor] = None
        self._prefill_scratch: Optional[List[torch.Tensor]] = None
        # M21.2: grouped W4 GEMM prefill (no bf16 unpack of the expert records)
        self._prefill_w4_ok: Optional[bool] = None
        self._prefill_w4_bufs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._prefill_w4_mats: Optional[tuple] = None
        self._prefill_w4_ring: Optional[dict] = None
        # M5c: batched parallel pinned reads for decode misses
        self.decode_batched_load = True
        self._dec_pinned: Optional[torch.Tensor] = None
        self._dec_staging: Optional[torch.Tensor] = None
        # M15c: splits=4 beats 2 on cold NVMe reads (steady 150-token A/B:
        # 2->5.96 tok/s, 3->6.18, 4->6.21; see docs/M15_REPORT.md).
        self._dec_splits = self.rc.dec_splits
        self._reader_workers = self.rc.read_workers
        # M6: fused multi-token MoE (3 Triton GEMVs / layer) for small blocks
        self.spec_fused_moe = True
        self.spec_max_tokens = 32
        self._spec_pass = False
        self._spec_pinned: Optional[torch.Tensor] = None
        self._spec_bufs: Dict[str, object] = {}
        # M5f: captured CUDA graph for the 8-expert packed MLP block
        # M5g: fused W4 dequant-GEMV kernels inside the per-layer graphs
        self.use_expert_graph = True
        self.use_fused_gemv = True
        self._expert_graphs: Dict[object, object] = {}
        self._expert_graphs_torch: Dict[object, object] = {}
        self._g_bufs: bool = False
        # M15b: overlap hit-expert GEMV with the miss disk reads.  When a decode
        # layer has both hits and misses the hits replay first (while the read
        # threads fetch the missed records) and the misses replay afterwards
        # into a second output buffer; both use count-specialised sub-graphs.
        # M15b: hit-expert GEMV / miss-read overlap (sub-graph split).  Tested
        # neutral-to-slightly-worse (extra graph launches + merge kernels cost
        # more than the ~0.2ms hit replay it hides) -> opt-in only.
        self.overlap_miss_compute = self.rc.miss_overlap
        self._expert_graphs_sub: Dict[object, object] = {}
        self._g_y2 = None
        # M18a: fuse weighted-sum + shared expert into the per-layer expert graph
        # (one replay does experts -> weight -> +shared; saves the host tail and
        # ~9 kernel launches per MoE layer).
        # NOTE: opt-in -- measured ~+6 ms/step (the in-graph tail ran slower on
        # GPU than eager: expert_graph span 34.5 ms vs 25.5+4.2+~2); see M18 report.
        self.fuse_expert_tail = self.rc.expert_tail_fuse
        self._expert_graph_fused: Dict[int, bool] = {}
        self._g_yout = None
        self._g_w = None
        # M18: Triton W4 GEMV launch config inside the expert graphs
        # ("block_k:num_warps", default 256:4 == M5g).
        self._gemv_bk, self._gemv_nw = self.rc.gemv_block_k, self.rc.gemv_num_warps
        # M15: per-layer decode CUDA graphs for the KDA (linear-attention) layers
        self.use_kda_layer_graph = self.rc.kda_graph
        self._kda_g: Dict[int, dict] = {}
        self.kda_graph_seconds: float = 0.0
        # M18a: per-layer decode CUDA graphs for the two small MoE auxiliaries
        # (router gate + shared expert) and a pinned staging buffer for the
        # expert-graph slot index (async pinned->GPU instead of a blocking
        # pageable H2D copy on every layer).
        self.use_mlp_aux_graph = self.rc.mlp_aux_graph
        self._gate_g: Dict[int, dict] = {}
        self._se_g: Dict[int, dict] = {}
        self.mlp_aux_graph_seconds: float = 0.0
        self._g_idx_pin: Dict[int, torch.Tensor] = {}
        # NOTE: opt-in -- on this ROCm stack a pinned non_blocking H2D copy
        # followed by a graph replay was measured slower than the blocking
        # pageable copy it replaces (docs/M18_REPORT.md).
        self._use_gidx_pin = self.rc.gidx_pin
        # M18b: per-layer decode CUDA graphs for the 7 MLA layers (static
        # capacity-doubling KV buffers + precomputed additive mask).
        self.use_mla_layer_graph = self.rc.mla_graph
        self._mla_g: Dict[int, dict] = {}
        self.mla_graph_seconds: float = 0.0
        self._mla_mask_bufs: Dict[int, torch.Tensor] = {}
        self._mla_mask_state: Dict[int, int] = {}
        self.release_after_layer = release_after_layer and not resident_layers
        self.init_timings["arena_alloc"] = time.perf_counter() - _t
        if resident_layers:
            # M5: all non-expert tensors stay on the device for the whole session
            # (42 layers x ~134MB + dense layers = 5.63GB) -> no per-forward reload.
            _t = time.perf_counter()
            self.materialize_nonexperts()
            # gate.forward does weight.type(torch.float32) on every call; keeping
            # the router weight in fp32 makes that a no-op (saves a 5MB cast x40/layer-step)
            for layer in self.layers:
                if hasattr(layer.mlp, "gate"):
                    g = layer.mlp.gate
                    g._parameters["weight"] = nn.Parameter(g.weight.detach().float(), requires_grad=False)
            self.init_timings["materialize_nonexperts"] = time.perf_counter() - _t
            # M19: int8 rows for the KDA projections (before the decode graphs
            # are captured so they record the int8 GEMV)
            self.kda_w8_seconds = 0.0
            self.kda_w8_modules = 0
            _t = time.perf_counter()
            self._install_kda_w8_projections()
            self.init_timings["kda_w8"] = time.perf_counter() - _t
            # M22.1: int8 rows for the dense L0-1 MLP + 40 shared experts
            # (also before graph capture: the decode graphs record the GEMVs)
            _t = time.perf_counter()
            self._install_nonexpert_w8()
            self.init_timings["nonexpert_w8"] = time.perf_counter() - _t
            install_hooks = False
        if install_hooks is None:
            install_hooks = True
        if install_hooks:
            self._install_layer_hooks()
        # M18: one-kernel RMSNorm fast path (before any graph capture so the
        # KDA / MLA graphs record the Triton kernel, not the 7-op torch chain)
        _t = time.perf_counter()
        self._install_rmsnorm_fastpath()
        if patch_moe:
            self._patch_moe_blocks()
        self.init_timings["rmsnorm_patch"] = time.perf_counter() - _t
        # M15: build decode graphs for KDA layers (after weights are resident)
        _t = time.perf_counter()
        self._build_kda_layer_graphs()
        self.init_timings["kda_graphs"] = time.perf_counter() - _t
        # M18a: capture the per-layer router gate / shared-expert decode graphs
        _t = time.perf_counter()
        self._build_mlp_aux_graphs()
        self.init_timings["mlp_aux_graphs"] = time.perf_counter() - _t
        # M18b: capture the 7 MLA layers' decode graphs
        _t = time.perf_counter()
        self._build_mla_layer_graphs()
        self.init_timings["mla_graphs"] = time.perf_counter() - _t
        self.init_timings["total"] = time.perf_counter() - _t_all

    # ---- io -----------------------------------------------------------
    def _shard_path(self, shard: str) -> str:
        import os

        return os.path.join(self.shard_dir, shard)

    def _read(self, key: str, kind: str = "layer") -> torch.Tensor:
        import os

        shard = self.sw.shard_of(key)
        if self._allowed is not None and shard not in self._allowed:
            raise RuntimeError(f"{key} lives in {shard}, not in allowed shards {sorted(self._allowed)}")
        if not os.path.exists(self._shard_path(shard)):
            raise FileNotFoundError(
                f"shard {shard} not downloaded yet ({self._shard_path(shard)}); key={key}"
            )
        t = self.sw.tensor(key)  # CPU, native dtype (BF16 / F32)
        nb = t.numel() * t.element_size()
        self.stats.reads += 1
        self.stats.bytes_read += nb
        if kind == "expert":
            self.stats.expert_reads += 1
            self.stats.expert_bytes += nb
        return t.to(self.device)

    def _load_into(self, module: nn.Module, ckpt_prefix: str, kind: str = "layer") -> None:
        names = [n for n, _ in module.named_parameters()]
        sd = {n: self._read(ckpt_prefix + n, kind=kind) for n in names}
        res = module.load_state_dict(sd, strict=False, assign=True)
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(
                f"load mismatch for {ckpt_prefix}: missing={res.missing_keys[:4]} unexpected={res.unexpected_keys[:4]}"
            )

    def _load_expert_q4(self, layer_idx: int, e: int) -> None:
        """Materialise routed expert (layer_idx, e) from the W4 g32 layer file.

        Fast path: one 3.32MB read + **one** H2D copy of the raw record, then
        the unpack runs on the GPU directly from byte slices of that buffer
        (~1.5ms total; unpacking on the CPU was 5.7ms + 6 small H2D copies).
        """
        assert self.q4_dir is not None and self.q4_layout is not None
        fh = self._q4_fhs.get(layer_idx)
        if fh is None:
            path = _quant.q4_layer_path(self.q4_dir, layer_idx)
            # verify the file upfront: a missing/partial q4 layer should fail loudly
            expect = self.q4_layout["experts"] * self.q4_eb
            if os.path.getsize(path) != expect:
                raise IOError(f"{path}: size {os.path.getsize(path)} != {expect}")
            fh = open(path, "rb")
            self._q4_fhs[layer_idx] = fh
        eb = self.q4_eb
        fh.seek(e * eb)
        rec = fh.read(eb)
        if len(rec) != eb:
            raise IOError(f"short read for layer {layer_idx} expert {e}")
        raw = torch.frombuffer(rec, dtype=torch.uint8).to(self.device)
        sd = self._unpack_record_sd(raw)
        mod = self.layers[layer_idx].mlp.experts[e]
        res = mod.load_state_dict(sd, strict=False, assign=True)
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(
                f"q4 load mismatch layer {layer_idx} expert {e}: "
                f"missing={res.missing_keys[:4]} unexpected={res.unexpected_keys[:4]}"
            )
        self.stats.reads += 1
        self.stats.bytes_read += eb
        self.stats.expert_reads += 1
        self.stats.expert_bytes += eb

    # ---- batched decode misses (M5c) ------------------------------------
    def _decode_submit_misses(self, layer_idx: int, experts: List[int]):
        """Start parallel pinned reads for ``experts`` of ``layer_idx`` (decode).

        Each record is split into ``_dec_splits`` ranges so that even 2-3
        misses keep the reader pool busy.  Returns the futures; the pinned
        buffer is reused by the next call, which is safe because every layer
        syncs on ``topk_idx.cpu()`` before submitting (so the previous
        layer's block copy has already run on the stream).
        """
        eb = self.q4_eb
        n = len(experts)
        if self._dec_pinned is None or self._dec_pinned.numel() < n * eb:
            cap = max(n, 8)
            self._dec_pinned = torch.empty(cap * eb, dtype=torch.uint8, pin_memory=True)
            self._dec_staging = torch.empty(cap * eb, dtype=torch.uint8, device=self.device)
        if self._q4_reader is None:
            self._q4_reader = _Q4Reader(self._reader_workers)
        path = _quant.q4_layer_path(self.q4_dir, layer_idx)
        step = -(-eb // max(1, int(self._dec_splits)))
        specs = []
        for j, e in enumerate(experts):
            base, dst0 = e * eb, j * eb
            for off in range(0, eb, step):
                specs.append((base + off, dst0 + off, min(step, eb - off)))
        return self._q4_reader.submit_ranges(path, specs, self._dec_pinned)

    def _unpack_record_sd(self, raw: torch.Tensor) -> dict:
        """Unpack one packed record (uint8[eb] on GPU) -> {name.weight: bf16}."""
        g = self.q4_group
        sd = {}
        for name, poff, pbytes, soff, sbytes, zoff, zpb, rows, cols in self._q4_mats:
            packed = raw[poff:poff + pbytes].view(rows, cols // 2)
            scales = raw[soff:soff + sbytes].view(torch.float16).reshape(rows, cols // g)
            zp = raw[zoff:zoff + zpb * rows].view(rows, zpb) if zpb else None
            sd[name] = _quant.gpu_unpack_g32(packed, scales, g, zp=zp)
        return sd

    def _decode_finish_misses(self, layer_idx: int, experts: List[int], futs) -> None:
        """Wait for the reads, block-copy pinned->GPU, GPU-unpack into the arena."""
        for f in futs:
            f.result()
        eb = self.q4_eb
        n = len(experts)
        staging = self._dec_staging
        staging[:n * eb].copy_(self._dec_pinned[:n * eb], non_blocking=True)
        experts_mod = self.layers[layer_idx].mlp.experts
        for j, e in enumerate(experts):
            raw = staging[j * eb:(j + 1) * eb]
            sd = self._unpack_record_sd(raw)
            mod = experts_mod[e]
            res = mod.load_state_dict(sd, strict=False, assign=True)
            if res.missing_keys or res.unexpected_keys:
                raise RuntimeError(
                    f"decode q4 assign mismatch layer {layer_idx} expert {e}: "
                    f"missing={res.missing_keys[:4]} unexpected={res.unexpected_keys[:4]}")
        self.stats.reads += n
        self.stats.bytes_read += n * eb
        self.stats.expert_reads += n
        self.stats.expert_bytes += n * eb

    # ---- packed W4 arena helpers (M5e) ----------------------------------
    def _ensure_packed_scratch(self) -> List[torch.Tensor]:
        """Shared 3-matrix bf16 scratch (gate/up/down) for unpack-then-MLP."""
        if self._prefill_scratch is None:
            self._prefill_scratch = [
                torch.empty((rows, cols), dtype=torch.bfloat16, device=self.device)
                for (_, _, _, _, _, _, _, rows, cols) in self._q4_mats
            ]
        return self._prefill_scratch

    def _unpack_raw_to_scratch(self, raw: torch.Tensor) -> List[torch.Tensor]:
        """Unpack one packed expert record (uint8[eb] on GPU) into the scratch."""
        g = self.q4_group
        out = self._ensure_packed_scratch()
        for (name, poff, pbytes, soff, sbytes, zoff, zpb, rows, cols), out_t in zip(self._q4_mats, out):
            packed = raw[poff:poff + pbytes].view(rows, cols // 2)
            scales = raw[soff:soff + sbytes].view(torch.float16).reshape(rows, cols // g)
            zp = raw[zoff:zoff + zpb * rows].view(rows, zpb) if zpb else None
            _quant.gpu_unpack_g32(packed, scales, g, out=out_t, zp=zp)
        return out

    def _packed_expert_mlp(self, layer_idx: int, slot: int, flat: torch.Tensor, lim) -> torch.Tensor:
        """slot -> unpack into scratch -> inline MLP (same ops/order as official)."""
        wg, wu, wd = self._unpack_raw_to_scratch(self.arena.slot_view(layer_idx)[slot])
        gate = F.silu(F.linear(flat, wg))
        up = F.linear(flat, wu)
        if lim is not None:
            gate = gate.clamp(max=lim)
            up = up.clamp(min=-lim, max=lim)
        return F.linear(gate * up, wd)

    def _decode_load_misses_packed(self, layer_idx: int, experts: List[int], futs) -> None:
        """Wait for the reads and copy each packed record straight into its slot."""
        for f in futs:
            f.result()
        eb = self.q4_eb
        n = len(experts)
        pinned = self._dec_pinned
        slots = self.arena.slot_view(layer_idx)
        for j, e in enumerate(experts):
            slot = self.arena.alloc(layer_idx, e)  # counts the miss / LRU bookkeeping
            slots[slot].copy_(pinned[j * eb:(j + 1) * eb], non_blocking=True)
        self.stats.reads += n
        self.stats.bytes_read += n * eb
        self.stats.expert_reads += n
        self.stats.expert_bytes += n * eb

    def _spec_load_finish(self, layer_idx: int, experts: List[int], futs, protect) -> List[int]:
        """Wait for pinned reads, move each record into an arena slot; return slots."""
        for f in futs:
            f.result()
        eb = self.q4_eb
        n = len(experts)
        pinned = self._spec_pinned
        slots = self.arena.slot_view(layer_idx)
        out = []
        for j, e in enumerate(experts):
            slot = self.arena.alloc(layer_idx, e, protect=protect)
            slots[slot].copy_(pinned[j * eb:(j + 1) * eb], non_blocking=True)
            out.append(slot)
        self.stats.reads += n
        self.stats.bytes_read += n * eb
        self.stats.expert_reads += n
        self.stats.expert_bytes += n * eb
        return out

    def _spec_submit_misses(self, layer_idx: int, experts: List[int]):
        """Start parallel pinned reads for a multi-token spec block (M6)."""
        eb = self.q4_eb
        n = len(experts)
        if self._spec_pinned is None or self._spec_pinned.numel() < n * eb:
            cap = max(n, 128)
            self._spec_pinned = torch.empty(cap * eb, dtype=torch.uint8, pin_memory=True)
        if self._q4_reader is None:
            self._q4_reader = _Q4Reader(self._reader_workers)
        path = _quant.q4_layer_path(self.q4_dir, layer_idx)
        return self._q4_reader.submit(path, experts, eb, self._spec_pinned)

    def _spec_moe_layer(self, mlp, hidden_states: torch.Tensor,
                        topk_idx: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
        """Fused MoE for small multi-token blocks (M6 spec verify / preview draft).

        Same math as ``_prefill_moe_layer`` but the per-expert Python loop is
        replaced by 3 Triton dequant-GEMV launches per layer over all
        (token, k) pairs, reading packed weights straight from arena slots; the
        disk reads for missing experts start immediately after routing so they
        overlap the hit-pair GEMV.
        """
        arena = self.arena
        li = mlp._m3_layer_idx
        prof = self.__dict__.get("moe_prof")
        _t0 = time.perf_counter()
        bsz, n_tok, h = hidden_states.shape
        k = topk_idx.shape[1]
        dev = hidden_states.device
        flat = hidden_states.reshape(-1, h)
        idx_np = topk_idx.cpu().numpy().astype(np.int64)
        _t1 = time.perf_counter()
        flat_e = idx_np.reshape(-1)
        uniq = np.unique(flat_e)
        uniq_set = set(int(e) for e in uniq)
        hit_e, miss_e = [], []
        for e in uniq.tolist():
            if arena.is_loaded(li, e):
                hit_e.append(e)
            else:
                miss_e.append(e)
        futs = self._spec_submit_misses(li, miss_e) if miss_e else None
        slot_of = {}
        for e in hit_e:
            slot_of[e] = arena.lookup(li, e)
            arena.touch(li, e)
        eb = self.q4_eb
        g = self.q4_group
        sv = arena.slot_view(li)
        sf = sv.view(torch.float16)
        mo = {name.split(".")[0]: (poff, soff, rows, cols, zoff, zpb)
              for (name, poff, pbytes, soff, sbytes, zoff, zpb, rows, cols) in self._q4_mats}
        ip = mo["up_proj"][2]
        lim = mlp.expert_swiglu_limit
        outs_all = torch.empty((n_tok * k, h), dtype=torch.bfloat16, device=dev)
        sb = self._spec_bufs
        maxp = int(max(self.spec_max_tokens, 32) * k)
        if "toks_c" not in sb:
            for ph in ("h", "m"):
                sb[f"toks_c_{ph}"] = torch.empty(maxp, dtype=torch.long, pin_memory=True)
                sb[f"slots_c_{ph}"] = torch.empty(maxp, dtype=torch.long, pin_memory=True)
                sb[f"pidx_c_{ph}"] = torch.empty(maxp, dtype=torch.long, pin_memory=True)
                sb[f"toks_g_{ph}"] = torch.empty(maxp, dtype=torch.long, device=dev)
                sb[f"slots_g_{ph}"] = torch.empty(maxp, dtype=torch.long, device=dev)
                sb[f"pidx_g_{ph}"] = torch.empty(maxp, dtype=torch.long, device=dev)
            sb["toks_c"] = True
            sb["wbufs"] = {}

        def run_pairs(pair_idx_np: np.ndarray, slot_list: List[int], ph: str):
            n = int(pair_idx_np.size)
            if n == 0:
                return
            tc, sc, pc = sb[f"toks_c_{ph}"], sb[f"slots_c_{ph}"], sb[f"pidx_c_{ph}"]
            tg, sg, pg = sb[f"toks_g_{ph}"], sb[f"slots_g_{ph}"], sb[f"pidx_g_{ph}"]
            tc[:n].copy_(torch.from_numpy((pair_idx_np // k).astype(np.int64)))
            sc[:n].copy_(torch.from_numpy(np.asarray(slot_list, dtype=np.int64)))
            pc[:n].copy_(torch.from_numpy(pair_idx_np.astype(np.int64)))
            tg[:n].copy_(tc[:n], non_blocking=True)
            sg[:n].copy_(sc[:n], non_blocking=True)
            pg[:n].copy_(pc[:n], non_blocking=True)
            wb = sb["wbufs"].get(n)
            if wb is None:
                wb = (torch.empty((n, h), dtype=torch.bfloat16, device=dev),
                      torch.empty((n, ip), dtype=torch.bfloat16, device=dev),
                      torch.empty((n, ip), dtype=torch.bfloat16, device=dev),
                      torch.empty((n, h), dtype=torch.bfloat16, device=dev))
                sb["wbufs"][n] = wb
            xp, gb, ub, db = wb
            torch.index_select(flat, 0, tg[:n], out=xp)
            _quant.gpu_w4_gemv(xp, sv, sf, sg[:n], gb, rows=ip, k=h, group=g, eb=eb,
                               poff=mo["gate_proj"][0], soff=mo["gate_proj"][1],
                               zoff=mo["gate_proj"][4], zpb=mo["gate_proj"][5], shared_x=False)
            _quant.gpu_w4_gemv(xp, sv, sf, sg[:n], ub, rows=ip, k=h, group=g, eb=eb,
                               poff=mo["up_proj"][0], soff=mo["up_proj"][1],
                               zoff=mo["up_proj"][4], zpb=mo["up_proj"][5], shared_x=False)
            gate = F.silu(gb)
            up = ub
            if lim is not None:
                gate = gate.clamp(max=lim)
                up = up.clamp(min=-lim, max=lim)
            act = (gate * up).contiguous()
            _quant.gpu_w4_gemv(act, sv, sf, sg[:n], db, rows=h, k=ip, group=g, eb=eb,
                               poff=mo["down_proj"][0], soff=mo["down_proj"][1],
                               zoff=mo["down_proj"][4], zpb=mo["down_proj"][5], shared_x=False)
            outs_all.index_copy_(0, pg[:n], db)

        # hit pairs first (overlaps the in-flight disk reads)
        hmask = np.zeros(flat_e.size, dtype=bool)
        if hit_e:
            hmask = np.isin(flat_e, np.fromiter(slot_of.keys(), dtype=np.int64))
        _t2 = time.perf_counter()
        if hmask.any():
            hidx = np.flatnonzero(hmask)
            run_pairs(hidx, [slot_of[int(flat_e[p])] for p in hidx], "h")
        _t3 = time.perf_counter()
        if miss_e:
            mslots = self._spec_load_finish(li, miss_e, futs, protect=uniq_set)
            for e, s in zip(miss_e, mslots):
                slot_of[e] = s
            _t4 = time.perf_counter()
            midx = np.flatnonzero(~hmask)
            run_pairs(midx, [slot_of[int(flat_e[p])] for p in midx], "m")
            _t5 = time.perf_counter()
        else:
            _t4 = _t5 = _t3
        y = (outs_all.view(n_tok, k, h).float().mul_(topk_weight.unsqueeze(-1))
             .sum(dim=1).to(torch.bfloat16))
        _t6 = time.perf_counter()
        if prof is not None:
            for _k, _v in zip(("d2h", "submit", "hit", "wait", "miss", "tail"),
                              (_t1 - _t0, _t2 - _t1, _t3 - _t2, _t4 - _t3, _t5 - _t4, _t6 - _t5)):
                prof[_k] = prof.get(_k, 0.0) + _v
            prof["nh"] = prof.get("nh", 0) + (int(hmask.sum()))
            prof["nm"] = prof.get("nm", 0) + len(miss_e)
        return y.view(bsz, n_tok, h)

    # ---- captured expert graph (M5f) ------------------------------------
    def _build_expert_graph_torch(self, lim):
        """Capture ``k`` packed experts (unpack -> inline MLP) into a CUDA graph.

        All layers share the same shapes, so one graph serves every MoE layer:
        the host gathers the k records into the fixed staging buffer, copies
        the 2560-wide hidden into ``_g_flat`` and replays; the graph writes the
        k expert outputs into ``_g_y``.  Same ops / same kernels as the eager
        path (bit-identical), but 1 host launch instead of ~100.
        """
        k = int(self.config.num_experts_per_tok)
        dev = self.device
        eb = self.q4_eb
        g = self.q4_group
        mats = self._q4_mats
        if not self._g_bufs:
            self._g_stg = torch.empty((k, eb), dtype=torch.uint8, device=dev)
            self._g_flat = torch.empty((1, self.hidden_size), dtype=torch.bfloat16, device=dev)
            self._g_y = torch.empty((k, 1, self.hidden_size), dtype=torch.bfloat16, device=dev)
            self._g_idx = torch.empty((k,), dtype=torch.long, device=dev)
            self._g_bufs = True
        stg, flat_buf, y_buf = self._g_stg, self._g_flat, self._g_y
        scratch = self._ensure_packed_scratch()

        def body():
            for j in range(k):
                raw = stg[j]
                for (name, poff, pbytes, soff, sbytes, zoff, zpb, rows, cols), out_t in zip(mats, scratch):
                    packed = raw[poff:poff + pbytes].view(rows, cols // 2)
                    scales = raw[soff:soff + sbytes].view(torch.float16).reshape(rows, cols // g)
                    zp_t = raw[zoff:zoff + zpb * rows].view(rows, zpb) if zpb else None
                    _quant.gpu_unpack_g32(packed, scales, g, out=out_t, zp=zp_t)
                gate = F.silu(F.linear(flat_buf, scratch[0]))
                up = F.linear(flat_buf, scratch[1])
                if lim is not None:
                    gate = gate.clamp(max=lim)
                    up = up.clamp(min=-lim, max=lim)
                y_buf[j].copy_(F.linear(gate * up, scratch[2]))

        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                body()  # warmup: Triton kernels / allocator pools ready before capture
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        return graph

    def _build_expert_graph(self, layer_idx: int, lim, ne: Optional[int] = None,
                            out_slot: int = 0):
        """Per-layer graph: fused W4 dequant-GEMV for ``ne`` routed experts (M5g).

        Reads the packed records directly from the layer's arena slots (no
        staging gather, no bf16 weight materialisation) with a Triton GEMV
        per matrix; weights are rounded to bf16 before multiplying, fp32
        accumulation.  ~1 ulp bf16 differences on ~0.1% of entries vs the
        unpack+F.linear path (fp32 accumulation order), 5-6x faster.

        M15b: ``ne`` defaults to k (the full routed set); smaller ``ne`` graphs
        process only the first ``ne`` rows of ``_g_idx`` and write to
        ``_g_y[:ne]`` (out_slot=0) or ``_g_y2[:ne]`` (out_slot=1).  Since
        gpu_w4_gemv is grid=(ne, rows), every expert's output is computed
        identically regardless of ``ne`` -> bit-identical to the k graph.
        """
        k = int(self.config.num_experts_per_tok)
        ne = k if ne is None else int(ne)
        dev = self.device
        eb = self.q4_eb
        g = self.q4_group
        mats = self._q4_mats
        if not self._g_bufs:
            self._g_stg = torch.empty((k, eb), dtype=torch.uint8, device=dev)
            self._g_flat = torch.empty((1, self.hidden_size), dtype=torch.bfloat16, device=dev)
            self._g_y = torch.empty((k, 1, self.hidden_size), dtype=torch.bfloat16, device=dev)
            self._g_y2 = torch.empty((k, 1, self.hidden_size), dtype=torch.bfloat16, device=dev)
            self._g_idx = torch.zeros((k,), dtype=torch.long, device=dev)
            self._g_w = torch.zeros((k,), dtype=torch.float32, device=dev)
            self._g_yout = torch.empty((1, 1, self.hidden_size), dtype=torch.bfloat16, device=dev)
            self._g_bufs = True
        flat_buf, idx = self._g_flat, self._g_idx
        y_buf = (self._g_y if out_slot == 0 else self._g_y2)[:ne]
        idx_v = idx[:ne]
        rec_u8 = self.arena.slot_view(layer_idx)
        rec_f16 = rec_u8.view(torch.float16)
        mo = {name.split(".")[0]: (poff, soff, rows, cols, zoff, zpb)
              for (name, poff, pbytes, soff, sbytes, zoff, zpb, rows, cols) in mats}
        hp = self.hidden_size
        ip = mo["up_proj"][2]  # inter size (768)
        # M18a: full-k graph also does weight-combine + shared expert + add
        shared = getattr(self.layers[layer_idx].mlp, "shared_experts", None)
        fuse_tail = bool(
            ne == k and out_slot == 0 and self.fuse_expert_tail
            and self.arena is not None and self.resident_layers
            and not (self.use_mlp_aux_graph and self._se_g)
            and (shared is None or shared.gate_proj.weight.device.type == "cuda"))
        w_buf, yout = self._g_w, self._g_yout

        def body():
            g_out = torch.empty((ne, ip), dtype=torch.bfloat16, device=dev)
            u_out = torch.empty((ne, ip), dtype=torch.bfloat16, device=dev)
            d_out = torch.empty((ne, hp), dtype=torch.bfloat16, device=dev)
            _quant.gpu_w4_gemv(flat_buf.view(-1), rec_u8, rec_f16, idx_v, g_out,
                               rows=ip, k=hp, group=g, eb=eb,
                               poff=mo["gate_proj"][0], soff=mo["gate_proj"][1],
                               zoff=mo["gate_proj"][4], zpb=mo["gate_proj"][5],
                               block_k=self._gemv_bk, num_warps=self._gemv_nw)
            _quant.gpu_w4_gemv(flat_buf.view(-1), rec_u8, rec_f16, idx_v, u_out,
                               rows=ip, k=hp, group=g, eb=eb,
                               poff=mo["up_proj"][0], soff=mo["up_proj"][1],
                               zoff=mo["up_proj"][4], zpb=mo["up_proj"][5],
                               block_k=self._gemv_bk, num_warps=self._gemv_nw)
            gate = F.silu(g_out)
            up = u_out
            if lim is not None:
                gate = gate.clamp(max=lim)
                up = up.clamp(min=-lim, max=lim)
            act = (gate * up).contiguous()
            _quant.gpu_w4_gemv(act, rec_u8, rec_f16, idx_v, d_out,
                               rows=hp, k=ip, group=g, eb=eb,
                               poff=mo["down_proj"][0], soff=mo["down_proj"][1],
                               zoff=mo["down_proj"][4], zpb=mo["down_proj"][5],
                               shared_x=False,
                               block_k=self._gemv_bk, num_warps=self._gemv_nw)
            y_buf.view(ne, hp).copy_(d_out)
            if fuse_tail:
                e_sum = (y_buf.view(ne, hp).float() * w_buf.view(ne, 1)).sum(0)
                e_bf = e_sum.to(torch.bfloat16)
                if shared is not None:
                    e_bf = e_bf + shared(flat_buf.view(1, 1, hp)).view(hp)
                yout.view(hp).copy_(e_bf)

        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                body()  # warmup: Triton JIT + allocator pools before capture
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        self._expert_graph_fused[layer_idx] = fuse_tail
        return graph

    def _send_g_idx(self, rows: List[int], slot: int = 0) -> None:
        """Slot index -> expert graph input via a pinned staging buffer (M18a).

        ``_g_idx.copy_(torch.tensor(rows))`` was a pageable H2D copy that forced
        a stream sync (~0.22 ms/layer host wall).  Pinned CPU tensor + non_blocking
        H2D is an ordinary async copy on the current stream.  The buffer is reused
        only after the next layer's ``topk_idx.cpu()`` sync has drained the stream
        (same lifetime argument as ``_dec_pinned``); ``slot`` keeps the two halves
        of the opt-in overlap path on separate buffers.
        """
        n = len(rows)
        if not self._use_gidx_pin:
            self._g_idx[:n].copy_(torch.tensor(rows, dtype=torch.long))
            return
        pin = self._g_idx_pin.get(slot)
        if pin is None:
            cap = max(n, int(self.config.num_experts_per_tok))
            pin = torch.empty((cap,), dtype=torch.long, pin_memory=True)
            self._g_idx_pin[slot] = pin
        pin[:n].copy_(torch.tensor(rows, dtype=torch.long))
        self._g_idx[:n].copy_(pin[:n], non_blocking=True)

    def _run_expert_graph(self, layer_idx: int, rows: List[int], flat: torch.Tensor, lim,
                          weights: Optional[torch.Tensor] = None) -> None:
        """Replay the layer's expert graph.  When the fused-tail graph is in use
        (M18a), ``weights`` (topk_weight, [1, k]) is copied into the graph's
        static weight buffer and the graph writes the combined + shared output
        to ``self._g_yout``."""
        if self.use_fused_gemv:
            graph = self._expert_graphs.get(layer_idx)
            if graph is None:
                graph = self._build_expert_graph(layer_idx, lim)
                self._expert_graphs[layer_idx] = graph
        else:
            graph = self._expert_graphs_torch.get(lim)
            if graph is None:
                graph = self._build_expert_graph_torch(lim)
                self._expert_graphs_torch[lim] = graph
        prof = getattr(self, "_moe_prof", None)
        _tg = time.perf_counter() if prof is not None else 0.0
        self._send_g_idx(rows, 0)
        if prof is not None:
            _tg2 = time.perf_counter()
            prof["g_idx"] += _tg2 - _tg
        if not self.use_fused_gemv:
            torch.index_select(self.arena.slot_view(layer_idx), 0, self._g_idx, out=self._g_stg)
        if weights is not None and self._expert_graph_fused.get(layer_idx, False):
            self._g_w.copy_(weights.reshape(-1).to(torch.float32))
        self._g_flat.copy_(flat)
        if prof is not None:
            _tg3 = time.perf_counter()
            prof["g_flat"] += _tg3 - _tg2
        graph.replay()
        if prof is not None:
            prof["replay"] += time.perf_counter() - _tg3

    def _run_expert_graph_sub(self, layer_idx: int, rows: List[int],
                              flat: torch.Tensor, lim, out_slot: int) -> None:
        """Replay a count-specialised expert graph (M15b: hits / misses split)."""
        ne = len(rows)
        key = (layer_idx, ne, int(out_slot))
        graph = self._expert_graphs_sub.get(key)
        if graph is None:
            graph = self._build_expert_graph(layer_idx, lim, ne=ne, out_slot=out_slot)
            self._expert_graphs_sub[key] = graph
        self._send_g_idx(rows, 1 if out_slot else 0)
        self._g_flat.copy_(flat)
        graph.replay()

    def prebuild_expert_graphs(self, sync: bool = True) -> int:
        """Capture every MoE layer's expert graph up front (M5g).

        Normally each layer's graph is captured lazily on the first decode
        step (a one-off ~4.5 s on the 42-layer model that is counted in the
        first step's latency).  Calling this after construction moves that
        one-off cost out of the timed decode loop.  Returns the number of
        graphs captured.
        """
        if not (self.use_expert_graph and self.arena is not None):
            return 0
        n = 0
        k = int(self.config.num_experts_per_tok)
        for layer_idx in self.pool.moe_layers:
            lim = self.layers[layer_idx].mlp.expert_swiglu_limit
            if self.use_fused_gemv:
                if layer_idx not in self._expert_graphs:
                    self._expert_graphs[layer_idx] = self._build_expert_graph(layer_idx, lim)
                    n += 1
                if self.overlap_miss_compute:
                    for out_slot in (0, 1):
                        for ne in range(1, k):
                            key = (layer_idx, ne, out_slot)
                            if key not in self._expert_graphs_sub:
                                self._expert_graphs_sub[key] = \
                                    self._build_expert_graph(
                                        layer_idx, lim, ne=ne, out_slot=out_slot)
                                n += 1
            elif lim not in self._expert_graphs_torch:
                self._expert_graphs_torch[lim] = self._build_expert_graph_torch(lim)
                n += 1
        if sync:
            torch.cuda.synchronize()
        return n

    def _decode_finish_misses_packed(self, layer_idx: int, experts: List[int], futs,
                                     flat: torch.Tensor, lim) -> Dict[int, torch.Tensor]:
        """Per miss: wait reads, copy record into its slot, unpack+MLP right away.

        Computing each miss immediately after its own ``alloc`` keeps the
        eviction safe even when ``capacity < k`` (the next alloc may reuse
        this slot, but the kernel reading it is already queued earlier on the
        stream).
        """
        for f in futs:
            f.result()
        eb = self.q4_eb
        n = len(experts)
        pinned = self._dec_pinned
        slots = self.arena.slot_view(layer_idx)
        outs = {}
        for j, e in enumerate(experts):
            slot = self.arena.alloc(layer_idx, e)  # counts the miss / LRU bookkeeping
            slots[slot].copy_(pinned[j * eb:(j + 1) * eb], non_blocking=True)
            outs[e] = self._packed_expert_mlp(layer_idx, slot, flat, lim)
        self.stats.reads += n
        self.stats.bytes_read += n * eb
        self.stats.expert_reads += n
        self.stats.expert_bytes += n * eb
        return outs

    # ---- expert-major prefill (M5b) -------------------------------------
    # ---- M21.2: grouped W4 GEMM prefill helpers ---------------------------
    def _prefill_w4_enabled(self, arena) -> bool:
        """M21.2 grouped W4 GEMM path: needs the packed arena + Triton kernel."""
        if arena is None or not self.rc.prefill_w4_gemm:
            return False
        if self._prefill_w4_ok is None:
            self._prefill_w4_ok = _quant.w4_grouped_gemm_supported()
        return self._prefill_w4_ok

    def _prefill_w4_mats_tuple(self):
        if self._prefill_w4_mats is None:
            def pick(prefix):
                for m in self._q4_mats:
                    if m[0].startswith(prefix):
                        return m
                raise RuntimeError(f"q4 layout has no {prefix} matrix")
            self._prefill_w4_mats = (pick("gate_proj"), pick("up_proj"), pick("down_proj"))
        return self._prefill_w4_mats

    def _prefill_w4_batch(self, experts, slot_of, span, dev):
        """int32 GPU tensors (slots, starts, ends) + max rows for a batch of experts.

        M21.3: the metadata goes through a small ring of pinned-memory buffers
        and an async H2D copy.  ``torch.tensor(..., device=dev)`` on every
        batch was a blocking copy that drained the stream (up to 15 ms/layer,
        serialising the buckets of one layer).
        """
        ring = self._prefill_w4_ring
        if ring is None:
            ring = dict(
                pin=torch.zeros((3, 512), dtype=torch.int32, pin_memory=True),
                gpu=[torch.zeros((3, 512), dtype=torch.int32, device=dev) for _ in range(64)],
                i=0,
            )
            self._prefill_w4_ring = ring
        n = len(experts)
        slot = ring["i"] % len(ring["gpu"])
        ring["i"] += 1
        pin, gpu = ring["pin"], ring["gpu"][slot]
        pin[0, :n] = torch.tensor([slot_of(e) for e in experts], dtype=torch.int32)
        pin[1, :n] = torch.tensor([span[e][0] for e in experts], dtype=torch.int32)
        pin[2, :n] = torch.tensor([span[e][1] for e in experts], dtype=torch.int32)
        gpu[:, :n].copy_(pin[:, :n], non_blocking=True)
        max_r = max(span[e][1] - span[e][0] for e in experts)
        return gpu[0, :n], gpu[1, :n], gpu[2, :n], max_r

    def _prefill_w4_dispatch(self, rec_u8, slot_of, experts, span, xs, lim, out):
        """Run a batch of experts, bucketed by row count.

        The grid's third dimension is ``ceil(max_r / TILE_T)`` for the whole
        batch; one expert with hundreds of rows would otherwise make every
        other expert launch dozens of empty token tiles (measured: a 29-expert
        batch with max_r=380 took 114 ms vs 0.14 ms/expert expected).  Buckets
        keep ``max_r`` within 2x of their smallest member.  ``tile_t`` must
        match :func:`quant.gpu_w4_grouped_gemm`'s default ``tile_t`` (32).
        """
        tile_t = 32
        buckets = {}
        for e in experts:
            r = span[e][1] - span[e][0]
            tiles = (r + tile_t - 1) // tile_t
            buckets.setdefault(max(1, tiles).bit_length(), []).append(e)
        rec_f16 = rec_u8.view(torch.float16)
        dev = xs.device
        for k in sorted(buckets):
            es = buckets[k]
            slots, starts, ends, max_r = self._prefill_w4_batch(es, slot_of, span, dev)
            self._prefill_w4_run(rec_u8, rec_f16, slots, starts, ends, max_r, xs, lim, out)

    def _prefill_w4_run(self, rec_u8, rec_f16, slots, starts, ends, max_r, xs, lim, out):
        """gate + up grouped W4 GEMM -> SwiGLU (clamped) -> down grouped W4 GEMM.

        ``xs`` [P, hidden] bf16 holds the token rows sorted by expert; the batch
        entries ``(slots[i], starts[i]:ends[i])`` select which experts / rows run.
        Results are written to ``out`` [P, hidden] (bf16) in place.
        """
        g = self.q4_group
        m_gate, m_up, m_down = self._prefill_w4_mats_tuple()
        P = xs.shape[0]
        inter = int(m_gate[7])
        bufs = self._prefill_w4_bufs
        if bufs is None or bufs[0].shape[0] < P:
            bufs = (torch.empty((P, inter), dtype=torch.bfloat16, device=xs.device),
                    torch.empty((P, inter), dtype=torch.bfloat16, device=xs.device))
            self._prefill_w4_bufs = bufs
        gate, up = bufs[0][:P], bufs[1][:P]
        common = dict(group=g, eb=self.q4_eb, max_r=max_r)
        for m, dst in ((m_gate, gate), (m_up, up)):
            _quant.gpu_w4_grouped_gemm(xs, rec_u8, rec_f16, slots, starts, ends, dst,
                                       rows=m[7], k=m[8], poff=m[1], soff=m[3],
                                       zoff=m[5], zpb=m[6], **common)
        h = F.silu(gate)
        if lim is not None:
            h.clamp_(max=lim)
            up.clamp_(min=-lim, max=lim)
        h.mul_(up)
        _quant.gpu_w4_grouped_gemm(h, rec_u8, rec_f16, slots, starts, ends, out,
                                   rows=m_down[7], k=m_down[8], poff=m_down[1], soff=m_down[3],
                                   zoff=m_down[5], zpb=m_down[6], **common)
        return out

    def _prefill_moe_layer(self, mlp, hidden_states, topk_idx, topk_weight,
                           prune: bool = True):
        """Expert-major prefill MoE for one layer.

        Groups the ``n_tok * k`` (token, expert) pairs by expert and sweeps the
        unique experts once (ascending id):
        * experts already materialised in the arena are computed from module
          weights (no unpack);
        * missing experts are read in parallel chunks into pinned buffers
          (8 threads, ~15GB/s), copied as one block into a GPU staging buffer
          (~50GB/s) and unpacked on the GPU into the parameter tensors (kept
          competitors) or into scratch buffers (transient);
        * the chosen expert's token subset runs the inline MLP (same ops as
          ``LLaDA3MoeMLP.forward``) and is written back to its (token, k)
          slots, so the final weighted sum over k is bit-identical to the
          official ``moe_infer``.

        At the end of the layer only the ``per_layer_capacity`` most-used
        experts are retained in the arena (LRU); the rest are discarded.
        """
        pool = mlp._m3_pool
        li = mlp._m3_layer_idx
        rt = self
        prof = self.__dict__.get("moe_prof")
        _t = [0.0, 0.0, 0.0, 0.0]  # prep, hit, miss, tail
        _p0 = time.perf_counter() if prof is not None else 0.0
        bsz, n_tok, h = hidden_states.shape
        k = topk_idx.shape[1]
        n_pairs = n_tok * k
        dev = hidden_states.device
        flat = hidden_states.reshape(-1, h)
        idx_cpu = topk_idx.cpu().numpy().astype(np.int64)
        flat_idx = idx_cpu.reshape(-1)
        order = np.argsort(flat_idx, kind="stable")
        sorted_e = flat_idx[order]
        uniq, starts, counts = np.unique(sorted_e, return_index=True, return_counts=True)
        # expert id -> (a, b) span in the sorted pair order
        span = {int(e): (int(a), int(a) + int(c)) for e, a, c in zip(uniq, starts, counts)}

        quota = pool.per_layer_capacity
        fixed_list = None
        if quota:
            n_keep = min(int(quota), int(uniq.size))
            # most-used first (tie: later last occurrence) -> keep, LRU order = least used first
            sel = np.lexsort(((starts + counts - 1), counts))[::-1]
            ranked = [int(uniq[i]) for i in sel]
            if self.rc.adaptive_residency:
                # M22.2: (a) recency boost -- experts used by the last
                # ``residency_recent`` prompt tokens are ranked first (most
                # recent first), the remaining slots keep the frequency order;
                # (b) fixed/elastic partition -- the top ``residency_fixed``
                # experts of that ranking become the layer's pinned set that
                # decode LRU misses are not allowed to evict.
                k_rec = int(self.rc.residency_recent)
                if k_rec > 0 and n_tok > 1:
                    tail = flat_idx[-min(k_rec, n_tok) * k:]
                    head: List[int] = []
                    seen_h = set()
                    for e in tail[::-1].tolist():
                        if e not in seen_h:
                            seen_h.add(e)
                            head.append(e)
                    ranked = head + [e for e in ranked if e not in seen_h]
                n_fixed = int(self.rc.residency_fixed)
                if n_fixed > 0:
                    fixed_list = ranked[:min(n_fixed, n_keep)]
            desired_order = ranked[:n_keep][::-1]
            desired = set(desired_order)
        else:
            desired_order, desired = [], set()

        # outs are produced in expert-sorted (stable pair) order; ``inv`` maps
        # each original (token, k) pair slot back to its sorted position
        # (official moe_infer: ``new_x[idxs] = outs``).
        outs_sorted = torch.empty((n_pairs, h), dtype=flat.dtype, device=dev)
        order_gpu = torch.from_numpy(order).to(dev)
        inv_gpu = torch.from_numpy(np.argsort(order).astype(np.int64)).to(dev)
        rows_all = torch.div(order_gpu, k, rounding_mode="floor")
        if self._prefill_scratch is None:
            self._prefill_scratch = [
                torch.empty((rows, cols), dtype=torch.bfloat16, device=dev)
                for (_, _, _, _, _, _, _, rows, cols) in self._q4_mats
            ]
        scratch = self._prefill_scratch
        experts_mod = mlp.experts
        lim = mlp.expert_swiglu_limit
        g = self.q4_group
        mats = self._q4_mats

        def run(e, wg, wu, wd):
            a, b = span[e]
            xe = flat.index_select(0, rows_all[a:b])
            gate = F.silu(F.linear(xe, wg))
            up = F.linear(xe, wu)
            if lim is not None:
                gate = gate.clamp(max=lim)
                up = up.clamp(min=-lim, max=lim)
            outs_sorted[a:b] = F.linear(gate * up, wd)

        arena = self.arena
        hit_list = []
        miss_e = []
        for e in uniq.tolist():
            if pool.is_loaded(li, e):
                hit_list.append(e)
            else:
                miss_e.append(e)

        use_w4 = self._prefill_w4_enabled(arena)
        if use_w4:
            # M21.2: compute the experts straight from the packed W4 records with
            # grouped W4 GEMMs (gate/up/down); no bf16 unpack of the three
            # matrices per expert (M21.1: unpack + small GEMM was 0.4 ms/expert).
            xs = flat.index_select(0, rows_all).contiguous()
            eb = self.q4_eb
            chunk = int(self.prefill_chunk)
            pending = None
            n_chunks = 0
            bufs = staging = reader = None
            buf_busy = [None, None]  # M21.3: event of the async H2D copy from bufs[b]
            if miss_e:
                path = _quant.q4_layer_path(self.q4_dir, li)
                if not self._prefill_bufs:
                    self._prefill_bufs = [
                        torch.empty(chunk * eb, dtype=torch.uint8, pin_memory=True),
                        torch.empty(chunk * eb, dtype=torch.uint8, pin_memory=True),
                    ]
                    self._prefill_staging = torch.empty(chunk * eb, dtype=torch.uint8, device=dev)
                bufs = self._prefill_bufs
                staging = self._prefill_staging
                if self._q4_reader is None:
                    self._q4_reader = _Q4Reader(self._reader_workers)
                reader = self._q4_reader
                n_chunks = (len(miss_e) + chunk - 1) // chunk

                def submit(ci):
                    b = ci % 2
                    ev = buf_busy[b]
                    if ev is not None:
                        # the reader threads may only refill bufs[b] once the
                        # previous async H2D copy out of it has completed
                        ev.synchronize()
                    return reader.submit(path, miss_e[ci * chunk:(ci + 1) * chunk], eb, bufs[b])

                pending = submit(0)  # first read chunk overlaps the hit compute below
            if prof is not None:
                _ta = time.perf_counter()
                _t[0] = _ta - _p0
            if hit_list:
                for e in hit_list:
                    pool.touch(li, e)
                self._prefill_w4_dispatch(arena.slot_view(li), lambda e: arena.lookup(li, e),
                                          hit_list, span, xs, lim, outs_sorted)
            if prof is not None:
                _tb = time.perf_counter()
                _t[1] = _tb - _ta
                _ta = _tb
            if miss_e:
                for ci in range(n_chunks):
                    part = miss_e[ci * chunk:(ci + 1) * chunk]
                    b = ci % 2
                    for f in pending:
                        f.result()
                    npart = len(part)
                    # M21.3: async H2D (ordered on the stream before everything
                    # below that reads `staging`); the pinned buffer is recycled
                    # two chunks later, guarded by the copy event in submit().
                    staging[:npart * eb].copy_(bufs[b][:npart * eb], non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record()
                    buf_busy[b] = ev
                    if ci + 1 < n_chunks:
                        pending = submit(ci + 1)  # reads overlap the compute below
                    new_desired = []  # (expert, slot) allocated to the arena this chunk
                    trans = []  # (expert, staging index) for experts not kept in the arena
                    for j, e in enumerate(part):
                        raw = staging[j * eb:(j + 1) * eb]
                        if e in desired:
                            slot = arena.alloc(li, e, protect=desired)  # counts the miss
                            arena.slot_view(li)[slot].copy_(raw, non_blocking=True)
                            new_desired.append((e, slot))
                        else:
                            self.stats.expert_misses += 1
                            self.stats.per_layer_experts.setdefault(li, set()).add(e)
                            trans.append((e, j))
                        self.stats.reads += 1
                        self.stats.bytes_read += eb
                        self.stats.expert_reads += 1
                        self.stats.expert_bytes += eb
                    # M21.3: compute this chunk's experts right away so the GEMMs
                    # overlap the reads of the next chunks (was deferred to the
                    # end of the layer, serialised after the last read).
                    if new_desired:
                        slot_of = {e: s for e, s in new_desired}
                        self._prefill_w4_dispatch(arena.slot_view(li), lambda e: slot_of[e],
                                                  [e for e, _ in new_desired], span, xs, lim,
                                                  outs_sorted)
                    if trans:
                        idx_of = {e: j for e, j in trans}
                        self._prefill_w4_dispatch(staging, lambda e: idx_of[e],
                                                  [e for e, _ in trans], span, xs, lim,
                                                  outs_sorted)
            if prof is not None:
                _p2 = time.perf_counter()
                _t[2] = _p2 - _ta
            if prune:
                # M21.2 fix: without this the arena keeps the pre-prefill LRU
                # order and early decode steps miss (hit 93.4% -> 92.8%,
                # 0.070 -> 0.077 GB/tok measured by m20_bench).
                pool.commit_prefill(li, desired_order, fixed=fixed_list)
        else:
            # ---- M5b/M19 path: unpack each record to bf16 scratch, then F.linear

            arena = self.arena
            hit_list = []
            miss_e = []
            for e in uniq.tolist():
                if pool.is_loaded(li, e):
                    hit_list.append(e)
                else:
                    miss_e.append(e)
            for e in hit_list:
                pool.touch(li, e)
                if arena is not None:
                    wg, wu, wd = self._unpack_raw_to_scratch(
                        arena.slot_view(li)[arena.lookup(li, e)])
                    run(e, wg, wu, wd)
                else:
                    mod = experts_mod[e]
                    run(e, mod.gate_proj.weight, mod.up_proj.weight, mod.down_proj.weight)
            if prof is not None:
                _p1 = time.perf_counter()
                _t[0] = _p1 - _p0

            if miss_e:
                eb = self.q4_eb
                path = _quant.q4_layer_path(self.q4_dir, li)
                chunk = int(self.prefill_chunk)
                if not self._prefill_bufs:
                    self._prefill_bufs = [
                        torch.empty(chunk * eb, dtype=torch.uint8, pin_memory=True),
                        torch.empty(chunk * eb, dtype=torch.uint8, pin_memory=True),
                    ]
                    self._prefill_staging = torch.empty(chunk * eb, dtype=torch.uint8, device=dev)
                bufs = self._prefill_bufs
                staging = self._prefill_staging
                if self._q4_reader is None:
                    self._q4_reader = _Q4Reader(self._reader_workers)
                reader = self._q4_reader
                n_chunks = (len(miss_e) + chunk - 1) // chunk

                def submit(ci):
                    return reader.submit(path, miss_e[ci * chunk:(ci + 1) * chunk], eb, bufs[ci % 2])

                pending = submit(0)
                for ci in range(n_chunks):
                    part = miss_e[ci * chunk:(ci + 1) * chunk]
                    for f in pending:
                        f.result()
                    npart = len(part)
                    staging[:npart * eb].copy_(bufs[ci % 2][:npart * eb], non_blocking=False)
                    if ci + 1 < n_chunks:
                        pending = submit(ci + 1)  # reads overlap the compute below
                    for j, e in enumerate(part):
                        raw = staging[j * eb:(j + 1) * eb]
                        if arena is not None:
                            if e in desired:
                                slot = arena.alloc(li, e, protect=desired)  # counts the miss
                                arena.slot_view(li)[slot].copy_(raw, non_blocking=True)
                                wg, wu, wd = self._unpack_raw_to_scratch(arena.slot_view(li)[slot])
                            else:
                                self.stats.expert_misses += 1
                                self.stats.per_layer_experts.setdefault(li, set()).add(e)
                                wg, wu, wd = self._unpack_raw_to_scratch(raw)
                            run(e, wg, wu, wd)
                        elif e in desired:
                            sd = self._unpack_record_sd(raw)
                            mod = experts_mod[e]
                            res = mod.load_state_dict(sd, strict=False, assign=True)
                            if res.missing_keys or res.unexpected_keys:
                                raise RuntimeError(f"prefill q4 assign mismatch L{li} e{e}")
                            run(e, mod.gate_proj.weight, mod.up_proj.weight, mod.down_proj.weight)
                        else:
                            for (name, poff, pbytes, soff, sbytes, zoff, zpb, rows, cols), out_t in zip(mats, scratch):
                                packed = raw[poff:poff + pbytes].view(rows, cols // 2)
                                scales = raw[soff:soff + sbytes].view(torch.float16).reshape(rows, cols // g)
                                zp_t = raw[zoff:zoff + zpb * rows].view(rows, zpb) if zpb else None
                                _quant.gpu_unpack_g32(packed, scales, g, out=out_t, zp=zp_t)
                            run(e, scratch[0], scratch[1], scratch[2])
                        self.stats.reads += 1
                        self.stats.bytes_read += eb
                        self.stats.expert_reads += 1
                        self.stats.expert_bytes += eb
                        if arena is None:
                            self.stats.expert_misses += 1
                            self.stats.per_layer_experts.setdefault(li, set()).add(e)

            if prof is not None:
                _p2 = time.perf_counter()
                _t[2] = _p2 - _p1
            if prune:
                pool.commit_prefill(li, desired_order, fixed=fixed_list)
        new_x = outs_sorted.index_select(0, inv_gpu).view(n_tok, k, h)
        y = (new_x.type(topk_weight.dtype).mul_(topk_weight.unsqueeze(-1)).sum(dim=1)
             .type(new_x.dtype))
        if prof is not None:
            _p3 = time.perf_counter()
            _t[3] = _p3 - _p2
            for _k, _v in zip(("prep", "hit", "miss", "tail"), _t):
                prof[_k] = prof.get(_k, 0.0) + _v
            prof["n_hit"] = prof.get("n_hit", 0) + len(hit_list)
            prof["n_miss"] = prof.get("n_miss", 0) + len(miss_e)
        return y.view(bsz, n_tok, h)

    # ---- per-layer streaming -------------------------------------------
    def _load_layer(self, i: int) -> None:
        layer = self.layers[i]
        p = f"model.layers.{i}."
        self._load_into(layer.attention, p + "attention.")
        self._load_into(layer.input_layernorm, p + "input_layernorm.")
        self._load_into(layer.post_attention_layernorm, p + "post_attention_layernorm.")
        mlp = layer.mlp
        if hasattr(mlp, "gate"):
            self._load_into(mlp.gate, p + "mlp.gate.")
            self._load_into(mlp.shared_experts, p + "mlp.shared_experts.")
        else:
            self._load_into(mlp, p + "mlp.")
        self.stats.layer_loads += 1

    def _release_layer(self, i: int) -> None:
        if not self.release_after_layer:
            return
        layer = self.layers[i]
        to_meta(layer.attention)
        to_meta(layer.input_layernorm)
        to_meta(layer.post_attention_layernorm)
        mlp = layer.mlp
        if hasattr(mlp, "gate"):
            to_meta(mlp.gate)
            to_meta(mlp.shared_experts)
        else:
            to_meta(mlp)
        self.pool.drop_layer(i)
        self.stats.layer_releases += 1

    def _install_layer_hooks(self) -> None:
        for i, layer in enumerate(self.layers):
            layer.register_forward_pre_hook(lambda m, inp, i=i: self._load_layer(i))
            layer.register_forward_hook(lambda m, inp, out, i=i: self._release_layer(i))

    def _patch_moe_blocks(self) -> None:
        for i, layer in enumerate(self.layers):
            mlp = layer.mlp
            if hasattr(mlp, "gate"):
                mlp._m3_pool = self.pool
                mlp._m3_layer_idx = i
                mlp.forward = types.MethodType(_stream_moe_forward, mlp)

    # ---- eager helpers (reference model / tests) ------------------------
    def materialize_nonexperts(self) -> None:
        """Load attention/norm/router/shared-expert weights of every layer (no routed experts)."""
        for i in range(self.num_layers):
            self._load_layer(i)

    def materialize_layer(self, i: int) -> None:
        """Load all of layer i including every routed expert (no streaming)."""
        self._load_layer(i)
        mlp = self.layers[i].mlp
        if hasattr(mlp, "gate"):
            for e in self.sw.experts_of_layer(i):
                if not self.pool.is_loaded(i, e):
                    self.pool.ensure(i, e)

    def materialize_all(self) -> None:
        for i in range(self.num_layers):
            self.materialize_layer(i)

    # ---- M15: KDA decode layer graphs -----------------------------------
    # A KDA attention layer (35 of 42) is ~100 small eager ops per decode token
    # (7 linears, 3 short convs, the fla recurrent KDA kernel, gated RMSNorm)
    # and Python dispatch gaps dominate its 1.9 ms/layer wall time.  We capture
    # the whole attention forward per layer into a CUDA graph.  State handling:
    # fla writes the KDA recurrent state in place (``inplace_final_state``) and
    # ShortConvolution updates its conv cache in place for T==1, so the graph
    # operates on runtime-owned static state buffers; the wrapper copies the
    # cache's state into them before replay and writes it back after replay so
    # any TrackedCache (fresh / restored from a prefix snapshot / cloned) works
    # and no two caches ever alias the graph buffers.
    # ---- M19: int8 KDA projections --------------------------------------
    _KDA_W8_PROJS = ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "o_proj")

    def _install_kda_w8_projections(self) -> int:
        """Quantise the 6 big KDA projection linears to row-wise int8 (M19).

        Called right after ``materialize_nonexperts`` and before the KDA
        decode graphs are captured.  ``LLADA3_NO_KDA_W8=1`` disables.
        """
        if (self.device.type != "cuda" or not self.resident_layers
                or not self.rc.kda_w8):
            return 0
        t0 = time.time()
        n = 0
        for li, layer in enumerate(self.layers):
            if getattr(layer, "attention_layer_type", "attention") == "attention":
                continue
            attn = layer.attention
            for name in self._KDA_W8_PROJS:
                lin = getattr(attn, name, None)
                if not isinstance(lin, nn.Linear):
                    continue
                w = lin.weight
                if w.device.type != "cuda" or w.dim() != 2:
                    continue
                rows, k = int(w.shape[0]), int(w.shape[1])
                bk, nw = _w8_launch_cfg(rows, k)
                if not bk:
                    continue
                try:
                    wq, sc = _quant.quantize_w8_rowwise(w.detach(), chunk=4096)
                    setattr(attn, name, _W8Linear(wq, sc, block_k=bk, num_warps=nw))
                    n += 1
                except Exception as exc:  # noqa: BLE001
                    print(f"[rt] KDA W8 skipped for layer {li} {name}: "
                          f"{type(exc).__name__}: {exc}", file=sys.stderr)
        self.kda_w8_seconds = time.time() - t0
        self.kda_w8_modules = n
        return n

    # ---- M22.1: int8 dense L0-1 MLP + shared experts ---------------------
    def _install_nonexpert_w8(self) -> int:
        """Quantise the bf16 non-expert MLPs to row-wise int8 (M22.1).

        Targets: the dense MLPs of the first ``first_k_dense_replace`` (2)
        layers and the 40 routed layers' ``shared_experts`` MLP -- 3 linears
        each (gate/up/down), 126 matrices, ~661 MB of bf16 weights that are
        read once per decode step and reused for every token.  They are
        replaced by :class:`_W8Linear` (single-token decode runs the int8
        row-GEMV; prefill/multi-token dequantises and uses the bf16 linear).
        Must run after ``materialize_nonexperts`` and before any graph is
        captured.  ``LLADA3_NO_NONEXPERT_W8=1`` disables.
        """
        self.nonexpert_w8_seconds = 0.0
        self.nonexpert_w8_modules = 0
        self.nonexpert_w8_saved_bytes = 0
        if (self.device.type != "cuda" or not self.resident_layers
                or not self.rc.nonexpert_w8):
            return 0
        t0 = time.time()
        targets = []
        n_dense = min(int(getattr(self.config, "first_k_dense_replace", 0) or 0),
                      self.num_layers)
        for li in range(n_dense):
            mlp = self.layers[li].mlp
            if not hasattr(mlp, "gate"):  # plain LLaDA3MoeMLP dense layer
                targets.append((f"layers.{li}.mlp", mlp))
        for li in range(n_dense, self.num_layers):
            se = getattr(self.layers[li].mlp, "shared_experts", None)
            if se is not None:
                targets.append((f"layers.{li}.mlp.shared_experts", se))
        n = 0
        saved = 0
        for tag, mlp in targets:
            for name in ("gate_proj", "up_proj", "down_proj"):
                lin = getattr(mlp, name, None)
                if not isinstance(lin, nn.Linear):
                    continue
                w = lin.weight
                if w.device.type != "cuda" or w.dim() != 2:
                    continue
                rows, k = int(w.shape[0]), int(w.shape[1])
                bk, nw = _w8_launch_cfg(rows, k)
                if not bk:
                    continue
                try:
                    wq, sc = _quant.quantize_w8_rowwise(w.detach(), chunk=4096)
                    saved += (w.numel() * w.element_size()
                              - (wq.numel() + sc.numel() * sc.element_size()))
                    setattr(mlp, name, _W8Linear(wq, sc, block_k=bk, num_warps=nw))
                    n += 1
                except Exception as exc:  # noqa: BLE001
                    print(f"[rt] nonexpert W8 skipped for {tag} {name}: "
                          f"{type(exc).__name__}: {exc}", file=sys.stderr)
        self.nonexpert_w8_seconds = time.time() - t0
        self.nonexpert_w8_modules = n
        self.nonexpert_w8_saved_bytes = int(saved)
        return n

    def _make_kda_graph_state(self, layer_idx: int) -> dict:
        attn = self.layers[layer_idx].attention
        dev = self.device
        H = int(attn.num_heads)
        hk = int(attn.head_k_dim)
        hd = int(attn.head_dim)
        kdim = int(attn.q_proj.out_features)
        vdim = int(attn.v_proj.out_features)
        W = int(attn.conv_size)
        dtype = torch.bfloat16
        rec = torch.zeros((1, H, hk, hd), dtype=torch.float32, device=dev)
        convs = (
            torch.zeros((1, kdim, W), dtype=dtype, device=dev),
            torch.zeros((1, kdim, W), dtype=dtype, device=dev),
            torch.zeros((1, vdim, W), dtype=dtype, device=dev),
        )
        x = torch.zeros((1, 1, self.hidden_size), dtype=torch.bfloat16, device=dev)
        out = torch.empty_like(x)
        return {"x": x, "out": out, "rec": rec, "convs": convs,
                "orig": attn.forward, "graph": None, "layer": layer_idx}

    def _capture_kda_graph(self, layer_idx: int, st: dict) -> None:
        from transformers.cache_utils import DynamicLayer

        cache = TrackedCache()
        cache.seen = 0
        while len(cache.layers) <= layer_idx:
            cache.layers.append(DynamicLayer())
        cache.layers[layer_idx].keys = st["rec"]
        cache.layers[layer_idx].values = tuple(st["convs"])
        orig, x, out = st["orig"], st["x"], st["out"]

        def body():
            o, _, _ = orig(hidden_states=x, attention_mask=None,
                           past_key_value=cache, position_ids=None,
                           use_cache=True)
            out.copy_(o)

        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                body()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        rec_bak = st["rec"].clone()
        conv_bak = [c.clone() for c in st["convs"]]
        st["rec"].copy_(rec_bak)
        for c, b in zip(st["convs"], conv_bak):
            c.copy_(b)
        # The warmup runs replaced cache.layers[li].keys with a fresh temp
        # tensor (fla assigns the new recurrent state back to the cache), so
        # re-point the cache at the static input buffers before capturing --
        # otherwise the graph would read the stale warmup output instead of
        # st["rec"] (which is refreshed from the real cache before replay).
        cache.layers[layer_idx].keys = st["rec"]
        cache.layers[layer_idx].values = tuple(st["convs"])
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        torch.cuda.synchronize()
        # fla's public fused_recurrent_kda passes inplace_final_state=False, so
        # the graph writes the updated KDA state into a NEW tensor (from the
        # graph pool); capture which tensor the forward assigned to the cache.
        st["rec_out"] = cache.layers[layer_idx].keys
        st["conv_out"] = tuple(cache.layers[layer_idx].values)
        st["rec"].copy_(rec_bak)
        for c, b in zip(st["convs"], conv_bak):
            c.copy_(b)
        st["graph"] = g

    def _install_kda_graph_forward(self, layer_idx: int, st: dict) -> None:
        li = layer_idx
        orig = st["orig"]
        rec_in, conv_in = st["rec"], st["convs"]
        rec_out, conv_out = st["rec_out"], st["conv_out"]
        x, out, graph = st["x"], st["out"], st["graph"]

        def fwd(hidden_states, attention_mask=None, past_key_value=None,
                position_ids=None, use_cache=False, **kw):
            if (not torch.is_grad_enabled() and past_key_value is not None
                    and isinstance(hidden_states, torch.Tensor)
                    and hidden_states.ndim == 3 and hidden_states.shape[0] == 1
                    and hidden_states.shape[1] == 1
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.is_cuda):
                layers = getattr(past_key_value, "layers", None)
                if layers is not None and len(layers) > li:
                    ly = layers[li]
                    keys = getattr(ly, "keys", None)
                    vals = getattr(ly, "values", None)
                    if (torch.is_tensor(keys) and keys.shape == rec_in.shape
                            and keys.dtype == rec_in.dtype and vals is not None
                            and len(vals) == 3):
                        ok = True
                        for v, c in zip(vals, conv_in):
                            if (not torch.is_tensor(v) or v.shape != c.shape
                                    or v.dtype != c.dtype):
                                ok = False
                                break
                        if ok:
                            rec_in.copy_(keys)
                            for v, c in zip(vals, conv_in):
                                c.copy_(v)
                            x.copy_(hidden_states)
                            graph.replay()
                            keys.copy_(rec_out)
                            for v, c in zip(vals, conv_out):
                                v.copy_(c)
                            return out, None, past_key_value
            return orig(hidden_states, attention_mask=attention_mask,
                        past_key_value=past_key_value,
                        position_ids=position_ids, use_cache=use_cache, **kw)

        self.layers[li].attention.forward = fwd

    def _build_kda_layer_graphs(self) -> int:
        if (not self.use_kda_layer_graph or self.device.type != "cuda"
                or not self.resident_layers):
            return 0
        t0 = time.time()
        n = 0
        for li, layer in enumerate(self.layers):
            if getattr(layer, "attention_layer_type", "attention") == "attention":
                continue
            attn = layer.attention
            try:
                if attn.q_proj.weight.device.type != "cuda":
                    continue
                st = self._make_kda_graph_state(li)
                self._capture_kda_graph(li, st)
                self._install_kda_graph_forward(li, st)
                self._kda_g[li] = st
                n += 1
            except Exception as exc:  # noqa: BLE001
                print(f"[rt] KDA layer graph disabled for layer {li}: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr)
        self.kda_graph_seconds = time.time() - t0
        return n

    # ---- M18a: MoE aux layer graphs (router gate + shared expert) -------
    def _capture_aux_graph(self, body):
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                body()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        torch.cuda.synchronize()
        return graph

    def _make_gate_forward(self, li: int, graph):
        st = self._gate_g[li]
        x, idx, w, logits, orig = st["x"], st["idx"], st["w"], st["logits"], st["orig"]
        H = self.hidden_size

        def fwd(hidden_states, *a, **kw):
            if (not torch.is_grad_enabled() and isinstance(hidden_states, torch.Tensor)
                    and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
                    and hidden_states.shape == (1, 1, H)):
                x.copy_(hidden_states)
                graph.replay()
                return idx, w, logits
            return orig(hidden_states, *a, **kw)

        return fwd

    def _make_se_forward(self, li: int, graph):
        st = self._se_g[li]
        x, out, orig = st["x"], st["out"], st["orig"]
        H = self.hidden_size

        def fwd(hidden_states, *a, **kw):
            if (not torch.is_grad_enabled() and isinstance(hidden_states, torch.Tensor)
                    and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
                    and hidden_states.shape == (1, 1, H)):
                x.copy_(hidden_states)
                graph.replay()
                return out
            return orig(hidden_states, *a, **kw)

        return fwd

    def _build_mlp_aux_graphs(self) -> int:
        """M18a: capture ``gate(x)`` and ``shared_experts(x)`` per MoE layer.

        Host breakdown before this: gate ~0.23 ms/layer and shared ~0.18 ms/layer
        of Python launch time for a handful of tiny kernels.  Both are stateless
        single-token functions, so one graph per layer replaces the dispatch with
        a replay; the wrapper copies the hidden state into a static buffer and
        returns static output tensors (stream order makes reuse safe -- the
        caller's consumer kernels are enqueued before the next layer's replay).
        ``LLADA3_NO_MLP_AUX_GRAPH=1`` disables.
        """
        if (not self.use_mlp_aux_graph or self.device.type != "cuda"
                or not self.resident_layers):
            return 0
        t0 = time.time()
        n = 0
        H = self.hidden_size
        dev = self.device
        for li, layer in enumerate(self.layers):
            mlp = layer.mlp
            gate = getattr(mlp, "gate", None)
            if gate is not None:
                try:
                    if gate.weight.device.type == "cuda":
                        k = int(gate.top_k)
                        ne = int(gate.num_experts)
                        x = torch.zeros((1, 1, H), dtype=torch.bfloat16, device=dev)
                        idx = torch.zeros((1, k), dtype=torch.long, device=dev)
                        w = torch.zeros((1, k), dtype=torch.float32, device=dev)
                        logits = torch.zeros((1, ne), dtype=torch.float32, device=dev)
                        orig = gate.forward

                        def body(_orig=orig, _x=x, _idx=idx, _w=w, _lg=logits):
                            o = _orig(_x)
                            _idx.copy_(o[0])
                            _w.copy_(o[1])
                            _lg.copy_(o[2])

                        g = self._capture_aux_graph(body)
                        x.zero_()
                        self._gate_g[li] = {"x": x, "idx": idx, "w": w,
                                            "logits": logits, "orig": orig}
                        gate.forward = self._make_gate_forward(li, g)
                        n += 1
                except Exception as exc:  # noqa: BLE001
                    print(f"[rt] gate graph disabled for layer {li}: "
                          f"{type(exc).__name__}: {exc}", file=sys.stderr)
            se = getattr(mlp, "shared_experts", None)
            if se is not None:
                try:
                    w0 = getattr(se, "gate_proj", None)
                    if w0 is not None and w0.weight.device.type == "cuda":
                        x = torch.zeros((1, 1, H), dtype=torch.bfloat16, device=dev)
                        out = torch.empty((1, 1, H), dtype=torch.bfloat16, device=dev)
                        orig = se.forward

                        def body(_orig=orig, _x=x, _out=out):
                            _out.copy_(_orig(_x))

                        g = self._capture_aux_graph(body)
                        x.zero_()
                        self._se_g[li] = {"x": x, "out": out, "orig": orig}
                        se.forward = self._make_se_forward(li, g)
                        n += 1
                except Exception as exc:  # noqa: BLE001
                    print(f"[rt] shared-expert graph disabled for layer {li}: "
                          f"{type(exc).__name__}: {exc}", file=sys.stderr)
        self.mlp_aux_graph_seconds = time.time() - t0
        return n

    def _install_rmsnorm_fastpath(self) -> None:
        """M18: replace LLaDA3MoeRMSNorm.forward with a single Triton kernel.

        The official forward is ~7 torch ops per call (float cast, pow, mean,
        add, rsqrt, mul, weight mul, cast) and is called 92x per decode step
        (2 per layer + 7 kv_a_layernorm + final norm).  Non-bf16 / CPU / odd
        shapes fall back to the original implementation.
        """
        if not self.rc.rmsnorm_fast:
            return
        M = import_official(self.meta_dir)
        cls = M.LLaDA3MoeRMSNorm
        if getattr(cls, "_m18_fastpath", False):
            return
        orig = cls.forward

        def fast(self, hidden_states):
            w = self.weight
            if (isinstance(hidden_states, torch.Tensor) and hidden_states.is_cuda
                    and hidden_states.dtype == torch.bfloat16
                    and w.is_cuda and w.dtype == torch.bfloat16 and w.is_contiguous()
                    and hidden_states.numel() > 0
                    and hidden_states.shape[-1] == w.numel()):
                x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
                try:
                    out = _quant.gpu_rmsnorm(x, w, float(self.variance_epsilon))
                    return out.view(hidden_states.shape)
                except Exception:  # noqa: BLE001
                    pass
            return orig(self, hidden_states)

        cls.forward = fast
        cls._m18_fastpath = True

    # ---- M18b: MLA layer decode graphs -----------------------------------
    # A single-token MLA decode is ~25 eager ops (q_proj, kv_a, kv_b, RoPE,
    # KV-cache cat, matmul-softmax-matmul, g_proj gate, dense) whose Python
    # dispatch + kernel gaps dominate its ~1.1 ms/layer.  We capture the whole
    # attention forward per layer against a static KV buffer of fixed capacity:
    #   * the new token is written at ``pos`` (index_copy_ reading a 1-element
    #     device tensor refreshed before replay),
    #   * attention runs over the whole capacity with an additive mask that is
    #     0 for positions <= L and finfo.min beyond (mask refreshed per step),
    #   * capacity starts at 128 and doubles on demand; growing re-captures the
    #     layer's graph with the new buffers and copies the valid rows over.
    # The TrackedCache DynamicLayer for the layer is kept pointing at a *view*
    # ``K[:, :, :L]`` / ``V[:, :, :L]`` of the static buffers, so snapshots see
    # the right data; any external tensors (prefill output, restored snapshot,
    # torch.cat from a multi-token/spec step) are copied into the buffers on the
    # next single-token call (detected via data_ptr).
    _MLA_GRAPH_BASE_CAP = 128

    class _MlaGraphFallback(Exception):
        pass

    def _mla_mask_for(self, cap: int) -> torch.Tensor:
        m = self._mla_mask_bufs.get(cap)
        if m is None:
            m = torch.zeros((1, 1, 1, cap), dtype=torch.bfloat16, device=self.device)
            self._mla_mask_bufs[cap] = m
        return m

    def _make_mla_graph_state(self, layer_idx: int, cap: int) -> dict:
        attn = self.layers[layer_idx].attention
        dev = self.device
        H = int(attn.num_heads)
        qk = int(attn.qk_head_dim)
        vd = int(attn.v_head_dim)
        rope = int(attn.qk_rope_head_dim)
        return {
            "layer": layer_idx,
            "cap": cap,
            "H": H,
            "qk": qk,
            "vd": vd,
            "K": torch.zeros((1, H, cap, qk), dtype=torch.bfloat16, device=dev),
            "V": torch.zeros((1, H, cap, vd), dtype=torch.bfloat16, device=dev),
            "pos": torch.zeros((1,), dtype=torch.long, device=dev),
            "x": torch.zeros((1, 1, self.hidden_size), dtype=torch.bfloat16, device=dev),
            "out": torch.empty((1, 1, self.hidden_size), dtype=torch.bfloat16, device=dev),
            "cos": torch.zeros((1, 1, rope), dtype=torch.bfloat16, device=dev),
            "sin": torch.zeros((1, 1, rope), dtype=torch.bfloat16, device=dev),
            "graph": None,
        }

    def _capture_mla_graph(self, layer_idx: int, st: dict) -> None:
        attn = self.layers[layer_idx].attention
        M = import_official(self.meta_dir)
        H, qk, vd = st["H"], st["qk"], st["vd"]
        nope = int(attn.qk_nope_head_dim)
        rope = int(attn.qk_rope_head_dim)
        lat = int(attn.kv_lora_rank)
        x, K, V, pos, out = st["x"], st["K"], st["V"], st["pos"], st["out"]
        cos_b, sin_b = st["cos"], st["sin"]
        mask = self._mla_mask_for(st["cap"])
        scale = float(attn.scaling)
        has_gate = attn.g_proj is not None

        def body():
            h = x
            q = attn.q_proj(h)
            q = q.view(1, 1, H, qk).transpose(1, 2)
            q_pass, q_rot = torch.split(q, [nope, rope], dim=-1)
            comp = attn.kv_a_proj_with_mqa(h)
            k_pass, k_rot = torch.split(comp, [lat, rope], dim=-1)
            k_pass = attn.kv_b_proj(attn.kv_a_layernorm(k_pass)).view(1, 1, H, nope + vd).transpose(1, 2)
            k_pass, v = torch.split(k_pass, [nope, vd], dim=-1)
            k_rot = k_rot.view(1, 1, 1, rope)
            if attn.config.rope_interleave:
                q_rot, k_rot = M.apply_rotary_pos_emb_interleave(q_rot, k_rot, cos_b, sin_b)
            else:
                q_rot, k_rot = M.apply_rotary_pos_emb(q_rot, k_rot, cos_b, sin_b)
            k_rot = k_rot.expand(*k_pass.shape[:-1], -1)
            query = torch.cat((q_pass, q_rot), dim=-1)
            key = torch.cat((k_pass, k_rot), dim=-1)
            K.index_copy_(2, pos, key)
            V.index_copy_(2, pos, v)
            aw = torch.matmul(query, K.transpose(2, 3)) * scale
            aw = aw + mask
            aw = torch.nn.functional.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)
            o = torch.matmul(aw, V).transpose(1, 2).contiguous()
            if has_gate:
                gate = attn.g_proj(h)
                gate = torch.sigmoid(gate.float()).type_as(h)
                if attn.gated_attention_proj_granularity_type == "head_wise":
                    o = o * gate[:, :, :, None]
                else:
                    o = o * gate.view(1, 1, H, vd)
            o = attn.dense(o.reshape(1, 1, -1))
            out.copy_(o)

        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                body()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        torch.cuda.synchronize()
        st["graph"] = graph

    def _grow_mla_graph(self, li: int, st: dict, L: int, src_k, src_v) -> None:
        cap = st["cap"]
        while cap < L + 1:
            cap *= 2
        new = self._make_mla_graph_state(li, cap)
        if L > 0:
            new["K"][:, :, :L].copy_(src_k)
            new["V"][:, :, :L].copy_(src_v)
        self._capture_mla_graph(li, new)
        old = st.get("graph")
        st.clear()
        st.update(new)
        old = None  # release the previous graph (its buffers were replaced)

    def _install_mla_graph_forward(self, layer_idx: int, st: dict) -> None:
        from transformers.cache_utils import DynamicLayer

        li = layer_idx
        orig = self.layers[li].attention.forward
        st["orig"] = orig
        H = self.hidden_size

        def fwd(hidden_states, attention_mask=None, position_ids=None,
                past_key_values=None, use_cache=False, cache_position=None,
                position_embeddings=None, **kw):
            ok = (not torch.is_grad_enabled()
                  and isinstance(hidden_states, torch.Tensor)
                  and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
                  and hidden_states.shape == (1, 1, H)
                  and past_key_values is not None
                  and position_embeddings is not None
                  and isinstance(getattr(past_key_values, "seen", None), int)
                  and not kw.get("output_attentions", False)
                  and getattr(past_key_values, "layers", None) is not None)
            if ok:
                L = int(past_key_values.seen)
                layers = past_key_values.layers
                while len(layers) <= li:
                    layers.append(DynamicLayer())
                ly = layers[li]
                try:
                    self._mla_prepare_state(li, st, ly, L, hidden_states, position_embeddings)
                except self._MlaGraphFallback:
                    ok = False
            if ok:
                st["graph"].replay()
                k = st["K"][:, :, :L + 1]
                v = st["V"][:, :, :L + 1]
                ly.keys = k
                ly.values = v
                ly.is_initialized = True
                ly.dtype = k.dtype
                ly.device = k.device
                return st["out"], None, past_key_values
            return orig(hidden_states, attention_mask=attention_mask,
                        position_ids=position_ids, past_key_values=past_key_values,
                        use_cache=use_cache, cache_position=cache_position,
                        position_embeddings=position_embeddings, **kw)

        self.layers[li].attention.forward = fwd

    def _mla_prepare_state(self, li: int, st: dict, ly, L: int,
                           hidden_states: torch.Tensor, position_embeddings) -> None:
        """Validate the cache layer, grow the static buffers if needed, refresh inputs."""
        H, qk, vd = st["H"], st["qk"], st["vd"]
        src_k = getattr(ly, "keys", None)
        src_v = getattr(ly, "values", None)
        if L > 0:
            want_k = (1, H, L, qk)
            want_v = (1, H, L, vd)
            if not (torch.is_tensor(src_k) and torch.is_tensor(src_v)
                    and tuple(src_k.shape) == want_k and tuple(src_v.shape) == want_v
                    and src_k.dtype == torch.bfloat16 and src_v.dtype == torch.bfloat16):
                raise self._MlaGraphFallback(
                    f"cache layer {li} mismatch got {getattr(src_k, 'shape', None)}/{getattr(src_v, 'shape', None)}")
        if L + 1 > st["cap"]:
            if L > 0 and src_k.data_ptr() == st["K"].data_ptr():
                self._grow_mla_graph(li, st, L, st["K"][:, :, :L], st["V"][:, :, :L])
            else:
                self._grow_mla_graph(li, st, L, src_k, src_v)
        elif L > 0 and src_k.data_ptr() != st["K"].data_ptr():
            # external state (prefill tensor / restored snapshot / multi-token cat)
            st["K"][:, :, :L].copy_(src_k)
            st["V"][:, :, :L].copy_(src_v)
        cap = st["cap"]
        st["pos"].fill_(L)
        if self._mla_mask_state.get(cap) != L:
            mask = self._mla_mask_for(cap)
            if L + 1 < cap:
                mask[:, :, :, :L + 1].zero_()
                mask[:, :, :, L + 1:].fill_(torch.finfo(torch.bfloat16).min)
            else:
                mask.zero_()
            self._mla_mask_state[cap] = L
        st["x"].copy_(hidden_states)
        st["cos"].copy_(position_embeddings[0])
        st["sin"].copy_(position_embeddings[1])

    def _build_mla_layer_graphs(self) -> int:
        if (not self.use_mla_layer_graph or self.device.type != "cuda"
                or not self.resident_layers):
            return 0
        t0 = time.time()
        M = import_official(self.meta_dir)
        n = 0
        for li, layer in enumerate(self.layers):
            if getattr(layer, "attention_layer_type", "attention") != "attention":
                continue
            attn = layer.attention
            try:
                if attn.q_proj.weight.device.type != "cuda":
                    continue
                if attn.q_lora_rank is not None:
                    continue  # graph body implements the q_lora_rank=None branch
                if attn.g_proj is not None and attn.gated_attention_proj_granularity_type != "head_wise":
                    continue
                st = self._make_mla_graph_state(li, self._MLA_GRAPH_BASE_CAP)
                self._capture_mla_graph(li, st)
                self._install_mla_graph_forward(li, st)
                self._mla_g[li] = st
                n += 1
            except Exception as exc:  # noqa: BLE001
                print(f"[rt] MLA layer graph disabled for layer {li}: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr)
        self.mla_graph_seconds = time.time() - t0
        return n

    # ---- inference ------------------------------------------------------
    @torch.inference_mode()
    def forward_step(self, input_ids: Optional[torch.Tensor] = None,
                     cache: Optional[TrackedCache] = None,
                     inputs_embeds: Optional[torch.Tensor] = None,
                     position_ids: Optional[torch.Tensor] = None):
        """Run one forward (prefill or single decode step).  Returns (last_hidden, cache).

        ``inputs_embeds`` (with optional 3-D M-RoPE ``position_ids`` of shape
        [3, batch, seq]) is used by the multimodal path (M13); plain text
        calls keep passing ``input_ids`` only.
        """
        if cache is None:
            cache = TrackedCache()
        seq_len = None
        if input_ids is not None:
            input_ids = input_ids.to(self.device)
            seq_len = int(input_ids.shape[1])
        if inputs_embeds is not None:
            inputs_embeds = inputs_embeds.to(device=self.device)
            seq_len = int(inputs_embeds.shape[1]) if seq_len is None else seq_len
        out = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        cache.seen += int(seq_len or 0)
        return out.last_hidden_state, cache

    @torch.inference_mode()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if (self._lmhead_w8 is not None and hidden.is_cuda
                and hidden.dtype == torch.bfloat16 and hidden.ndim == 3
                and hidden.shape[0] == 1 and hidden.shape[1] == 1
                and hidden.is_contiguous()):
            out = torch.empty((self.vocab_size,), dtype=torch.bfloat16, device=hidden.device)
            _quant.gpu_w8_gemv(hidden.view(-1), self._lmhead_w8, self._lmhead_w8_scale,
                               out=out, block_n=8, block_k=512, num_warps=4)
            return out.view(1, 1, self.vocab_size)
        return self.lm_head(hidden)

    def reset_stats(self) -> None:
        self.stats = StreamStats()


# --------------------------------------------------------------------------
# greedy AR helper
# --------------------------------------------------------------------------
@torch.inference_mode()
def greedy_generate(rt: StreamingLLaDA3, prompt_ids: List[int], new_tokens: int = 4,
                    verbose: bool = False):
    cache = TrackedCache()
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    hidden, cache = rt.forward_step(ids, cache)
    step_logits = [rt.logits(hidden).float().cpu()]  # [1, T, V]
    out_ids = list(prompt_ids)
    for _ in range(new_tokens):
        last = step_logits[-1][0, -1]
        nxt = int(torch.argmax(last))
        out_ids.append(nxt)
        hidden, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        step_logits.append(rt.logits(hidden).float().cpu())
        if verbose:
            top = torch.topk(step_logits[-1][0, -1], 5)
            print(f"  tok {nxt} top5 ids={top.indices.tolist()} p={[round(v, 3) for v in top.values.tolist()]}")
    return out_ids, step_logits, cache
