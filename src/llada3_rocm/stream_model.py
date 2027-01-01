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
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # package import
    from .weights import ShardedWeights
    from . import quant as _quant
except ImportError:  # direct sys.path use (probe scripts)
    import os

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from llada3_rocm.weights import ShardedWeights  # type: ignore
    from llada3_rocm import quant as _quant  # type: ignore


DEFAULT_META_DIR = r"E:/LLaDA3-ROCm/weights/meta"
DEFAULT_SHARD_DIR = r"E:/LLaDA3-ROCm/weights/hf_bf16"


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
def _stream_moe_forward(self, hidden_states):
    """Router-first streaming MoE.

    Same math / accumulation order as the official ``forward + moe_infer`` (kept
    for ``patch_moe=False``), but:
    * one device->host copy of ``topk_idx`` per layer (instead of unique +
      numpy syncs), used both to pick the experts to materialise and to group
      tokens per expert;
    * the per-expert dispatch is done on the host numpy arrays with tiny
      gather / index puts, so the GPU queue never stalls mid-layer.
    """
    identity = hidden_states
    bsz, seq_len, h = hidden_states.shape
    topk_idx, topk_weight, router_logits = self.gate(hidden_states)  # router-first
    pool = self._m3_pool
    li = self._m3_layer_idx
    n_tok, k = topk_idx.shape
    idx_cpu = topk_idx.cpu().numpy()
    flat = hidden_states.reshape(-1, h)
    if n_tok == 1:
        # decode fast path: every selected expert sees the same single token, so
        # no per-expert gather index tensors (== no tiny H2D copies per expert).
        order = idx_cpu[0].tolist()  # k distinct expert ids, in k order
        seen = set()
        for e in order:
            if e not in seen:
                pool.ensure(li, e)
                seen.add(e)
        # inline LLaDA3MoeMLP.forward (skips the nn.Module.__call__ layer for the
        # 8 experts x 40 layers = 320 calls per token); same ops, same order.
        exps = self.experts
        lim = self.expert_swiglu_limit
        outs = []
        for e in order:
            exp = exps[e]
            gate = F.silu(F.linear(flat, exp.gate_proj.weight))
            up = F.linear(flat, exp.up_proj.weight)
            if lim is not None:
                gate = gate.clamp(max=lim)
                up = up.clamp(min=-lim, max=lim)
            outs.append(F.linear(gate * up, exp.down_proj.weight))
        outs = torch.stack(outs, dim=0)  # [k, 1, h]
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
        self.rt.stats.expert_misses += 1
        self.rt.stats.per_layer_experts.setdefault(layer_idx, set()).add(e)
        self.lru[key] = None
        if self.per_layer_capacity:
            self.by_layer.setdefault(layer_idx, OrderedDict())[e] = None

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
    ):
        self.meta_dir = meta_dir
        self.shard_dir = shard_dir or DEFAULT_SHARD_DIR
        self.device = torch.device(device)
        self.stats = StreamStats()
        self.sw = ShardedWeights(meta_dir, shard_dir=self.shard_dir)
        self.q4_dir = q4_dir
        self.q4_layout = _quant.load_layout(q4_dir) if q4_dir is not None else None
        self._q4_fhs: Dict[int, object] = {}
        if self.q4_layout is not None:
            L = self.q4_layout
            self.q4_eb = int(L["expert_bytes"])
            self.q4_group = int(L["group"])
            self._q4_mats = tuple(
                (m["name"] + ".weight", m["packed_off"], m["packed_bytes"],
                 m["scales_off"], m["scales_bytes"], m["rows"], m["cols"])
                for m in L["matrices"]
            )
        self._missing_shards = set()
        if shard_names is not None:
            # explicit shard subset (for partial-weight tests)
            self._allowed = set(shard_names)
        else:
            self._allowed = None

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

        # router experts
        self.pool = ExpertLRU(self, expert_cache, per_layer_capacity=per_layer_cache)
        # NOTE: both streaming and eager models use the same LRU object type; the
        # eager reference simply pre-fills it (capacity = #experts) so no eviction.
        self.patch_moe = patch_moe
        self.resident_layers = resident_layers
        self.release_after_layer = release_after_layer and not resident_layers
        if resident_layers:
            # M5: all non-expert tensors stay on the device for the whole session
            # (42 layers x ~134MB + dense layers = 5.63GB) -> no per-forward reload.
            self.materialize_nonexperts()
            # gate.forward does weight.type(torch.float32) on every call; keeping
            # the router weight in fp32 makes that a no-op (saves a 5MB cast x40/layer-step)
            for layer in self.layers:
                if hasattr(layer.mlp, "gate"):
                    g = layer.mlp.gate
                    g._parameters["weight"] = nn.Parameter(g.weight.detach().float(), requires_grad=False)
            install_hooks = False
        if install_hooks is None:
            install_hooks = True
        if install_hooks:
            self._install_layer_hooks()
        if patch_moe:
            self._patch_moe_blocks()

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
        g = self.q4_group
        sd = {}
        for name, poff, pbytes, soff, sbytes, rows, cols in self._q4_mats:
            packed = raw[poff:poff + pbytes].view(rows, cols // 2)
            scales = raw[soff:soff + sbytes].view(torch.float16).reshape(rows, cols // g)
            sd[name] = _quant.gpu_unpack_g32(packed, scales, g)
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

    # ---- inference ------------------------------------------------------
    @torch.inference_mode()
    def forward_step(self, input_ids: torch.Tensor, cache: Optional[TrackedCache] = None):
        """Run one forward (prefill or single decode step).  Returns (last_hidden, cache)."""
        if cache is None:
            cache = TrackedCache()
        input_ids = input_ids.to(self.device)
        out = self.model(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        cache.seen += input_ids.shape[1]
        return out.last_hidden_state, cache

    @torch.inference_mode()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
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
