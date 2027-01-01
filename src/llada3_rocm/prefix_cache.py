"""M8: prefix state cache -- reuse a full ``TrackedCache`` across requests.

A snapshot is a deep copy of every layer state in a :class:`TrackedCache`
after a prefix of tokens has been processed:

* KDA layers: ``layers[i].keys`` is the recurrent state ``[1, H, K, V]`` fp32
  and ``layers[i].values`` is the tuple of 3 short-conv states (fixed size,
  ~2.2 MB per layer);
* MLA layers: ``layers[i].keys`` / ``values`` are ``[1, heads, T, dim]``
  (grows with T: 20 KB / token / layer -> 140 KB / token over 7 layers).

:class:`PrefixCache` keeps a small LRU of snapshots keyed by the exact
token-id sequence they cover.  When a new prompt starts with a cached token
sequence, the snapshot is cloned into a fresh ``TrackedCache`` and the caller
only prefills the remaining suffix (see ``server.ChatEngine``).  Cloning on
restore keeps later mutations (decode steps, speculative commits) from ever
touching the saved copy.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .stream_model import TrackedCache

__all__ = [
    "snapshot_cache",
    "restore_cache",
    "PrefixCache",
]


# --------------------------------------------------------------------------
# deep clone helpers (tensors + tuple/list of tensors, None passes through)
# --------------------------------------------------------------------------
def _clone(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, tuple):
        return tuple(_clone(x) for x in obj)
    if isinstance(obj, list):
        return [_clone(x) for x in obj]
    return obj


def _nbytes(obj: Any) -> int:
    if torch.is_tensor(obj):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, (tuple, list)):
        return sum(_nbytes(x) for x in obj)
    return 0


def snapshot_cache(cache: TrackedCache) -> Dict[str, Any]:
    """Deep-copy every layer state of ``cache`` into a plain dict."""
    layers: List[Dict[str, Any]] = []
    total = 0
    for lay in cache.layers:
        k = _clone(getattr(lay, "keys", None))
        v = _clone(getattr(lay, "values", None))
        layers.append({"keys": k, "values": v})
        total += _nbytes(k) + _nbytes(v)
    return {"seen": int(cache.seen), "layers": layers, "bytes": total}


def restore_cache(saved: Dict[str, Any]) -> TrackedCache:
    """Build a fresh :class:`TrackedCache` cloned from a snapshot."""
    from transformers.cache_utils import DynamicLayer

    cache = TrackedCache()
    for st in saved["layers"]:
        lay = DynamicLayer()
        lay.keys = _clone(st["keys"])
        lay.values = _clone(st["values"])
        if torch.is_tensor(lay.keys):
            # DynamicLayer.update() lazy-initialises (and wipes) keys/values
            # unless is_initialized is already True.
            lay.is_initialized = True
            lay.dtype = lay.keys.dtype
            lay.device = lay.keys.device
        cache.layers.append(lay)
    cache.seen = int(saved["seen"])
    return cache


# --------------------------------------------------------------------------
# LRU of snapshots keyed by the exact token prefix
# --------------------------------------------------------------------------
class PrefixCache:
    """LRU cache of ``(tokens, TrackedCache snapshot)`` entries.

    ``find(prompt_ids)`` returns the entry whose token sequence is the longest
    exact prefix of ``prompt_ids[:-1]`` (at least ``min_prefix`` tokens; the
    last prompt token is never matched because the caller needs a forward to
    obtain the logits for the next token).  ``save(tokens, cache)`` snapshots
    a cache whose ``seen`` equals ``len(tokens)``.
    """

    def __init__(self, max_entries: int = 4, min_prefix: int = 32,
                 max_tokens: int = 8192, max_bytes: int = 1_200_000_000,
                 enabled: bool = True):
        self.max_entries = max(1, int(max_entries))
        self.min_prefix = max(1, int(min_prefix))
        self.max_tokens = int(max_tokens)
        self.max_bytes = int(max_bytes)
        self.enabled = bool(enabled)
        self.entries: List[Dict[str, Any]] = []  # oldest -> newest (LRU)
        self.stats: Dict[str, int] = {
            "hits": 0, "misses": 0, "saves": 0, "evicts": 0,
            "reused_tokens": 0, "bytes": 0,
        }

    # ---- lookup -------------------------------------------------------
    def has(self, tokens: Sequence[int]) -> bool:
        """True when an entry with exactly these tokens already exists."""
        toks = tuple(int(t) for t in tokens)
        return any(e["tokens"] == toks for e in self.entries)

    def find(self, prompt_ids: Sequence[int]) -> Optional[Dict[str, Any]]:
        """Longest cached token prefix of ``prompt_ids[:-1]`` (or None)."""
        if not self.enabled:
            return None
        # Fast path: ints stay ints in CPython; fall back to tuple compare.
        n = len(prompt_ids)
        target = prompt_ids[:-1]
        best_i = -1
        best_len = 0
        for i, e in enumerate(self.entries):
            toks = e["tokens"]
            ln = len(toks)
            if ln < self.min_prefix or ln <= best_len or ln > len(target):
                continue
            if tuple(int(t) for t in target[:ln]) == toks:
                best_i = i
                best_len = ln
        if best_i < 0:
            self.stats["misses"] += 1
            return None
        entry = self.entries.pop(best_i)  # move to newest
        entry["uses"] = int(entry.get("uses", 0)) + 1
        self.entries.append(entry)
        self.stats["hits"] += 1
        self.stats["reused_tokens"] += best_len
        return entry

    def restore(self, entry: Dict[str, Any]) -> TrackedCache:
        """Clone the entry's snapshot into a fresh cache."""
        return restore_cache(entry["state"])

    # ---- store --------------------------------------------------------
    def save(self, tokens: Sequence[int], cache: TrackedCache) -> Optional[Dict[str, Any]]:
        """Snapshot ``cache`` under ``tokens`` (returns the entry or None)."""
        if not self.enabled:
            return None
        toks = tuple(int(t) for t in tokens)
        ln = len(toks)
        if ln < self.min_prefix or ln > self.max_tokens:
            return None
        if int(cache.seen) != ln:
            return None
        state = snapshot_cache(cache)
        size = int(state["bytes"])
        if size > self.max_bytes:
            return None
        # Replace an identical token prefix instead of duplicating it.
        for i, e in enumerate(self.entries):
            if e["tokens"] == toks:
                self.stats["bytes"] -= int(e["state"]["bytes"])
                self.entries.pop(i)
                break
        while self.entries and (len(self.entries) >= self.max_entries
                                or self.stats["bytes"] + size > self.max_bytes):
            old = self.entries.pop(0)
            self.stats["bytes"] -= int(old["state"]["bytes"])
            self.stats["evicts"] += 1
        entry = {"tokens": toks, "state": state, "uses": 0, "created": time.time()}
        self.entries.append(entry)
        self.stats["bytes"] += size
        self.stats["saves"] += 1
        return entry

    def clear(self) -> None:
        self.entries.clear()
        self.stats["bytes"] = 0

    def info(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "entries": len(self.entries),
            "tokens": [len(e["tokens"]) for e in self.entries],
            "bytes_mb": round(self.stats["bytes"] / 1e6, 1),
            "hits": self.stats["hits"],
            "misses": self.stats["misses"],
            "saves": self.stats["saves"],
            "evicts": self.stats["evicts"],
            "reused_tokens": self.stats["reused_tokens"],
        }
