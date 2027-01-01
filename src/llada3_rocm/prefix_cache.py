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

import os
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


def snapshot_cache(cache: TrackedCache, device: Optional[str] = None) -> Dict[str, Any]:
    """Deep-copy every layer state of ``cache`` into a plain dict.

    ``device`` offloads the snapshot: ``"cpu"``/``"pinned"`` (or ``"meta"``
    placeholder) copy the tensors to CPU / pinned CPU memory so the snapshot no
    longer occupies GPU VRAM; ``None`` keeps them on their current device.
    """
    layers: List[Dict[str, Any]] = []
    total = 0
    for lay in cache.layers:
        k = _clone(getattr(lay, "keys", None))
        v = _clone(getattr(lay, "values", None))
        if device in ("cpu", "pinned"):
            pin = device == "pinned"
            if torch.is_tensor(k) and k.is_cuda:
                k = k.to("cpu", non_blocking=True)
                if pin:
                    k = k.pin_memory()
            if torch.is_tensor(v):
                v = v.to("cpu", non_blocking=True)
                if pin:
                    v = v.pin_memory()
        layers.append({"keys": k, "values": v})
        total += _nbytes(k) + _nbytes(v)
    return {"seen": int(cache.seen), "layers": layers, "bytes": total,
            "device": device or "gpu"}


def restore_cache(saved: Dict[str, Any], device: Optional[str] = None) -> TrackedCache:
    """Build a fresh :class:`TrackedCache` cloned from a snapshot.

    ``device`` is the target device for the restored state (defaults to the
    snapshot's own device); pass ``"cuda"`` to move a CPU/pinned snapshot back
    onto the GPU.
    """
    from transformers.cache_utils import DynamicLayer

    cache = TrackedCache()
    for st in saved["layers"]:
        lay = DynamicLayer()
        lay.keys = _clone(st["keys"])
        lay.values = _clone(st["values"])
        if torch.is_tensor(lay.keys):
            if device is not None:
                lay.keys = lay.keys.to(device)
                if torch.is_tensor(lay.values):
                    lay.values = lay.values.to(device)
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
                 enabled: bool = True, storage: str = "gpu",
                 disk_dir: Optional[str] = None, checkpoint_every: int = 0):
        self.max_entries = max(1, int(max_entries))
        self.min_prefix = max(1, int(min_prefix))
        self.max_tokens = int(max_tokens)
        self.max_bytes = int(max_bytes)
        self.enabled = bool(enabled)
        # storage: "gpu" (default, snapshots stay on GPU), "cpu", "pinned"
        # (offload to CPU / pinned CPU), or "disk" (CPU snapshot + torch.save).
        self.storage = storage if storage in ("gpu", "cpu", "pinned", "disk") else "gpu"
        self.disk_dir = disk_dir
        # M9: save an intermediate checkpoint every N tokens during prefill so
        # that arbitrary prefix lengths (not just the final prompt) are reusable.
        self.checkpoint_every = max(0, int(checkpoint_every))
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
        """Clone the entry's snapshot into a fresh cache (moved to GPU when
        available and the snapshot was offloaded off the GPU)."""
        # disk-backed snapshots are materialised on demand
        if entry.get("disk_path"):
            entry["state"] = torch.load(entry["disk_path"], map_location="cpu",
                                        weights_only=False)
        state = entry["state"]
        target = None
        if state.get("device") in ("cpu", "pinned", "disk") and torch.cuda.is_available():
            target = "cuda"
        return restore_cache(state, device=target)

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
        offload = "cpu" if self.storage in ("cpu", "pinned", "disk") else None
        if self.storage == "pinned":
            offload = "pinned"
        state = snapshot_cache(cache, device=offload)
        size = int(state["bytes"])
        if size > self.max_bytes:
            return None
        entry: Dict[str, Any] = {"tokens": toks, "state": state, "uses": 0,
                                 "created": time.time(), "disk_path": None}
        if self.storage == "disk" and self.disk_dir:
            import os
            os.makedirs(self.disk_dir, exist_ok=True)
            path = os.path.join(self.disk_dir, f"prefix_{abs(hash(toks)) & 0x7fffffff:08x}.pt")
            torch.save(state, path)
            entry["disk_path"] = path
            entry["state"] = {"seen": state["seen"], "layers": [], "bytes": size,
                              "device": "disk"}
            size = int(size)  # budget still counts the bytes
        # Replace an identical token prefix instead of duplicating it.
        for i, e in enumerate(self.entries):
            if e["tokens"] == toks:
                self._free(e)
                self.entries.pop(i)
                break
        while self.entries and (len(self.entries) >= self.max_entries
                                or self.stats["bytes"] + size > self.max_bytes):
            old = self.entries.pop(0)
            self._free(old)
            self.stats["evicts"] += 1
        self.entries.append(entry)
        self.stats["bytes"] += size
        self.stats["saves"] += 1
        return entry

    def _free(self, entry: Dict[str, Any]) -> None:
        """Drop a snapshot's state (and its disk file, if any)."""
        self.stats["bytes"] -= int(entry.get("state", {}).get("bytes", 0)
                                   if isinstance(entry.get("state"), dict) else 0)
        if entry.get("disk_path"):
            try:
                os.remove(entry["disk_path"])
            except OSError:
                pass
        entry["state"] = None

    def clear(self) -> None:
        for e in self.entries:
            if e.get("disk_path"):
                try:
                    os.remove(e["disk_path"])
                except OSError:
                    pass
        self.entries.clear()
        self.stats["bytes"] = 0

    def info(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "storage": self.storage,
            "checkpoint_every": self.checkpoint_every,
            "entries": len(self.entries),
            "tokens": [len(e["tokens"]) for e in self.entries],
            "bytes_mb": round(self.stats["bytes"] / 1e6, 1),
            "hits": self.stats["hits"],
            "misses": self.stats["misses"],
            "saves": self.stats["saves"],
            "evicts": self.stats["evicts"],
            "reused_tokens": self.stats["reused_tokens"],
        }
