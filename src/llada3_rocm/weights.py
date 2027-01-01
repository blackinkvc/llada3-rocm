"""Safetensors readers for LLaDA3.0-Air-Preview shards.

Goals (M2):
- Read a single tensor out of a 10.7GB shard **without** loading the shard:
  parse the safetensors header (8-byte LE header length + JSON), then `seek` to
  the tensor's byte range and read exactly those bytes.
- Resolve tensor names through `model.safetensors.index.json` (62,683 tensors
  across 24 shards).
- Provide convenient views: per-layer keys, per-expert keys
  (`model.layers.N.mlp.experts.{0..511}.{gate,up,down}_proj.weight`), and a
  buffered reader that can later be back-ended by quantized shards.

Only depends on torch + the standard library. No mmap of the whole shard is
performed, so it also works on exFAT / USB drives where mmap is slow.
"""
from __future__ import annotations

import json
import os
import struct
import time
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional

import torch

# safetensors dtype -> (torch dtype used for the view, storage dtype of same width)
_DTYPES = {
    "BF16": (torch.bfloat16, torch.uint16),
    "F16": (torch.float16, torch.uint16),
    "F32": (torch.float32, torch.int32),
    "F64": (torch.float64, torch.int64),
    "I64": (torch.int64, torch.int64),
    "I32": (torch.int32, torch.int32),
    "I16": (torch.int16, torch.int16),
    "I8": (torch.int8, torch.int8),
    "U8": (torch.uint8, torch.uint8),
    "BOOL": (torch.bool, torch.uint8),
    "F8_E4M3": (torch.float8_e4m3fn, torch.uint8),
    "F8_E5M2": (torch.float8_e5m2, torch.uint8),
}


def dtype_itemsize(dtype: str) -> int:
    return {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4,
            "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}[dtype]


@dataclass
class TensorInfo:
    name: str
    dtype: str
    shape: List[int]
    begin: int  # relative to data_start (== data_offsets[0])
    end: int    # relative to data_start (== data_offsets[1])

    @property
    def nbytes(self) -> int:
        return self.end - self.begin

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n


class SafetensorsFile:
    """Lazy reader for one `.safetensors` shard (reads only requested byte ranges)."""

    def __init__(self, path: str):
        self.path = path
        self._fh = open(path, "rb")
        try:
            n = struct.unpack("<Q", self._fh.read(8))[0]
            header = json.loads(self._fh.read(n).decode("utf-8"))
            self.metadata = header.pop("__metadata__", None)
        except Exception:
            self._fh.close()
            raise
        self.data_start = 8 + n
        self.tensors: Dict[str, TensorInfo] = {
            k: TensorInfo(k, v["dtype"], v["shape"], v["data_offsets"][0], v["data_offsets"][1])
            for k, v in header.items()
        }

    def __contains__(self, key: str) -> bool:
        return key in self.tensors

    def keys(self) -> Iterator[str]:
        return iter(self.tensors)

    def info(self, key: str) -> TensorInfo:
        return self.tensors[key]

    def read_bytes(self, key: str) -> bytes:
        info = self.tensors[key]
        last = None
        for attempt in range(8):
            try:
                if self._fh is None or self._fh.closed:
                    self._fh = open(self.path, "rb")
                self._fh.seek(self.data_start + info.begin)
                data = self._fh.read(info.nbytes)
                if len(data) != info.nbytes:
                    raise IOError(f"short read for {key} in {self.path}")
                return data
            except OSError as e:  # transient USB / exFAT glitch (Errno 22, 1117, or FileNotFound when the disk drops)
                last = e
                time.sleep(0.5 + 0.75 * attempt)
                try:
                    if self._fh is not None:
                        self._fh.close()
                except Exception:  # noqa: BLE001
                    pass
                self._fh = None  # reopen on next attempt
        raise last

    def tensor(self, key: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        info = self.tensors[key]
        data = self.read_bytes(key)
        if info.dtype == "BOOL":
            t = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(torch.bool)
        else:
            tgt, storage = _DTYPES[info.dtype]
            t = torch.frombuffer(bytearray(data), dtype=storage).view(tgt)
        t = t.reshape(info.shape)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t

    def close(self) -> None:
        self._fh.close()

    def __del__(self):  # best-effort
        try:
            self._fh.close()
        except Exception:
            pass


class ShardedWeights:
    """Tensor-name -> shard reader for a model directory with an index.json."""

    def __init__(self, model_dir: str, index_name: str = "model.safetensors.index.json",
                 shard_dir: Optional[str] = None):
        self.model_dir = model_dir
        self.shard_dir = shard_dir or model_dir
        index_path = os.path.join(model_dir, index_name)
        with open(index_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        self.metadata = idx.get("metadata", {})
        self.total_size: int = self.metadata.get("total_size", 0)
        self.weight_map: Dict[str, str] = idx["weight_map"]
        self._readers: Dict[str, SafetensorsFile] = {}
        self.read_calls = 0
        self.bytes_read = 0

    # -- layout -----------------------------------------------------------
    def shard_of(self, key: str) -> str:
        return self.weight_map[key]

    def shards(self) -> List[str]:
        return sorted(set(self.weight_map.values()))

    def keys(self, prefix: str = "") -> List[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]

    def layer_keys(self, layer: int) -> List[str]:
        p = f"model.layers.{layer}."
        return [k for k in self.weight_map if k.startswith(p)]

    def expert_keys(self, layer: int, expert: int) -> List[str]:
        p = f"model.layers.{layer}.mlp.experts.{expert}."
        return [k for k in self.weight_map if k.startswith(p)]

    def experts_of_layer(self, layer: int) -> List[int]:
        p = f"model.layers.{layer}.mlp.experts."
        nums = set()
        for k in self.weight_map:
            if k.startswith(p):
                nums.add(int(k[len(p):].split(".", 1)[0]))
        return sorted(nums)

    # -- io ---------------------------------------------------------------
    def _reader(self, shard: str) -> SafetensorsFile:
        r = self._readers.get(shard)
        if r is None:
            r = SafetensorsFile(os.path.join(self.shard_dir, shard))
            self._readers[shard] = r
        return r

    def info(self, key: str) -> TensorInfo:
        return self._reader(self.shard_of(key)).info(key)

    def read_bytes(self, key: str) -> bytes:
        data = self._reader(self.shard_of(key)).read_bytes(key)
        self.read_calls += 1
        self.bytes_read += len(data)
        return data

    def tensor(self, key: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        t = self._reader(self.shard_of(key)).tensor(key, dtype=dtype)
        self.read_calls += 1
        self.bytes_read += t.numel() * t.element_size()
        return t

    def close(self) -> None:
        for r in self._readers.values():
            r.close()
        self._readers.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _cli():
    import argparse

    ap = argparse.ArgumentParser(description="Inspect / read tensors from a sharded safetensors model dir")
    ap.add_argument("--model-dir", default=r"E:/LLaDA3-ROCm/weights/hf_bf16")
    ap.add_argument("--list", default=None, metavar="PREFIX", help="list keys with this prefix")
    ap.add_argument("--info", default=None, metavar="KEY", help="show dtype/shape/shard/bytes of one tensor")
    ap.add_argument("--get", default=None, metavar="KEY", help="read one tensor, print stats")
    ap.add_argument("--layer", type=int, default=None, help="list keys of a layer")
    ap.add_argument("--experts", type=int, default=None, metavar="LAYER", help="list expert ids of a MoE layer")
    args = ap.parse_args()
    sw = ShardedWeights(args.model_dir)
    if args.list is not None:
        ks = sw.keys(args.list)
        for k in ks[:50]:
            print(k)
        print(f"... {len(ks)} keys with prefix {args.list!r}")
    if args.info:
        i = sw.info(args.info)
        print(i, "shard:", sw.shard_of(args.info))
    if args.get:
        t0 = time.time()
        t = sw.tensor(args.get)
        print(f"{args.get}: {tuple(t.shape)} {t.dtype} in {time.time()-t0:.3f}s "
              f"min={t.float().min():.4g} max={t.float().max():.4g} absmean={t.float().abs().mean():.4g}")
    if args.layer is not None:
        ks = sw.layer_keys(args.layer)
        print(f"layer {args.layer}: {len(ks)} keys")
        for k in ks[:40]:
            i = sw.info(k)
            print(f"  {k}  {i.dtype} {i.shape} {i.nbytes/1e6:.2f}MB  [{sw.shard_of(k)}]")
    if args.experts is not None:
        e = sw.experts_of_layer(args.experts)
        print(f"layer {args.experts}: {len(e)} experts ({e[:3]}..{e[-3:] if e else []})")


if __name__ == "__main__":
    _cli()
