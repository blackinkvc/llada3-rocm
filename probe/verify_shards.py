"""Verify that every safetensors shard of LLaDA3.0-Air-Preview is complete.

Checks, per shard (reads only the JSON header + file size, no tensor data):
  * the file exists;
  * it contains exactly the keys mapped to it by ``model.safetensors.index.json``
    (no missing / unexpected tensors);
  * the data section covers every tensor end-offset and the file length equals
    ``data_start + max(end)`` (a truncated download would be short).

Exit code 0 only if all 24 shards pass.

Usage:
    python probe/verify_shards.py [--shard-dir DIR] [--meta-dir DIR]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from llada3_rocm.weights import SafetensorsFile  # noqa: E402

DEFAULT_META_DIR = r"E:/LLaDA3-ROCm/weights/meta"
DEFAULT_SHARD_DIR = r"E:/LLaDA3-ROCm/weights/hf_bf16"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", default=DEFAULT_META_DIR)
    ap.add_argument("--shard-dir", default=DEFAULT_SHARD_DIR)
    args = ap.parse_args()

    with open(os.path.join(args.meta_dir, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        idx = json.load(f)
    weight_map = idx["weight_map"]
    by_shard = {}
    for key, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(key)

    print(f"index: {len(weight_map)} tensors in {len(by_shard)} shards", flush=True)
    ok = True
    for shard in sorted(by_shard):
        path = os.path.join(args.shard_dir, shard)
        need = set(by_shard[shard])
        if not os.path.exists(path):
            print(f"  {shard}: MISSING", flush=True)
            ok = False
            continue
        try:
            sf = SafetensorsFile(path)
        except Exception as ex:  # noqa: BLE001 - corrupt/truncated header
            print(f"  {shard}: BAD HEADER ({type(ex).__name__}: {ex})", flush=True)
            ok = False
            continue
        have = set(sf.tensors)
        missing = need - have
        extra = have - need
        data_end = max((i.end for i in sf.tensors.values()), default=0)
        size = os.path.getsize(path)
        want = sf.data_start + data_end
        size_ok = size == want
        shard_ok = not missing and not extra and size_ok
        flag = "ok" if shard_ok else "FAIL"
        print(f"  {shard}: tensors={len(have)} missing={len(missing)} extra={len(extra)} "
              f"size={size} want={want} {flag}", flush=True)
        if missing:
            print("      missing sample:", sorted(missing)[:5], flush=True)
        if extra:
            print("      extra sample:", sorted(extra)[:5], flush=True)
        if not shard_ok:
            ok = False
        sf.close()

    print("ALL SHARDS OK" if ok else "SHARDS INCOMPLETE/INVALID", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
