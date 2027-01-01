"""Extract the non-routed-expert tensors from the BF16 shards into one compact safetensors pack.

Why: the streaming runtime only ever reads (a) the W4 packed router experts in
``q4/`` and (b) the bf16 "non-expert" weights (attention, dense layers, shared
experts, router, embeddings, vision tower).  The 241 GB of bf16 router-expert
shards are never touched at inference time.  This tool repacks (b) into
``<dst>/model.safetensors`` + ``model.safetensors.index.json`` so the runtime
no longer depends on the large BF16 shards / USB disk.

Usage:
  python tools/extract_nonexpert.py \
      --src E:/LLaDA3-ROCm/weights/hf_bf16 \
      --dst C:/LLaDA3-ROCm/weights/nonexpert
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
    return hdr, 8 + n


def is_routed_expert(name: str) -> bool:
    return ".mlp.experts." in name and "shared_experts" not in name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"E:/LLaDA3-ROCm/weights/hf_bf16")
    ap.add_argument("--dst", default=r"C:/LLaDA3-ROCm/weights/nonexpert")
    ap.add_argument("--name", default="model.safetensors")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    shards = sorted(f for f in os.listdir(args.src) if f.endswith(".safetensors"))
    entries = []
    for s in shards:
        sp = os.path.join(args.src, s)
        hdr, data_start = read_header(sp)
        for k, v in hdr.items():
            if k == "__metadata__" or is_routed_expert(k):
                continue
            b, e = v["data_offsets"]
            entries.append((k, sp, data_start, b, e, v["dtype"], v["shape"]))
    entries.sort(key=lambda x: x[0])
    if not entries:
        raise SystemExit("no tensors found")

    off = 0
    hdr = {}
    for name, _sp, _ds, b, e, dt, shape in entries:
        nb = e - b
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    total = off
    hbytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hbytes += b" " * ((8 - len(hbytes) % 8) % 8)

    dst = os.path.join(args.dst, args.name)
    CH = 32 << 20
    t0 = time.time()
    written = 0
    next_mark = 1 << 30
    with open(dst, "wb") as out:
        out.write(struct.pack("<Q", len(hbytes)))
        out.write(hbytes)
        cur_shard = None
        fh = None
        try:
            for i, (name, sp, ds, b, e, dt, shape) in enumerate(entries):
                if sp != cur_shard:
                    if fh is not None:
                        fh.close()
                    fh = open(sp, "rb")
                    cur_shard = sp
                rem = e - b
                pos = ds + b
                while rem > 0:
                    try:
                        fh.seek(pos)
                        chunk = fh.read(min(CH, rem))
                        if not chunk:
                            raise IOError(f"short read {name} in {sp}")
                    except OSError as exc:  # flaky USB/exFAT: reopen and retry
                        print(f"[retry] {name}: {exc}", flush=True)
                        time.sleep(1.0)
                        fh.close()
                        fh = open(sp, "rb")
                        continue
                    out.write(chunk)
                    pos += len(chunk)
                    rem -= len(chunk)
                    written += len(chunk)
                if written >= next_mark:
                    el = time.time() - t0
                    print(f"  {written / 1e9:.2f}/{total / 1e9:.2f} GB  {written / 1e6 / max(el, 1e-3):.0f} MB/s", flush=True)
                    next_mark = (written // (1 << 30) + 1) << 30
        finally:
            if fh is not None:
                fh.close()

    idx = {
        "metadata": {"total_size": total, "source": "nonexpert-extract"},
        "weight_map": {n: args.name for n in hdr},
    }
    with open(os.path.join(args.dst, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump(idx, f)

    # verify round-trip
    with open(dst, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h2 = json.loads(f.read(n).decode("utf-8"))
    assert len(h2) == len(hdr), "tensor count mismatch"
    assert sum(v["data_offsets"][1] - v["data_offsets"][0] for v in h2.values()) == total
    assert os.path.getsize(dst) == 8 + len(hbytes) + total, "file size mismatch"

    cats = {"vision": 0, "shared": 0, "embed": 0, "layer": 0, "other": 0}
    for name, *_r, nb in [(x[0], x[4] - x[3]) for x in entries]:
        if "vision" in name or "visual" in name:
            cats["vision"] += nb
        elif "shared_experts" in name:
            cats["shared"] += nb
        elif "embed" in name or "lm_head" in name:
            cats["embed"] += nb
        elif "layers." in name:
            cats["layer"] += nb
        else:
            cats["other"] += nb
    print(f"OK tensors={len(entries)} total={total / 1e9:.3f} GB file={os.path.getsize(dst) / 1e9:.3f} GB "
          f"in {time.time() - t0:.1f}s -> {dst}")
    print("  " + "  ".join(f"{k}={v / 1e9:.2f}GB" for k, v in cats.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
