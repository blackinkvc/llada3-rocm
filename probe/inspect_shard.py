#!/usr/bin/env python
"""M2: inspect a downloaded LLaDA3.0-Air-Preview shard (header only; no tensor data read).

Usage:
    python probe/inspect_shard.py --shard E:/LLaDA3-ROCm/weights/hf_bf16/model-00001-of-00024.safetensors
    python probe/inspect_shard.py --shard ... --dump-prefix model.layers.0.   # print key/shape/bytes table
"""
import argparse
import collections
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from llada3_rocm.weights import SafetensorsFile  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--dump-prefix", default=None)
    args = ap.parse_args()
    sf = SafetensorsFile(args.shard)
    T = sf.tensors
    print(f"shard: {os.path.basename(args.shard)} size={os.path.getsize(args.shard)/2**30:.2f}GiB tensors={len(T)}")
    dtypes = collections.Counter(v.dtype for v in T.values())
    print("dtypes:", dict(dtypes))

    cats = collections.Counter()
    cat_bytes = collections.Counter()
    layers = collections.defaultdict(set)
    for k, v in T.items():
        m = re.match(r"model\.layers\.(\d+)\.(.*)", k)
        if m:
            layers[int(m.group(1))].add(k)
            rest = m.group(2)
            if rest.startswith("mlp.experts."):
                cat = "layer.mlp.experts"
            elif rest.startswith("mlp.shared_experts"):
                cat = "layer.mlp.shared_expert"
            elif rest.startswith("mlp."):
                cat = "layer.mlp.other"
            elif rest.startswith("attention."):
                cat = "layer.attention"
            else:
                cat = "layer.other"
        else:
            cat = ".".join(k.split(".")[:2]) if k.count(".") >= 1 else k
        cats[cat] += 1
        cat_bytes[cat] += v.nbytes
    print("\ncategory summary:")
    for c, n in cats.most_common():
        print(f"  {c:34s} {n:6d} tensors  {cat_bytes[c]/2**30:7.2f} GiB")

    print("\nlayers in shard:")
    for L in sorted(layers):
        ks = layers[L]
        attn = sorted(k.split("attention.", 1)[1] for k in ks if ".attention." in k)
        n_exp = len(set(k.split("mlp.experts.", 1)[1].split(".")[0] for k in ks if "mlp.experts." in k))
        moe = "moe" if n_exp else "dense"
        if any(x in attn for x in ("kv_a_proj_with_mqa.weight", "kv_b_proj.weight", "kv_a_layernorm.weight")):
            kind = "MLA"
        elif any(("A_log" in x or "conv1d" in x or "dt_bias" in x) for x in attn):
            kind = "KDA"
        else:
            kind = "?"
        print(f"  layer {L:2d}: {moe:5s} {kind:3s} experts={n_exp:3d} attn_keys={len(attn)} total={len(ks)}")
        if args.dump_prefix:
            pass

    big = sorted(T.values(), key=lambda v: -v.nbytes)[:8]
    print("\nlargest tensors:")
    for v in big:
        print(f"  {v.name}  {v.dtype} {v.shape}  {v.nbytes/1e6:.1f} MB")

    if args.dump_prefix:
        print(f"\nkeys with prefix {args.dump_prefix!r}:")
        for k in sorted(T):
            if k.startswith(args.dump_prefix):
                v = T[k]
                print(f"  {k}  {v.dtype} {v.shape}  {v.nbytes/1e6:.2f} MB  off={v.begin}")
    sf.close()


if __name__ == "__main__":
    main()
