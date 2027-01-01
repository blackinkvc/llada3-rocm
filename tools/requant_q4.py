"""M19: re-quantize the routed experts from the BF16 shards into the asymmetric
W4 g32 format ("w4g32_asym", per-group 4-bit zero point + LS-refined scale).

Usage:
  python tools/requant_q4.py --out C:/LLaDA3-ROCm/q4_asym --layers 2-41 \
      --shard-dir E:/LLaDA3-ROCm/weights/hf_bf16
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm import quant as Q  # noqa: E402
from llada3_rocm.weights import ShardedWeights  # noqa: E402


def _layers(spec: str):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=r"C:/LLaDA3-ROCm/weights/meta")
    ap.add_argument("--shard-dir", default=r"E:/LLaDA3-ROCm/weights/hf_bf16")
    ap.add_argument("--out", default=r"C:/LLaDA3-ROCm/q4_asym")
    ap.add_argument("--layers", default="2-41")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fmt", default="w4g32_asym")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    sw = ShardedWeights(args.meta, shard_dir=args.shard_dir)
    layout = Q.make_layout(fmt=args.fmt)
    layers = _layers(args.layers)
    print(f"[requant] fmt={args.fmt} expert_bytes={layout['expert_bytes']} "
          f"layers={layers[0]}..{layers[-1]} ({len(layers)}) out={args.out}", flush=True)
    assert torch.cuda.is_available(), "CUDA/ROCm device required"
    t0 = time.time()
    Q.quantize_model(sw, layers, args.out, layout, device=args.device,
                     log=lambda *a, **k: print(*a, **k, flush=True), force=args.force)
    print(f"[requant] done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
