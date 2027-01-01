"""M18 MLA-graph numeric diff: dump last-token logits after prefill + decode.

python probe/m18_mla_diff.py --dump on.npy
python probe/m18_mla_diff.py --dump off.npy   (LLADA3_NO_MLA_GRAPH=1)
"""
import argparse
import os
import sys

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--plen", type=int, default=200)
    args = ap.parse_args()
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         resident_layers=True, packed_arena=True)
    base = [678, 7706, 300, 11406, 341, 264, 5248, 198, 323, 374]
    prompt = (base * (args.plen // 10 + 1))[:args.plen]
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([prompt], dtype=torch.long), cache)
    lg = rt.logits(h).float()[0, -1].cpu().numpy()
    nxt = int(lg.argmax())
    h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
    lg2 = rt.logits(h).float()[0, -1].cpu().numpy()
    out = {"prefill": lg, "step1": lg2, "cap": sorted({s["cap"] for s in rt._mla_g.values()}) if rt._mla_g else [0]}
    np.savez(args.dump, prefill=lg, step1=lg2)
    print("saved", args.dump, "prefill_argmax", int(lg.argmax()), "step1_argmax", int(lg2.argmax()),
          "caps", out["cap"])


if __name__ == "__main__":
    main()
