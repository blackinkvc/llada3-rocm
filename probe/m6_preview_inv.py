"""Check preview invariants: last-position preview == causal forward on same input (no cap)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402
from llada3_rocm import selfspec as ss  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
SHARD = r"E:/LLaDA3-ROCm/weights/hf_bf16"
PROMPT = [678, 7706, 300, 11406, 341, 13, 198, 32]
MASK = 156894


@torch.inference_mode()
def main():
    rt = StreamingLLaDA3(shard_dir=SHARD, layer_limit=6, q4_dir=Q4,
                          per_layer_cache=32, expert_cache=64,
                          resident_layers=True, packed_arena=True)
    c = TrackedCache()
    rt.forward_step(torch.tensor([PROMPT[:-1]]), c)
    pending = PROMPT[-1]
    for cap in (None, 16):
        for W in (2, 4, 16):
            ph = ss.preview_forward(rt, c, pending, width=W, cap=cap)
            lg_p = rt.logits(ph).float()[0]
            inp = [pending] + [MASK] * (W - 1)
            vh, _ = ss.verify_forward(rt, c, torch.tensor([inp]), width=W)
            lg_v = rt.logits(vh).float()[0]
            last = W - 1
            dl = float((lg_p[last] - lg_v[last]).abs().max())
            # also compare pos1 (only meaningful when W==2: all future mask is just self)
            d1 = float((lg_p[1] - lg_v[1]).abs().max())
            p1top5 = lg_p[last].topk(5)
            print(f"cap={cap} W={W:2d}: last-pos maxdiff={dl:.4f} pos1 maxdiff={d1:.4f} "
                  f"prev_last_top1={int(lg_p[last].argmax())} causal_last_top1={int(lg_v[last].argmax())} "
                  f"last_top1_p={float(p1top5.values[0]):.2f} p2={float(p1top5.values[1]):.2f}",
                  flush=True)


if __name__ == "__main__":
    main()
