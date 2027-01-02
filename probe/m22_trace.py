"""M22.2: record the routing trace (per-layer topk_idx) of the fixed-token stream.

Outputs (npz):
  prefill: int16 [40, 504, 8]   topk_idx during the 504-token prompt prefill
  decode:  int16 [T, 40, 8]     topk_idx of each forced decode step
  base_misses: per-step miss count of the current runtime LRU policy (sanity check)

Usage:
  python probe/m22_trace.py --out C:/LLaDA3-ROCm/logs/_m22_trace.npz
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=r"C:/LLaDA3-ROCm/logs/_m19_ref_ids.json")
    ap.add_argument("--prompt-file", default=r"C:/LLaDA3-ROCm/prompt512.txt")
    ap.add_argument("--q4", default=Q4)
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--out", default=r"C:/LLaDA3-ROCm/logs/_m22_trace.npz")
    args = ap.parse_args()

    ref = json.load(open(args.ids))["gen_ids"]
    with open(args.prompt_file, "r", encoding="utf-8") as f:
        pids = [int(x) for x in f.read().split()]

    rt = StreamingLLaDA3(layer_limit=42, q4_dir=args.q4, per_layer_cache=args.per_layer,
                         expert_cache=args.per_layer * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    moe_layers = [i for i, l in enumerate(rt.layers) if hasattr(l.mlp, "gate")]
    L = len(moe_layers)
    K = int(rt.config.num_experts_per_tok)
    P = len(pids)
    T = len(ref) - 1
    pre = np.zeros((L, P, K), dtype=np.int16)
    dec = np.zeros((T, L, K), dtype=np.int16)
    state = {"phase": "prefill"}

    for pos, li in enumerate(moe_layers):
        def hook(mod, inp, out, pos=pos):
            idx = out[1][1]  # topk_idx [bsz, seq, k]
            arr = idx.detach().to(torch.int16).cpu().numpy()
            if state["phase"] == "prefill":
                pre[pos, : arr.shape[1]] = arr[0]
            else:
                dec[state["step"], pos] = arr[0, 0]
        rt.layers[li].mlp.register_forward_hook(hook)

    cache = TrackedCache()
    state["phase"] = "prefill"
    t0 = time.time()
    h, cache = rt.forward_step(torch.tensor([pids], dtype=torch.long), cache)
    _ = rt.logits(h)[0, -1].float()
    torch.cuda.synchronize()
    print(f"prefill {time.time()-t0:.2f}s", flush=True)
    if hasattr(rt, "prebuild_expert_graphs"):
        rt.prebuild_expert_graphs()
    torch.cuda.synchronize()

    base_misses = []
    state["phase"] = "decode"
    s = rt.stats
    for j in range(T):
        state["step"] = j
        m0 = s.expert_misses
        h, cache = rt.forward_step(torch.tensor([[int(ref[j])]], dtype=torch.long), cache)
        _ = torch.argmax(rt.logits(h)[0, -1].float())
        torch.cuda.synchronize()
        base_misses.append(s.expert_misses - m0)

    np.savez_compressed(args.out, prefill=pre, decode=dec, base_misses=np.array(base_misses),
                        moe_layers=np.array(moe_layers))
    print(f"steps={T} lookups={T*L*K} base_misses={sum(base_misses)} "
          f"hit={1-sum(base_misses)/(T*L*K):.4f} "
          f"steps_with_miss={sum(1 for x in base_misses if x>0)}/{T}")
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
