"""M19 fixed-token A/B: same prompt + same forced token stream, ON vs OFF.

The greedy stream drifts between runtime variants (small logit differences flip
a later token), which changes router hits/misses and masks the speed effect.
This probe replays a recorded token list so both variants see the same access
pattern; run once per env (LLADA3_NO_KDA_W8=1 vs default) and compare.

Usage:
  python probe/m19_fixed_ab.py --ids C:/LLaDA3-ROCm/logs/_m19_ref_ids.json --out ...off.json
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--prompt-file", default=r"C:/LLaDA3-ROCm/prompt512.txt")
    ap.add_argument("--q4", default=r"C:/LLaDA3-ROCm/q4")
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ref = json.load(open(args.ids))["gen_ids"]
    with open(args.prompt_file, "r", encoding="utf-8") as f:
        pids = [int(x) for x in f.read().split()]
    print(f"prompt {len(pids)} tok, forced stream {len(ref)} tok", flush=True)

    t0 = time.time()
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=args.q4,
                         per_layer_cache=args.per_layer,
                         expert_cache=args.per_layer * 40,
                         resident_layers=True, release_after_layer=False,
                         packed_arena=True)
    init_s = time.time() - t0
    alloc = round(torch.cuda.memory_allocated() / 1e9, 2)
    print(f"[init] {init_s:.1f}s alloc={alloc}GB kda_w8={rt.kda_w8_modules}", flush=True)

    s = rt.stats
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([pids], dtype=torch.long), cache)
    _ = rt.logits(h)[0, -1].float()
    torch.cuda.synchronize()
    if hasattr(rt, "prebuild_expert_graphs"):
        rt.prebuild_expert_graphs()
    torch.cuda.synchronize()

    steps = []
    for j in range(len(ref) - 1):
        cur = int(ref[j])
        h0, m0, b0 = s.expert_hits, s.expert_misses, s.expert_bytes
        t0 = time.time()
        h, cache = rt.forward_step(torch.tensor([[cur]], dtype=torch.long), cache)
        lg = rt.logits(h)[0, -1].float()
        _ = torch.argmax(lg)
        torch.cuda.synchronize()
        dt = (time.time() - t0) * 1000
        steps.append(dict(ms=round(dt, 1), hits=s.expert_hits - h0,
                          misses=s.expert_misses - m0,
                          mb=round((s.expert_bytes - b0) / 1e6, 1),
                          argmax=int(torch.argmax(lg))))
    ms = [x["ms"] for x in steps]
    n = len(ms)
    tail = ms[-50:]
    res = dict(init_s=round(init_s, 1), alloc_gb=alloc, kda_w8=rt.kda_w8_modules,
               steps=n, avg_ms=round(sum(ms) / n, 2),
               tok_s=round(1000.0 / (sum(ms) / n), 2),
               tail50_ms=round(sum(tail) / len(tail), 2),
               tail50_tok_s=round(1000.0 / (sum(tail) / len(tail)), 2),
               misses=sum(x["misses"] for x in steps),
               gb=round(sum(x["mb"] for x in steps) / 1000.0, 2), detail=steps)
    json.dump(res, open(args.out, "w"))
    print(f"[fixed] avg {res['avg_ms']} ms ({res['tok_s']} tok/s) tail50 {res['tail50_ms']} ms "
          f"({res['tail50_tok_s']} tok/s) misses={res['misses']} gb={res['gb']} alloc={alloc}GB", flush=True)


if __name__ == "__main__":
    main()
