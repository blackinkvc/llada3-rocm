"""Stage-2 profile: where does a packed-arena decode step go (GPU busy vs idle)?

Warms up the arena with N decode steps, times K plain steps, then runs a
2-step torch.profiler capture and reports:
  * wall time per step, sum of CUDA kernel durations per step (busy) and the
    implied idle/gap time (host dispatch, per-layer topk sync, Python);
  * top CUDA kernels and top CPU ops by self time.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import (  # noqa: E402
    DEFAULT_META_DIR,
    StreamingLLaDA3,
    TrackedCache,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--warm", type=int, default=16)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--arena", default="packed")
    ap.add_argument("--q4", default=r"C:/LLaDA3-ROCm/q4")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    ids = tok.encode("The capital of France is").ids
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=args.q4, per_layer_cache=args.per_layer,
                         expert_cache=args.per_layer * 40, resident_layers=True,
                         release_after_layer=False,
                         packed_arena=(args.arena == "packed"))
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
    nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
    torch.cuda.synchronize()

    def step(tok_id):
        hh, cc = rt.forward_step(torch.tensor([[tok_id]], dtype=torch.long), cache)
        return cc, int(torch.argmax(rt.logits(hh)[0, -1].float()))

    for _ in range(args.warm):
        hh, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        nxt = int(torch.argmax(rt.logits(hh)[0, -1].float()))
    torch.cuda.synchronize()

    ts = []
    for _ in range(args.steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        hh, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        nxt = int(torch.argmax(rt.logits(hh)[0, -1].float()))
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    print(f"[wall] avg {sum(ts)/len(ts):.1f} ms  min {min(ts):.1f}  max {max(ts):.1f}  "
          f"({1000/(sum(ts)/len(ts)):.2f} tok/s)  hit {rt.stats.expert_hits} miss {rt.stats.expert_misses}", flush=True)

    from torch.profiler import ProfilerActivity, profile
    for _ in range(2):
        hh, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        nxt = int(torch.argmax(rt.logits(hh)[0, -1].float()))
    torch.cuda.synchronize()
    ns = 2
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(ns):
            hh, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
            nxt = int(torch.argmax(rt.logits(hh)[0, -1].float()))
        torch.cuda.synchronize()
    ks = prof.key_averages()
    busy = 0.0
    for k in ks:
        busy += k.self_device_time_total
    print(f"[gpu] kernels per step  busy {busy/ns/1000:.1f} ms/step  (device self time sum)", flush=True)
    print(ks.table(sort_by="self_device_time_total", row_limit=22), flush=True)
    print(ks.table(sort_by="self_cpu_time_total", row_limit=18), flush=True)
    # kernel launch counts per step by category
    cats = {}
    for k in ks:
        n = k.count / ns
        cats[k.key] = n
    top = sorted(cats.items(), key=lambda kv: -kv[1])[:18]
    print("[launch counts/step]", flush=True)
    for name, n in top:
        print(f"  {n:7.1f}  {name[:90]}", flush=True)


if __name__ == "__main__":
    main()
