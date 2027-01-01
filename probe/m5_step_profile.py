"""Steady-state decode breakdown (M5c step 2): where does a decode step go?

Warms up N decode steps (to fill the per-layer LRU), then times the next
steps split into: expert miss loads (instrumented ``_load_expert_q4``),
attention/other (rest = total - loads), and a CUDA-activity profile.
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

DEFAULT_Q4 = r"C:/LLaDA3-ROCm/q4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-layer", type=int, default=64)
    ap.add_argument("--warm", type=int, default=24)
    ap.add_argument("--prof", type=int, default=3)
    ap.add_argument("--q4", default=DEFAULT_Q4)
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    ids = tok.encode("The capital of France is").ids
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=args.q4, per_layer_cache=args.per_layer,
                         expert_cache=args.per_layer * 40, resident_layers=True,
                         release_after_layer=False)
    s = rt.stats
    cache = TrackedCache()
    hidden, cache = rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
    last = rt.logits(hidden)[0, -1].float()
    nxt = int(torch.argmax(last))

    # instrument _load_expert_q4
    acc = {"t": 0.0, "n": 0, "read": 0.0, "h2d": 0.0}
    orig = rt._load_expert_q4

    def timed(layer_idx, e):
        t0 = time.perf_counter()
        orig(layer_idx, e)
        torch.cuda.synchronize()
        acc["t"] += time.perf_counter() - t0
        acc["n"] += 1

    def plain_step(tok_id, cache):
        return rt.forward_step(torch.tensor([[tok_id]], dtype=torch.long), cache)

    torch.cuda.synchronize()
    for i in range(args.warm):
        h, cache = plain_step(nxt, cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))

    # instrumented steps
    rt._load_expert_q4 = timed
    rows = []
    for i in range(args.prof):
        h0 = s.expert_hits
        m0 = s.expert_misses
        acc["t"] = 0.0
        acc["n"] = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        h, cache = plain_step(nxt, cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        torch.cuda.synchronize()
        tot = time.perf_counter() - t0
        rows.append((tot, acc["t"], acc["n"], s.expert_hits - h0, s.expert_misses - m0))
        print(f"step {i}: total {tot*1000:6.1f} ms  load {acc['t']*1000:6.1f} ms "
              f"({acc['n']} x {acc['t']/max(1,acc['n'])*1000:.2f} ms)  "
              f"hits {s.expert_hits-h0} miss {s.expert_misses-m0}  "
              f"rest {(tot-acc['t'])*1000:6.1f} ms", flush=True)
    rt._load_expert_q4 = orig

    avg_tot = sum(r[0] for r in rows) / len(rows)
    avg_load = sum(r[1] for r in rows) / len(rows)
    print(f"[avg] total {avg_tot*1000:.1f} ms  load {avg_load*1000:.1f} ms  "
          f"rest {(avg_tot-avg_load)*1000:.1f} ms  -> {1/avg_tot:.2f} tok/s", flush=True)

    # CUDA-activity profile on 2 more plain steps
    from torch.profiler import ProfilerActivity, profile
    for i in range(2):
        h, cache = plain_step(nxt, cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(2):
            h, cache = plain_step(nxt, cache)
            nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25), flush=True)
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20), flush=True)


if __name__ == "__main__":
    main()
