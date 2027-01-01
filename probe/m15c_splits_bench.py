"""M15c probe: benchmark _dec_splits (pinned read parallelism) on real decode.

Prefills + warms once, snapshots the cache, then replays the same greedy
24-token continuation for each splits value (arena reset between runs so the
expert-miss sequence is identical) and reports ms/token + miss stats.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402
from llada3_rocm.prefix_cache import snapshot_cache, restore_cache  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
PROMPT = [678, 7706, 300, 11406, 341]


@torch.inference_mode()
def main():
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         resident_layers=True, packed_arena=True)
    rt.prebuild_expert_graphs(sync=True)
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([PROMPT]), cache)
    nxt = int(torch.argmax(rt.logits(h).float()[0, -1]))
    for _ in range(10):
        h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
        nxt = int(torch.argmax(rt.logits(h).float()[0, -1]))
    snap = snapshot_cache(cache)
    start_tok = nxt
    steps = 24
    arena = rt.arena
    for splits in (2, 4, 6, 8):
        rt._dec_splits = splits
        for l in arena.moe_layers:
            arena.drop_layer(l)
        c = restore_cache(snap)
        tok = start_tok
        times = []
        m0 = rt.stats.expert_misses
        for _ in range(steps):
            t0 = time.perf_counter()
            h, c = rt.forward_step(torch.tensor([[tok]]), c)
            lg = rt.logits(h).float()[0, -1]
            tok = int(torch.argmax(lg))
            times.append((time.perf_counter() - t0) * 1e3)
        misses = rt.stats.expert_misses - m0
        ts = sorted(times)
        avg = sum(times) / len(times)
        print(f"splits={splits}: avg={avg:.1f}ms ({1000/avg:.2f} tok/s) "
              f"median={ts[len(ts)//2]:.1f} min={ts[0]:.1f} max={ts[-1]:.1f} "
              f"misses={misses}", flush=True)


if __name__ == "__main__":
    main()
