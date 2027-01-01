"""M15b probe: per-phase host timing inside the overlapping decode MoE path."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
PROMPT = [678, 7706, 300, 11406, 341]


def main():
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         resident_layers=True, packed_arena=True)
    rt.prebuild_expert_graphs(sync=True)
    cache = TrackedCache()
    with torch.inference_mode():
        h, cache = rt.forward_step(torch.tensor([PROMPT]), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        for _ in range(10):
            h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
            nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        # instrument
        log = []
        stats = {}

        def wrap(name):
            orig = getattr(rt, name)

            def fn(*a, **kw):
                t0 = time.perf_counter()
                out = orig(*a, **kw)
                dt = (time.perf_counter() - t0) * 1e3
                log.append((name, dt))
                s = stats.setdefault(name, [0, 0.0])
                s[0] += 1
                s[1] += dt
                return out
            setattr(rt, name, fn)
            return orig

        for nm in ("_decode_submit_misses", "_run_expert_graph_sub",
                   "_decode_load_misses_packed", "_run_expert_graph"):
            wrap(nm)
        h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        print("phase host ms per call (one decode step):")
        for k, (n, t) in stats.items():
            print(f"  {k:28s} n={n:3d} total={t:7.2f} avg={t/max(1,n):6.3f}")
        print("first 40 events:", [(k.replace('_decode_', '').replace('_run_expert_graph', 'EXPG'), round(d, 3))
                                   for k, d in log[:40]])
        # aggregate expert work: sum of sub replays per layer vs loads
        print("n_log", len(log))


if __name__ == "__main__":
    main()
