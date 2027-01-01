"""M18 probe: host cost of one graph replay with an IDLE queue (sync before each).

Separates intrinsic hipGraphLaunch host cost from queue back-pressure.
"""
import os
import sys
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
PROMPT = [678, 7706, 300, 11406, 341]


def idle_host_cost(fn, n=30):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1000)
    torch.cuda.synchronize()
    ts.sort()
    return ts[len(ts) // 2], sum(ts) / len(ts)


@torch.inference_mode()
def main():
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         resident_layers=True, packed_arena=True)
    rt.prebuild_expert_graphs(sync=True)
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([PROMPT]), cache)
    nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
    for _ in range(4):
        h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
        nxt = int(torch.argmax(rt.logits(h).float()[0, -1]))

    li = next(i for i, l in enumerate(rt.layers) if hasattr(l.mlp, "gate"))
    gate = rt.layers[li].mlp.gate
    shared = rt.layers[li].mlp.shared_experts
    x = torch.randn((1, 1, 2560), dtype=torch.bfloat16, device="cuda")

    arena = rt.arena
    loaded = list(arena.by_layer[li].keys())[:8]
    rows = [arena.lookup(li, e) for e in loaded]
    flat = torch.randn((1, 2560), dtype=torch.bfloat16, device="cuda")
    wt = torch.full((1, 8), 0.125, dtype=torch.float32, device="cuda")

    # eager reference: same gate math without graph
    orig_gate_forward = rt._gate_g[li]["orig"]
    orig_shared = rt._se_g[li]["orig"]

    tests = [
        ("gate_graph", lambda: gate(x)),
        ("gate_eager", lambda: orig_gate_forward(x)),
        ("shared_graph", lambda: shared(x)),
        ("shared_eager", lambda: orig_shared(x)),
        ("expert_run", lambda: rt._run_expert_graph(li, rows, flat, None, wt)),
    ]
    for name, fn in tests:
        med, avg = idle_host_cost(fn)
        print(f"{name:14s} idle-queue host: median {med:6.3f} ms  mean {avg:6.3f} ms")

    # small reference: one tiny elementwise kernel and a trivial 1-node graph
    a = torch.zeros(1024, device="cuda")

    def tiny():
        a.add_(1.0)
    med, avg = idle_host_cost(tiny)
    print(f"{'tiny_eager':14s} idle-queue host: median {med:6.3f} ms  mean {avg:6.3f} ms")

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        a.add_(1.0)
    med, avg = idle_host_cost(lambda: g.replay())
    print(f"{'tiny_graph':14s} idle-queue host: median {med:6.3f} ms  mean {avg:6.3f} ms")


if __name__ == "__main__":
    main()
