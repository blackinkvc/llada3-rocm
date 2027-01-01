"""M18 probe: host cost of a single graph replay (gate / shared / expert / KDA).

Times N back-to-back replays of one captured graph with an idle queue, then
N replays of all four interleaved (the decode pattern), to separate intrinsic
launch cost from in-stream blocking.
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


def replay_cost(graph, n=50):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        graph.replay()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    return (t1 - t0) / n * 1000, (t2 - t0) / n * 1000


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
    print("captured: gate", len(rt._gate_g), "shared", len(rt._se_g),
          "expert", len(rt._expert_graphs), "kda", len(rt._kda_g))
    # graphs are not stored in the state dicts; time via the installed forward
    # wrappers instead (includes the input copy + replay).
    gate = rt.layers[li].mlp.gate
    shared = rt.layers[li].mlp.shared_experts
    x = torch.randn((1, 1, 2560), dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize()

    for name, fn in (("gate_fwd", lambda: gate(x)), ("shared_fwd", lambda: shared(x))):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            fn()
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        print(f"{name:12s} host {(t1-t0)/50*1000:6.3f} ms/call  wall {(t2-t0)/50*1000:6.3f} ms")

    # expert graph replay through _run_expert_graph on layer 0 (slots loaded)
    arena = rt.arena
    loaded = list(arena.by_layer[li].keys())[:8]
    if len(loaded) < 8:
        print("layer0 loaded experts:", len(loaded), "skip expert bench")
    else:
        rows = [arena.lookup(li, e) for e in loaded]
        orig_prof = getattr(rt, "_moe_prof", None)
        rt._moe_prof = {"gate": 0.0, "sync": 0.0, "submit": 0.0, "load": 0.0,
                        "g_idx": 0.0, "g_flat": 0.0, "replay": 0.0}
        flat = torch.randn((1, 2560), dtype=torch.bfloat16, device="cuda")
    wt = torch.full((1, 8), 0.125, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            rt._run_expert_graph(li, rows, flat, None, wt)
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        print(f"{'expert_run':12s} host {(t1-t0)/50*1000:6.3f} ms/call  wall {(t2-t0)/50*1000:6.3f} ms"
              f"  (prof g_idx {rt._moe_prof['g_idx']/50*1000:.3f} replay {rt._moe_prof['replay']/50*1000:.3f})")
        rt._moe_prof = orig_prof

    # interleaved pattern like decode: gate->shared->expert x40
    gs = [rt.layers[i].mlp.gate for i in range(42) if hasattr(rt.layers[i].mlp, "gate")]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        for g in gs:
            g(x)
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    print(f"gate x{len(gs)}x10  host {(t1-t0)/10*1000:7.2f} ms/tour  wall {(t2-t0)/10*1000:7.2f} ms")


if __name__ == "__main__":
    main()
