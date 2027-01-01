"""Phase-level in-context timing of one decode step (host wall + GPU events).

Instruments (per MoE layer):
  gate forward (GPU span), topk_idx.cpu() host wall, misses read-wait,
  gather (index_select), graph replay (GPU span), weighted sum, shared_experts.
"""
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
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    ids = tok.encode("The capital of France is").ids
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=r"C:/LLaDA3-ROCm/q4", per_layer_cache=208,
                         expert_cache=208 * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
    nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
    for _ in range(12):
        h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))

    acc = {}
    def add(k, v):
        acc[k] = acc.get(k, 0.0) + v

    # patch gate forward with GPU events
    for layer in rt.layers:
        mlp = layer.mlp
        if not hasattr(mlp, "gate"):
            continue
        gate = mlp.gate
        orig = gate.forward

        def wrap(hs, *a, _orig=orig, **kw):
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            out = _orig(hs, *a, **kw)
            e1.record()
            out[0].clone()  # no-op? keep tuple
            acc.setdefault("_ev", []).append((e0, e1, "gate"))
            return out
        gate.forward = wrap

    # patch _run_expert_graph to time gather & replay
    orig_run = rt._run_expert_graph
    def run_graph(layer_idx, rows, flat, lim):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e3 = torch.cuda.Event(enable_timing=True)
        graph = rt._expert_graphs.get(lim)
        if graph is None:
            graph = rt._build_expert_graph(lim)
            rt._expert_graphs[lim] = graph
        e0.record()
        rt._g_idx.copy_(torch.tensor(rows, dtype=torch.long))
        torch.index_select(rt.arena.slot_view(layer_idx), 0, rt._g_idx, out=rt._g_stg)
        e1.record()
        rt._g_flat.copy_(flat)
        e2.record()
        graph.replay()
        e3.record()
        acc.setdefault("_ev", []).extend([(e0, e1, "gather"), (e2, e3, "replay")])
        t = time.perf_counter()  # host cost marker
        acc["host_graph"] = acc.get("host_graph", 0.0)
    rt._run_expert_graph = run_graph

    orig_load = rt._decode_load_misses_packed
    def load_misses(layer_idx, experts, futs):
        t0 = time.perf_counter()
        orig_load(layer_idx, experts, futs)
        add("host_miss_wait", time.perf_counter() - t0)
        add("n_miss", len(experts))
    rt._decode_load_misses_packed = load_misses

    # host timing of whole forward + capture of misses
    for trial in range(3):
        acc.clear()
        acc["_ev"] = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        tot = {"gate": 0.0, "gather": 0.0, "replay": 0.0}
        for a, b, name in acc["_ev"]:
            tot[name] += a.elapsed_time(b)
        print(f"[trial {trial}] wall {wall*1000:.1f} ms | gate {tot['gate']:.1f} | gather {tot['gather']:.1f} | "
              f"replay {tot['replay']:.1f} | miss-wait host {acc.get('host_miss_wait',0)*1000:.1f} ms "
              f"({int(acc.get('n_miss',0))} miss)")


if __name__ == "__main__":
    main()

# appended: replay timing in the same process/buffers
def _replay_bench():
    pass
