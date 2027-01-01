"""M15 profile: AR decode step breakdown on 42 layers (host wall + GPU event spans).

Measures one decode step (forward + lm_head + argmax) split into:
  attn (KDA 35 / MLA 7), gate, expert graph replay, shared-expert, miss IO wait,
  lm_head, and host sync stalls.  Run from repo root:

  python probe/m15_profile.py [--steps 6] [--warm 12] [--engine ar|spec]
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
PROMPT = [678, 7706, 300, 11406, 341]  # "The capital of France is"


def _ev():
    return torch.cuda.Event(enable_timing=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warm", type=int, default=12)
    ap.add_argument("--per-layer", type=int, default=208)
    args = ap.parse_args()

    rt = StreamingLLaDA3(
        layer_limit=42, q4_dir=Q4, per_layer_cache=args.per_layer,
        resident_layers=True, packed_arena=True)
    t0 = time.perf_counter()
    ng = rt.prebuild_expert_graphs(sync=True)
    print(f"[init] graphs={ng} in {time.perf_counter()-t0:.2f}s", flush=True)

    cache = TrackedCache()
    with torch.inference_mode():
        h, cache = rt.forward_step(torch.tensor([PROMPT], dtype=torch.long), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        for _ in range(args.warm):
            h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
            logits = rt.logits(h).float()[0, -1]
            nxt = int(torch.argmax(logits))

        # ---------------- instrumentation ----------------
        rec = []  # (layer, kind, e0, e1)

        def wrap(obj, kind, layer_idx):
            orig = obj.forward

            def fn(*a, _orig=orig, _k=kind, _i=layer_idx, **kw):
                e0 = _ev(); e0.record()
                out = _orig(*a, **kw)
                e1 = _ev(); e1.record()
                rec.append((_i, _k, e0, e1))
                return out
            obj.forward = fn
            return orig

        for i, layer in enumerate(rt.layers):
            wrap(layer.attention, "attn", i)
            wrap(layer.mlp, "mlp", i)
            g = getattr(layer.mlp, "gate", None)
            if g is not None:
                wrap(g, "gate", i)
            se = getattr(layer.mlp, "shared_experts", None)
            if se is not None:
                wrap(se, "shared", i)

        orig_run = rt._run_expert_graph

        def run_graph(layer_idx, rows, flat, lim, *a, **kw):
            e0 = _ev(); e0.record()
            orig_run(layer_idx, rows, flat, lim, *a, **kw)
            e1 = _ev(); e1.record()
            rec.append((layer_idx, "expert_graph", e0, e1))

        rt._run_expert_graph = run_graph

        tang = {"miss_host": 0.0, "n_miss": 0}
        orig_load = rt._decode_load_misses_packed

        def load_wrap(layer_idx, experts, futs):
            t = time.perf_counter()
            orig_load(layer_idx, experts, futs)
            tang["miss_host"] += time.perf_counter() - t
            tang["n_miss"] += len(experts)

        rt._decode_load_misses_packed = load_wrap
        orig_submit = rt._decode_submit_misses
        n_submit = [0]

        def submit_wrap(layer_idx, experts):
            n_submit[0] += len(experts)
            t = time.perf_counter()
            out = orig_submit(layer_idx, experts)
            tang["miss_submit"] = tang.get("miss_submit", 0.0) + time.perf_counter() - t
            return out

        rt._decode_submit_misses = submit_wrap

        # ---------------- timed steps ----------------
        totals = {}
        walls = []
        for si in range(args.steps):
            rec.clear()
            tang["miss_host"] = 0.0
            tang["n_miss"] = 0
            tang["miss_submit"] = 0.0
            n_submit[0] = 0
            e_start = _ev(); e_end = _ev()
            e_start.record()
            t0 = time.perf_counter()
            h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
            t_fwd = time.perf_counter()
            logits = rt.logits(h).float()[0, -1]
            t_log_enq = time.perf_counter()
            nxt = int(torch.argmax(logits))
            t_arg = time.perf_counter()
            torch.cuda.synchronize()
            t_end = time.perf_counter()
            e_end.record()
            torch.cuda.synchronize()
            step_gpu = e_start.elapsed_time(e_end)
            # aggregate spans
            agg = {}
            mlp_ids = set()
            gate_ids = set()
            for (i, k, a, b) in rec:
                agg[k] = agg.get(k, 0.0) + a.elapsed_time(b)
                if k == "mlp":
                    mlp_ids.add(i)
                if k == "gate":
                    gate_ids.add(i)
            # KDA / MLA split
            kda = mla = 0.0
            for (i, k, a, b) in rec:
                if k == "attn":
                    dt = a.elapsed_time(b)
                    if rt.layers[i].attention_layer_type == "attention":
                        mla += dt
                    else:
                        kda += dt
            agg["attn_kda"] = kda
            agg["attn_mla"] = mla
            agg["moe_rest"] = agg.get("mlp", 0.0) - agg.get("gate", 0.0)
            agg["total_gpu"] = step_gpu
            agg["host_fwd"] = (t_fwd - t0) * 1000
            agg["host_logits"] = (t_arg - t_fwd) * 1000
            agg["host_wall"] = (t_end - t0) * 1000
            agg["n_miss"] = tang["n_miss"]
            agg["miss_host"] = tang["miss_host"] * 1000
            agg["miss_submit"] = tang["miss_submit"] * 1000
            walls.append(agg)
            for k, v in agg.items():
                totals[k] = totals.get(k, 0.0) + v
        n = len(walls)
        print(f"\n== AR decode step, avg over {n} steps (42 layers, per_layer={args.per_layer}) ==")
        order = ["total_gpu", "host_wall", "host_fwd", "host_logits", "attn", "attn_kda",
                 "attn_mla", "mlp", "gate", "expert_graph", "shared", "moe_rest",
                 "miss_host", "miss_submit", "n_miss"]
        for k in order:
            if k in totals:
                v = totals[k] / n
                print(f"  {k:14s} {v:8.2f}" + (" ms" if k != "n_miss" else ""))
        w = totals["host_wall"] / n
        print(f"  => {1000.0/w:.2f} tok/s (wall includes forward+logits+argmax)")

        # dump one sample list of per-layer attn timings to see hot layers
        per = {}
        for (i, k, a, b) in rec:
            per.setdefault(k, []).append(a.elapsed_time(b))
        print("  last step attn per-layer (ms):",
              " ".join(f"{x:.2f}" for x in per.get("attn", [])))
        print("  last step gate per-layer (ms):",
              " ".join(f"{x:.2f}" for x in per.get("gate", [])))


if __name__ == "__main__":
    main()
