"""M20.5 init / startup breakdown (seconds per phase) for the 42-layer runtime.

Uses the timers now recorded in ``StreamingLLaDA3.init_timings`` (M20.5) and
also times the steps that happen right after construction in the server:
expert-graph prebuild, first prefill, first decode (lazy Triton compile /
graph capture would show up here).

Usage:
  python probe/m20_init_profile.py --out C:/LLaDA3-ROCm/logs/_m20_init.json
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402
from llada3_rocm.runtime_config import RuntimeConfig  # noqa: E402

Q4 = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4", default=Q4)
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--prompt-file", default=r"C:/LLaDA3-ROCm/prompt512.txt")
    ap.add_argument("--out", default=r"C:/LLaDA3-ROCm/logs/_m20_init.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=args.q4, per_layer_cache=args.per_layer,
                         expert_cache=args.per_layer * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    wall = time.perf_counter() - t0
    it = dict(rt.init_timings)

    t1 = time.perf_counter()
    n = rt.prebuild_expert_graphs(sync=True)
    graph_s = time.perf_counter() - t1

    with open(args.prompt_file, "r", encoding="utf-8") as f:
        ids = [int(x) for x in f.read().split()]
    with torch.inference_mode():
        cache = TrackedCache()
        t2 = time.perf_counter()
        h, cache = rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
        _ = torch.argmax(rt.logits(h)[0, -1].float())
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t2
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        t3 = time.perf_counter()
        h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        torch.cuda.synchronize()
        dec1_s = time.perf_counter() - t3
        t4 = time.perf_counter()
        h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        torch.cuda.synchronize()
        dec2_s = time.perf_counter() - t4

    total_init = it.get("total", wall)
    res = dict(
        init_timings={k: round(v, 2) for k, v in it.items()},
        init_wall_s=round(wall, 2),
        unaccounted_s=round(wall - total_init, 2),
        prebuild_expert_graphs_s=round(graph_s, 2), graphs=n,
        first_prefill_s=round(prefill_s, 2), first_decode_s=round(dec1_s, 3),
        second_decode_s=round(dec2_s, 3),
        gpu_alloc_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
        gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
        rc=rt.rc.as_dict(),
        kernel_count=getattr(rt, "kernel_count", None),
        triton_cache=os.environ.get("TRITON_CACHE_DIR", "~/.triton/cache (default)"),
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n== init breakdown (s) ==")
    for k, v in res["init_timings"].items():
        print(f"  {k:24s} {v:7.2f}")
    print(f"  {'init_wall':24s} {wall:7.2f}  (unaccounted {res['unaccounted_s']:+.2f})")
    print(f"  prebuild_expert_graphs  {graph_s:.2f}s ({n} graphs)")
    print(f"  first_prefill           {prefill_s:.2f}s")
    print(f"  first_decode            {dec1_s:.3f}s   second_decode {dec2_s:.3f}s")
    print(f"  gpu_alloc {res['gpu_alloc_gb']}GB peak {res['gpu_peak_gb']}GB")
    print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
