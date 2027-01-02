"""M22.1: measure the occupancy of the non-expert MLPs (dense L0-1 + shared experts)
before/after the int8 row-wise conversion, and record init / prefill / decode.

Run once per config, in fresh processes (same GPU is 64GB UMA, one model at a time):
  python probe/m22_nonexpert_w8.py --out C:/LLaDA3-ROCm/logs/_m22_nonexpert_on.json
  set LLADA3_NO_NONEXPERT_W8=1 && python probe/m22_nonexpert_w8.py --out ..._off.json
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
import torch.nn as nn  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache, _W8Linear  # noqa: E402

Q4 = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")


def _scope_modules(rt):
    n_dense = int(getattr(rt.config, "first_k_dense_replace", 0) or 0)
    out = []
    for li in range(min(n_dense, rt.num_layers)):
        mlp = rt.layers[li].mlp
        if not hasattr(mlp, "gate"):
            out.append((f"dense.L{li}", mlp))
    for li in range(n_dense, rt.num_layers):
        se = getattr(rt.layers[li].mlp, "shared_experts", None)
        if se is not None:
            out.append((f"shared.L{li}", se))
    return out


def _survey(rt):
    """Bytes actually resident for the target MLPs vs what bf16 would take."""
    act = 0
    bf16_ref = 0
    n_lin = 0
    n_w8 = 0
    per_proj = {}
    for tag, mlp in _scope_modules(rt):
        kind = tag.split(".")[0]
        for name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, name)
            if isinstance(mod, _W8Linear):
                n_w8 += 1
                rows, k = mod.out_features, mod.in_features
                cur = mod.w8.numel() * mod.w8.element_size() + mod.scale.numel() * mod.scale.element_size()
                ref = rows * k * 2
            elif isinstance(mod, nn.Linear):
                n_lin += 1
                rows, k = mod.out_features, mod.in_features
                cur = mod.weight.numel() * mod.weight.element_size()
                ref = rows * k * 2
            else:
                continue
            act += cur
            bf16_ref += ref
            d = per_proj.setdefault(f"{kind}.{name}", {"count": 0, "actual_bytes": 0, "bf16_bytes": 0})
            d["count"] += 1
            d["actual_bytes"] += cur
            d["bf16_bytes"] += ref
    return {"actual_bytes": act, "bf16_bytes": bf16_ref, "saved_bytes": bf16_ref - act,
            "n_w8_modules": n_w8, "n_bf16_modules": n_lin, "per_proj": per_proj}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4", default=Q4)
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--prompt-file", default=r"C:/LLaDA3-ROCm/prompt512.txt")
    ap.add_argument("--out", default=r"C:/LLaDA3-ROCm/logs/_m22_nonexpert.json")
    ap.add_argument("--skip-prefill", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=args.q4, per_layer_cache=args.per_layer,
                         expert_cache=args.per_layer * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    init_wall = time.perf_counter() - t0
    torch.cuda.synchronize()
    res = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rc": rt.rc.as_dict(),
        "nonexpert_w8": {
            "modules": int(getattr(rt, "nonexpert_w8_modules", 0)),
            "seconds": round(float(getattr(rt, "nonexpert_w8_seconds", 0.0)), 3),
            "saved_bytes_reported": int(getattr(rt, "nonexpert_w8_saved_bytes", 0)),
        },
        "init_timings": {k: round(v, 2) for k, v in rt.init_timings.items()},
        "init_wall_s": round(init_wall, 2),
        "gpu_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "mlp_targets": _survey(rt),
    }
    # alloc right after init is the comparable number for both configs
    if not args.skip_prefill:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            ids = [int(x) for x in f.read().split()]
        cache = TrackedCache()
        t1 = time.perf_counter()
        h, cache = rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
        _ = torch.argmax(rt.logits(h)[0, -1].float())
        torch.cuda.synchronize()
        res["prefill_s"] = round(time.perf_counter() - t1, 3)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        t2 = time.perf_counter()
        for _ in range(4):
            h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
            nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        torch.cuda.synchronize()
        res["decode4_avg_ms"] = round((time.perf_counter() - t2) * 1000 / 4, 2)
        res["gpu_alloc_after_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
        res["gpu_peak_after_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
