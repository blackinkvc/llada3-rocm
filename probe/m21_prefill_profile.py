"""M21.1 prefill / TTFT timeline: where do the 11.37 s of a 504-token prefill go?

Two views on the same runtime (42 layers, packed arena 208, real q4):

  host phase timers (per prefill, averaged over --steps measured prefills):
    emb / attn_kda / attn_mla / in_norm / post_norm / mlp (shared + prefill_moe)
    final_norm / lm_head / other / wall
    inside prefill_moe: prep (hits plan) / hit / miss / tail  (rt.moe_prof hooks)
    inside miss: read_wait (futures .result()), from wrapped _Q4Reader futures
    reads: expert GB, hits, misses

  optional torch.profiler pass (--profile): GPU kernel time by op category
    (unpack / gemm / kda / rmsnorm / elementwise / other) for one prefill.

Usage:
  python probe/m21_prefill_profile.py --out C:/LLaDA3-ROCm/logs/_m21_prefill_profile.json
  python probe/m21_prefill_profile.py --profile --steps 2
"""
import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")


def _ms(x):
    return x * 1000.0


class _Fut:
    __slots__ = ("_f", "acc")

    def __init__(self, f, acc):
        self._f, self.acc = f, acc

    def result(self):
        t0 = time.perf_counter()
        r = self._f.result()
        self.acc["read_wait"] += time.perf_counter() - t0
        return r


def install(rt, acc):
    """Wrap modules for host phase timing; accumulate into ``acc`` (seconds)."""
    for i, layer in enumerate(rt.layers):
        _wrap_leaf(layer, "layer", i, acc)
        _wrap_leaf(layer.attention, "attn", i, acc,
                   kind="attn_mla" if layer.attention_layer_type == "attention" else "attn_kda")
        _wrap_leaf(layer.input_layernorm, "in_norm", i, acc)
        _wrap_leaf(layer.post_attention_layernorm, "post_norm", i, acc)
        _wrap_leaf(layer.mlp, "mlp", i, acc)
        se = getattr(layer.mlp, "shared_experts", None)
        if se is not None:
            _wrap_leaf(se, "shared", i, acc)

    _wrap_leaf(rt.model.word_embeddings, "emb", None, acc)
    _wrap_leaf(rt.model.norm, "final_norm", None, acc)

    orig_moe = rt._prefill_moe_layer

    def moe_wrap(mlp, hidden_states, topk_idx, topk_weight, *a, **kw):
        t0 = time.perf_counter()
        out = orig_moe(mlp, hidden_states, topk_idx, topk_weight, *a, **kw)
        acc["prefill_moe"] += time.perf_counter() - t0
        return out

    rt._prefill_moe_layer = moe_wrap
    return acc


def _wrap_leaf(mod, key, i, acc, kind=None):
    orig = mod.forward

    def fwd(*a, **kw):
        t0 = time.perf_counter()
        out = orig(*a, **kw)
        dt = time.perf_counter() - t0
        acc[key] += dt
        acc[key + "_per_layer"][i] += dt
        if kind:
            acc[kind] += dt
        return out

    mod.forward = fwd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4", default=Q4)
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--prompt-file", default=r"C:/LLaDA3-ROCm/prompt512.txt")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--out", default=r"C:/LLaDA3-ROCm/logs/_m21_prefill_profile.json")
    args = ap.parse_args()

    with open(args.prompt_file, "r", encoding="utf-8") as f:
        ids = [int(x) for x in f.read().split()]
    print(f"prompt: {len(ids)} tokens", flush=True)

    t0 = time.time()
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=args.q4, per_layer_cache=args.per_layer,
                         expert_cache=args.per_layer * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    init_s = time.time() - t0
    print(f"[init] {init_s:.1f}s alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
          f"init_timings={ {k: round(v, 1) for k, v in rt.init_timings.items()} }", flush=True)

    # ---- wrap the q4 reader futures (read wait inside prefill) --------------
    acc = defaultdict(float)
    acc["read_wait"] = 0.0
    for k in ("layer", "attn", "attn_kda", "attn_mla", "in_norm", "post_norm", "mlp",
              "shared", "emb", "final_norm", "prefill_moe"):
        acc[k + "_per_layer"] = defaultdict(float)
    moe_prof = defaultdict(float)
    rt.moe_prof = moe_prof
    _moe_hprof = defaultdict(float)
    rt._moe_prof = _moe_hprof

    from llada3_rocm.stream_model import _Q4Reader
    orig_submit_ranges = _Q4Reader.submit_ranges

    def submit_ranges_wrap(self, path, specs, pinned):
        futs = orig_submit_ranges(self, path, specs, pinned)
        return [_Fut(f, acc) for f in futs]

    _Q4Reader.submit_ranges = submit_ranges_wrap

    with torch.inference_mode():
        # warm-up: small prefills to settle JIT / caches (not counted)
        for _ in range(2):
            c = TrackedCache()
            rt.forward_step(torch.tensor([ids[:24]], dtype=torch.long), c)
            torch.cuda.synchronize()

        install(rt, acc)
        steps = []
        for s in range(args.steps):
            for k in list(acc.keys()):
                if k.endswith("_per_layer"):
                    acc[k].clear()
                else:
                    acc[k] = 0.0
            moe_prof.clear()
            _moe_hprof.clear()
            s0 = rt.stats
            b0 = s0.expert_bytes
            h0, m0 = s0.expert_hits, s0.expert_misses
            c = TrackedCache()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            h, _ = rt.forward_step(torch.tensor([ids], dtype=torch.long), c)
            t2 = time.perf_counter()
            lg = rt.logits(h)[0, -1].float()
            _ = int(torch.argmax(lg))
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            rec = dict(
                wall_ms=round(_ms(t3 - t1), 1), fwd_ms=round(_ms(t2 - t1), 1),
                logits_argmax_ms=round(_ms(t3 - t2), 1),
                emb_ms=round(_ms(acc["emb"]), 2),
                layers_ms=round(_ms(acc["layer"]), 1),
                attn_kda_ms=round(_ms(acc["attn_kda"]), 1),
                attn_mla_ms=round(_ms(acc["attn_mla"]), 1),
                in_norm_ms=round(_ms(acc["in_norm"]), 1),
                post_norm_ms=round(_ms(acc["post_norm"]), 1),
                mlp_ms=round(_ms(acc["mlp"]), 1),
                shared_ms=round(_ms(acc["shared"]), 1),
                prefill_moe_ms=round(_ms(acc["prefill_moe"]), 1),
                final_norm_ms=round(_ms(acc["final_norm"]), 2),
                read_wait_ms=round(_ms(acc["read_wait"]), 1),
                moe_prep_ms=round(_ms(moe_prof["prep"]), 1),
                moe_hit_ms=round(_ms(moe_prof["hit"]), 1),
                moe_miss_ms=round(_ms(moe_prof["miss"]), 1),
                moe_tail_ms=round(_ms(moe_prof["tail"]), 1),
                n_hit=int(moe_prof["n_hit"]), n_miss=int(moe_prof["n_miss"]),
                read_gb=round((rt.stats.expert_bytes - b0) / 1e9, 2),
                stats_hits=int(rt.stats.expert_hits - h0),
                stats_misses=int(rt.stats.expert_misses - m0),
                attn_per_layer=[round(_ms(acc["attn_per_layer"].get(i, 0.0)), 2) for i in range(42)],
                mlp_per_layer=[round(_ms(acc["mlp_per_layer"].get(i, 0.0)), 2) for i in range(42)],
            )
            steps.append(rec)
            print(f"  [prefill {s+1}/{args.steps}] wall {rec['wall_ms']:.0f} ms  fwd {rec['fwd_ms']:.0f}  "
                  f"logits {rec['logits_argmax_ms']:.0f} | attn_kda {rec['attn_kda_ms']:.0f} "
                  f"attn_mla {rec['attn_mla_ms']:.0f} mlp {rec['mlp_ms']:.0f} (shared {rec['shared_ms']:.0f}, "
                  f"moe {rec['prefill_moe_ms']:.0f}: prep {rec['moe_prep_ms']:.0f} hit {rec['moe_hit_ms']:.0f} "
                  f"miss {rec['moe_miss_ms']:.0f} tail {rec['moe_tail_ms']:.0f}; wait {rec['read_wait_ms']:.0f}) "
                  f"n_hit {rec['n_hit']} n_miss {rec['n_miss']} read {rec['read_gb']}GB", flush=True)

        # ---- optional torch.profiler pass -------------------------------
        prof_out = None
        if args.profile:
            from torch.profiler import ProfilerActivity, profile
            c = TrackedCache()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                h, _ = rt.forward_step(torch.tensor([ids], dtype=torch.long), c)
                _ = rt.logits(h)[0, -1].float()
                torch.cuda.synchronize()
            rows = []
            for ev in prof.key_averages():
                dev_us = getattr(ev, "self_device_time_total", None)
                if dev_us is None:
                    dev_us = getattr(ev, "self_cuda_time_total", 0.0)
                cpu_us = getattr(ev, "self_cpu_time_total", 0.0)
                rows.append(dict(name=ev.key[:150], count=int(ev.count),
                                 dev_ms=round(dev_us / 1000.0, 2),
                                 cpu_ms=round(cpu_us / 1000.0, 2)))
            rows.sort(key=lambda r: -r["dev_ms"])
            cats = defaultdict(float)
            cnts = defaultdict(int)
            for r in rows:
                nm = r["name"].lower()
                if "unpack" in nm or "dequant" in nm:
                    c_ = "unpack"
                elif ("gemm" in nm or "rocblas" in nm or "cijk" in nm or "tensile" in nm
                      or "matmul" in nm or "bgemm" in nm or "w8_gemv" in nm or "w4_gemv" in nm):
                    c_ = "gemm_gemv"
                elif ("rmsnorm" in nm or "norm" in nm):
                    c_ = "norm"
                elif ("kda" in nm or "recurrent" in nm or "conv" in nm or "chunk" in nm
                      or "fla" in nm or "delta" in nm or "gate" in nm or "silu" in nm):
                    c_ = "kda_attn_act"
                elif ("elementwise" in nm or "vectorized" in nm or "copy" in nm or "cat" in nm
                      or "index" in nm or "scatter" in nm or "embedding" in nm or "pow" in nm
                      or "fill" in nm or "reduce" in nm or "softmax" in nm or "add" in nm
                      or "mul" in nm or "cast" in nm or "contiguous" in nm):
                    c_ = "elementwise_copy"
                else:
                    c_ = "other"
                cats[c_] += r["dev_ms"]
                cnts[c_] += r["count"]
            prof_out = dict(top=rows[:60], categories={k: round(v, 1) for k, v in
                                                       sorted(cats.items(), key=lambda kv: -kv[1])},
                            category_count=dict(cnts))
            print("\n== profiler GPU kernel time by category (ms) ==")
            for k, v in prof_out["categories"].items():
                print(f"  {k:18s} {v:9.1f}")
            print("  top 20 kernels by device time:")
            for r in rows[:20]:
                print(f"    {r['dev_ms']:8.1f} ms x{r['count']:5d}  {r['name'][:110]}")

    n = len(steps)
    keys = ["wall_ms", "fwd_ms", "logits_argmax_ms", "emb_ms", "layers_ms", "attn_kda_ms",
            "attn_mla_ms", "in_norm_ms", "post_norm_ms", "mlp_ms", "shared_ms", "prefill_moe_ms",
            "final_norm_ms", "read_wait_ms", "moe_prep_ms", "moe_hit_ms", "moe_miss_ms",
            "moe_tail_ms", "n_hit", "n_miss", "read_gb"]
    avg = {k: round(sum(s[k] for s in steps) / n, 2) for k in keys}
    avg["other_fwd_ms"] = round(avg["fwd_ms"] - avg["emb_ms"] - avg["layers_ms"]
                                - avg["final_norm_ms"], 1)
    res = dict(
        meta=dict(q4=args.q4, per_layer=args.per_layer, prompt_tokens=len(ids), steps=n,
                  init_s=round(init_s, 1), init_timings={k: round(v, 2) for k, v in rt.init_timings.items()},
                  time=time.strftime("%Y-%m-%d %H:%M:%S")),
        average=avg, steps=steps, profile=prof_out,
    )
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n== M21.1 prefill average (ms) ==")
    for k in keys:
        print(f"  {k:18s} {avg[k]:9.1f}")
    print(f"  {'other_fwd_ms':18s} {avg['other_fwd_ms']:9.1f}")
    print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
