"""M20.4 router statistics: expert frequency, coverage@K, domain profile, unions.

Runs the calibration set (tests/eval/router_calib.json, 149 prompts, 7 domains,
<=1024 tokens each) through the real model as plain prefills and taps the router
gate output of every MoE layer (read-only: no weights are written).

Outputs (logs/_m20_router_stats.json):
  layer_counts[layer][expert]      token selections over the whole set
  layer_wsum[layer][expert]        sum of routing weights (sigmoid-normalised)
  coverage@{170,208,256,320}       per-layer top-K mass: mean/min/max/worst layer
  top20_super                      highest-frequency (layer, expert) pairs
  domain_layer_counts[domain]      selections split by domain
  domain_top[domain]               top-10 (layer, expert) per domain
  per_prompt[].union               per-layer unique-expert count (prefill union)
  union_stats                      distribution / percentiles / <=K fractions

Usage:
  python probe/m20_router_stats.py --out C:/LLaDA3-ROCm/logs/_m20_router_stats.json
  python probe/m20_router_stats.py --limit 4 --out C:/LLaDA3-ROCm/logs/_m20_router_smoke.json
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
REPO = os.path.join(HERE, "..")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from llada3_rocm.stream_model import (  # noqa: E402
    DEFAULT_META_DIR, StreamingLLaDA3, TrackedCache)

CALIB = os.path.join(REPO, "tests", "eval", "router_calib.json")
Q4 = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")
KS = (170, 208, 256, 320)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default=CALIB)
    ap.add_argument("--q4", default=Q4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=r"C:/LLaDA3-ROCm/logs/_m20_router_stats.json")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    prompts = json.load(open(args.calib, encoding="utf-8"))
    if args.limit:
        prompts = prompts[:args.limit]

    t0 = time.time()
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=args.q4, per_layer_cache=208,
                         expert_cache=208 * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    init_s = time.time() - t0
    print(f"[init] {init_s:.1f}s alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
          f"prompts={len(prompts)}", flush=True)

    moe_layers = [i for i, l in enumerate(rt.layers) if hasattr(l.mlp, "gate")]
    nL = len(moe_layers)
    nE = 512
    k = int(rt.config.num_experts_per_tok)

    # ---- tap the gate of each MoE layer ----------------------------------
    cur = {}  # layer -> (idx_flat ndarray, w_flat ndarray)

    for li in moe_layers:
        gate = rt.layers[li].mlp.gate
        orig = gate.forward

        def fwd(hidden_states, _orig=orig, _li=li):
            idx, w, logits = _orig(hidden_states)
            cur[_li] = (idx.detach().reshape(-1).cpu().numpy().astype(np.int64),
                        w.detach().reshape(-1).float().cpu().numpy())
            return idx, w, logits

        gate.forward = fwd

    counts = np.zeros((nL, nE), dtype=np.int64)
    wsum = np.zeros((nL, nE), dtype=np.float64)
    dom_counts = defaultdict(lambda: np.zeros((nL, nE), dtype=np.int64))
    per_prompt = []

    with torch.inference_mode():
        for pi, p in enumerate(prompts):
            ids = tok.encode(p["prompt"]).ids[: args.max_tokens]
            if not ids:
                continue
            cur.clear()
            cache = TrackedCache()
            t1 = time.time()
            rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
            dt = time.time() - t1
            union = []
            for j, li in enumerate(moe_layers):
                idx, w = cur[li]
                bc = np.bincount(idx, minlength=nE)
                counts[j] += bc
                wsum[j] += np.bincount(idx, weights=w, minlength=nE)
                dom_counts[p["domain"]][j] += bc
                union.append(int(np.count_nonzero(bc)))
            per_prompt.append(dict(
                id=p["id"], domain=p["domain"], tokens=len(ids),
                union=union, union_mean=round(float(np.mean(union)), 2),
                union_max=int(np.max(union)), union_min=int(np.min(union)),
                read_gb=round(rt.stats.expert_bytes / 1e9, 2), sec=round(dt, 2),
            ))
            if (pi + 1) % 10 == 0 or pi == 0 or pi == len(prompts) - 1:
                print(f"[{pi+1:3d}/{len(prompts)}] {p['id']:8s} {p['domain']:4s} "
                      f"tok={len(ids):4d} union mean={np.mean(union):5.1f} max={np.max(union):3d} "
                      f"{dt:5.2f}s", flush=True)

    # ---- coverage@K --------------------------------------------------------
    tot_per_layer = counts.sum(axis=1)  # each == sum_tokens * k
    coverage = {}
    for K in KS:
        per = []
        for j in range(nL):
            s = np.sort(counts[j])[::-1]
            per.append(float(s[:K].sum() / max(1, s.sum())))
        coverage[str(K)] = dict(
            per_layer=[round(x, 4) for x in per],
            mean=round(float(np.mean(per)), 4), min=round(float(np.min(per)), 4),
            worst_layer=int(moe_layers[int(np.argmin(per))]),
            max=round(float(np.max(per)), 4),
        )
    cov_total = {}
    for K in KS:
        s = np.sort(counts.sum(axis=0))[::-1]  # pooled over layers (same expert id across layers)
        cov_total[str(K)] = round(float(s[:K].sum() / s.sum()), 4)

    # ---- super experts -----------------------------------------------------
    flat = counts.reshape(-1)
    order = np.argsort(flat)[::-1]
    top20 = []
    for r in order[:20]:
        j, e = divmod(int(r), nE)
        share = float(flat[r] / tot_per_layer[j])
        top20.append(dict(layer=int(moe_layers[j]), expert=int(e),
                          count=int(flat[r]), share_of_layer=round(share, 4),
                          lift=round(share * nE, 2)))

    # ---- domain profile ----------------------------------------------------
    dom_layer = {}
    dom_top = {}
    for d, arr in dom_counts.items():
        dom_layer[d] = arr.astype(int).tolist()
        crow = arr.reshape(-1)
        o = np.argsort(crow)[::-1][:10]
        tl = arr.sum(axis=1)
        items = []
        for r in o:
            j, e = divmod(int(r), nE)
            items.append(dict(layer=int(moe_layers[j]), expert=int(e), count=int(crow[r]),
                              share_of_layer=round(float(crow[r] / max(1, tl[j])), 4)))
        dom_top[d] = items

    # ---- union statistics --------------------------------------------------
    all_mean = np.array([x["union_mean"] for x in per_prompt])
    all_max = np.array([x["union_max"] for x in per_prompt])
    cells = np.array([u for x in per_prompt for u in x["union"]])
    hist_edges = list(range(0, 513, 32))
    hist, _ = np.histogram(cells, bins=hist_edges)
    union_stats = dict(
        prompts=len(per_prompt),
        per_prompt_mean_union=dict(
            mean=round(float(all_mean.mean()), 2),
            p0=float(all_mean.min()), p10=round(float(np.percentile(all_mean, 10)), 1),
            p50=round(float(np.percentile(all_mean, 50)), 1),
            p90=round(float(np.percentile(all_mean, 90)), 1),
            p100=float(all_mean.max()),
            frac_le={str(K): round(float((all_mean <= K).mean()), 4) for K in KS},
        ),
        per_prompt_max_union=dict(
            mean=round(float(all_max.mean()), 2), p50=round(float(np.percentile(all_max, 50)), 1),
            p90=round(float(np.percentile(all_max, 90)), 1), p100=float(all_max.max()),
            frac_le={str(K): round(float((all_max <= K).mean()), 4) for K in KS},
        ),
        per_prompt_layer_cells=dict(
            n=int(cells.size), mean=round(float(cells.mean()), 2),
            p50=round(float(np.percentile(cells, 50)), 1),
            p90=round(float(np.percentile(cells, 90)), 1),
            p99=round(float(np.percentile(cells, 99)), 1),
            max=int(cells.max()),
            frac_le={str(K): round(float((cells <= K).mean()), 4) for K in KS},
        ),
        by_domain={},
        histogram=dict(edges=hist_edges, counts=[int(x) for x in hist]),
    )
    doms = sorted({x["domain"] for x in per_prompt})
    for d in doms:
        m = np.array([x["union_mean"] for x in per_prompt if x["domain"] == d])
        union_stats["by_domain"][d] = dict(n=int(m.size), mean=round(float(m.mean()), 2),
                                           p50=round(float(np.percentile(m, 50)), 1),
                                           max=round(float(m.max()), 1))

    res = dict(
        meta=dict(calib=args.calib, prompts=len(per_prompt), layers=[int(x) for x in moe_layers],
                  num_experts=nE, k=k,
                  tokens_total=int(sum(x["tokens"] for x in per_prompt)),
                  init_s=round(init_s, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                  q4=args.q4),
        coverage=coverage, coverage_pooled_across_layers=cov_total,
        top20_super=top20, domain_top=dom_top,
        domain_layer_counts=dom_layer,
        layer_counts=counts.astype(int).tolist(),
        layer_wsum=[np.round(x, 3).tolist() for x in wsum],
        per_prompt=per_prompt, union_stats=union_stats,
    )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)

    print(f"\n== M20.4 router stats ({len(per_prompt)} prompts, {nL} MoE layers, k={k}) ==")
    for K in KS:
        c = coverage[str(K)]
        print(f"  coverage@{K:3d}: mean {c['mean']*100:6.2f}%  min {c['min']*100:6.2f}% (layer {c['worst_layer']})  "
              f"max {c['max']*100:6.2f}%  | pooled-id {cov_total[str(K)]*100:5.1f}%")
    print("  union: per-prompt mean union "
          f"mean {union_stats['per_prompt_mean_union']['mean']} p50 {union_stats['per_prompt_mean_union']['p50']} "
          f"p90 {union_stats['per_prompt_mean_union']['p90']} max {union_stats['per_prompt_mean_union']['p100']}  "
          f"<=208: {union_stats['per_prompt_mean_union']['frac_le']['208']*100:.1f}%")
    print(f"         per-(prompt,layer) cells mean {union_stats['per_prompt_layer_cells']['mean']} "
          f"p50 {union_stats['per_prompt_layer_cells']['p50']} p90 {union_stats['per_prompt_layer_cells']['p90']} "
          f"max {union_stats['per_prompt_layer_cells']['max']}  <=208: "
          f"{union_stats['per_prompt_layer_cells']['frac_le']['208']*100:.1f}%")
    print("  top 8 super experts:")
    for x in top20[:8]:
        print(f"    L{x['layer']} e{x['expert']:3d} count {x['count']:6d} share {x['share_of_layer']*100:5.2f}% "
              f"lift {x['lift']:5.1f}x")
    print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
