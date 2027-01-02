"""M20.2 benchmark norm: fixed token stream x N repeats, report median/min/max.

Wraps ``probe/m19_fixed_ab.py`` as one fresh subprocess per repeat (fresh init,
prefill and arena state -> independent samples), then aggregates:

  avg_ms / tok_s            over all steps  (same definition as m19_fixed_ab)
  avg_ms_w12 / tok_s_w12    excluding the first --warm steps (default 12,
                            the M20 roadmap "warm 12 steps" norm)
  step_median_ms            per-run median step time, taken over steps > warm
  tail50_ms / tail50_tok_s  mean of last 50 steps (m19 definition)
  hit_rate / gb_per_tok     over the timed steps

A single run fluctuates by up to +-8 % on this machine, so only the median over
>=3 repeats counts (docs/ROADMAP_M20.md §0).

Usage:
  python probe/m20_bench.py --ids C:/LLaDA3-ROCm/logs/_m19_ref_ids.json \
      --repeats 3 --label baseline
  python probe/m20_bench.py --ids ... --repeats 3 --label m21 --out logs/_m20_bench_m21.json
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FIXED = os.path.join(HERE, "m19_fixed_ab.py")
PY = sys.executable


def _stats(ms):
    return dict(avg=sum(ms) / len(ms), median=statistics.median(ms),
                min=min(ms), max=max(ms))


def _summ(vals):
    vals = [v for v in vals if v is not None]
    return dict(median=round(statistics.median(vals), 3), min=round(min(vals), 3),
                max=round(max(vals), 3), n=len(vals))


def run_one(args, k, run_out):
    cmd = [PY, FIXED, "--ids", args.ids, "--out", run_out,
           "--prompt-file", args.prompt_file, "--q4", args.q4,
           "--per-layer", str(args.per_layer)]
    t0 = time.time()
    print(f"[repeat {k+1}/{args.repeats}] {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    if r.returncode != 0 or not os.path.exists(run_out):
        sys.stderr.write(r.stdout[-2000:] + "\n" + r.stderr[-3000:] + "\n")
        raise SystemExit(f"repeat {k+1} failed (rc={r.returncode})")
    for line in r.stdout.splitlines():
        if line.startswith("[init]") or line.startswith("[fixed]"):
            print("   " + line, flush=True)
    d = json.load(open(run_out, encoding="utf-8"))
    steps = d["detail"]
    ms = [x["ms"] for x in steps]
    warm = min(args.warm, len(ms) - 1)
    ms_w = ms[warm:]
    tail = ms[-50:] if len(ms) >= 50 else ms
    hits = sum(x["hits"] for x in steps[warm:])
    misses = sum(x["misses"] for x in steps[warm:])
    gb = sum(x["mb"] for x in steps[warm:]) / 1000.0
    n_w = len(ms_w)
    st = _stats(ms_w)
    rec = dict(
        repeat=k + 1, wall_s=round(dt, 1), init_s=d.get("init_s"), alloc_gb=d.get("alloc_gb"),
        steps=len(ms), warm=warm, steps_timed=n_w,
        avg_ms=round(sum(ms) / len(ms), 2), tok_s=round(1000.0 / (sum(ms) / len(ms)), 2),
        avg_ms_w12=round(st["avg"], 2), tok_s_w12=round(1000.0 / st["avg"], 2),
        median_ms=round(st["median"], 2), min_ms=round(st["min"], 1), max_ms=round(st["max"], 1),
        tail50_ms=round(sum(tail) / len(tail), 2), tail50_tok_s=round(1000.0 / (sum(tail) / len(tail)), 2),
        hits=hits, misses=misses,
        hit_rate=round(hits / max(1, hits + misses), 4),
        gb_round=round(gb, 3), gb_per_tok=round(gb / max(1, n_w), 4),
    )
    return rec, run_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=r"C:/LLaDA3-ROCm/logs/_m19_ref_ids.json")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warm", type=int, default=12)
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--q4", default=os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18"))
    ap.add_argument("--prompt-file", default=r"C:/LLaDA3-ROCm/prompt512.txt")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--out", default="")
    ap.add_argument("--keep-runs", action="store_true",
                    help="keep per-repeat _m20_bench_<label>_r{k}.json (default: keep too)")
    args = ap.parse_args()
    out = args.out or rf"C:/LLaDA3-ROCm/logs/_m20_bench_{args.label}.json"

    runs, files = [], []
    for k in range(args.repeats):
        run_out = rf"C:/LLaDA3-ROCm/logs/_m20_bench_{args.label}_r{k+1}.json"
        rec, f = run_one(args, k, run_out)
        runs.append(rec)
        files.append(f)

    keys = ["avg_ms", "tok_s", "avg_ms_w12", "tok_s_w12", "median_ms", "tail50_ms",
            "tail50_tok_s", "hit_rate", "gb_per_tok", "init_s", "alloc_gb"]
    summary = {k: _summ([r.get(k) for r in runs]) for k in keys}
    res = dict(
        meta=dict(ids=args.ids, repeats=args.repeats, warm=args.warm, q4=args.q4,
                  per_layer=args.per_layer, prompt_file=args.prompt_file,
                  label=args.label, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                  note="one fresh subprocess per repeat; median over repeats is the headline",
                  gpu_clk=None, gpu_temp=None,
                  env="rocm-smi/amdsmi unavailable on this machine -> no clock/temp fields"),
        runs=runs,
        summary=summary,
        run_files=files,
    )
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    s = summary
    print(f"\n== m20_bench [{args.label}] {args.repeats} repeats (warm {args.warm}) ==")
    print(f"  {'metric':14s} {'median':>9s} {'min':>9s} {'max':>9s}")
    for k in keys:
        if s[k]["n"]:
            print(f"  {k:14s} {s[k]['median']:9.3f} {s[k]['min']:9.3f} {s[k]['max']:9.3f}")
    print("  runs:")
    for r in runs:
        print(f"    r{r['repeat']}: avg {r['avg_ms']} ms ({r['tok_s']} tok/s)  w12 {r['avg_ms_w12']} ms "
              f"({r['tok_s_w12']} tok/s)  median {r['median_ms']}  tail50 {r['tail50_ms']}  "
              f"hit {r['hit_rate']*100:.2f}%  {r['gb_per_tok']} GB/tok")
    print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
