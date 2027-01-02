"""M20.3 Gate A: asym (q4) vs sym (q4_sym_m18) A/B comparison.

Usage:
  python tests/eval/ab_compare.py \
      --asym C:/LLaDA3-ROCm/logs/_m20_qa_asym.jsonl \
      --sym  C:/LLaDA3-ROCm/logs/_m20_qa_sym.jsonl \
      [--out docs/_M20_QUALITY_TABLE.md] [--json docs/_M20_QUALITY_TABLE.json]

Prints a per-set / per-category table, the list of items whose verdict differs
between the two versions, and latency statistics; optionally writes a Markdown
table (for docs/M20_QUALITY.md) and a machine-readable JSON.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score as sc  # noqa: E402


def load(path):
    recs = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            recs[r["id"]] = r
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asym", required=True)
    ap.add_argument("--sym", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--n", type=int, default=20, help="candidates listed in table (top average elapsed, both versions)")
    args = ap.parse_args()

    prompts = json.load(open(sc.PROMPTS, encoding="utf-8"))
    A, B = load(args.asym), load(args.sym)
    order = [p["id"] for p in prompts]
    meta = {p["id"]: p for p in prompts}

    rows = []
    for pid in order:
        if pid not in A or pid not in B:
            continue
        ra, rb = sc.score_record(A[pid]), sc.score_record(B[pid])
        rows.append(dict(
            id=pid, set=meta[pid].get("set"), category=meta[pid]["category"],
            a_ok=ra["ok"], b_ok=rb["ok"], a_note=ra["note"], b_note=rb["note"],
            a_elapsed=A[pid].get("elapsed_s"), b_elapsed=B[pid].get("elapsed_s"),
            a_rlen=len(A[pid].get("reasoning") or ""), b_rlen=len(B[pid].get("reasoning") or ""),
            a_clen=len(A[pid].get("content") or ""), b_clen=len(B[pid].get("content") or ""),
            a_finish=A[pid].get("finish"), b_finish=B[pid].get("finish"),
        ))

    def agg(sel):
        rs = [r for r in rows if sel(r)]
        n = len(rs)
        return dict(
            n=n, a_pass=sum(r["a_ok"] for r in rs), b_pass=sum(r["b_ok"] for r in rs),
            a_ids=[r["id"] for r in rs if r["a_ok"]], b_ids=[r["id"] for r in rs if r["b_ok"]],
            a_elapsed=round(sum(r["a_elapsed"] or 0 for r in rs), 1),
            b_elapsed=round(sum(r["b_elapsed"] or 0 for r in rs), 1),
        )

    total = agg(lambda r: True)
    by_set = {s: agg(lambda r, s=s: r["set"] == s) for s in ("m17", "ext")}
    cats = sorted({r["category"] for r in rows})
    by_cat = {c: agg(lambda r, c=c: r["category"] == c) for c in cats}
    flips = [r for r in rows if r["a_ok"] != r["b_ok"]]

    print(f"n={total['n']}  asym={total['a_pass']}/{total['n']}  sym={total['b_pass']}/{total['n']}")
    for s, v in by_set.items():
        print(f"  set {s:4s}: asym {v['a_pass']}/{v['n']}  sym {v['b_pass']}/{v['n']}"
              f"   elapsed asym {v['a_elapsed']:.0f}s vs sym {v['b_elapsed']:.0f}s")
    print("  category    asym  sym")
    for c in cats:
        v = by_cat[c]
        print(f"  {c:11s} {v['a_pass']:3d}/{v['n']:<3d} {v['b_pass']:3d}/{v['n']:<3d}")
    print("flips (asym != sym):")
    for r in flips:
        print(f"  {r['id']:6s} {r['category']:11s} asym={'PASS' if r['a_ok'] else 'FAIL'}"
              f" sym={'PASS' if r['b_ok'] else 'FAIL'}"
              f"  a.note={r['a_note']!r} b.note={r['b_note']!r}")

    md = []
    md.append("| 集合 / 类别 | 题数 | asym 正确 | sym 正确 | asym 总耗时 | sym 总耗时 |")
    md.append("|---|---:|---:|---:|---:|---:|")
    md.append(f"| **M17 原 18 题** | {by_set['m17']['n']} | {by_set['m17']['a_pass']} | {by_set['m17']['b_pass']} | {by_set['m17']['a_elapsed']:.0f}s | {by_set['m17']['b_elapsed']:.0f}s |")
    md.append(f"| **扩展 24 题** | {by_set['ext']['n']} | {by_set['ext']['a_pass']} | {by_set['ext']['b_pass']} | {by_set['ext']['a_elapsed']:.0f}s | {by_set['ext']['b_elapsed']:.0f}s |")
    md.append(f"| **合计** | {total['n']} | **{total['a_pass']}** | **{total['b_pass']}** | {total['a_elapsed']:.0f}s | {total['b_elapsed']:.0f}s |")
    for c in cats:
        v = by_cat[c]
        md.append(f"| {c} | {v['n']} | {v['a_pass']} | {v['b_pass']} | {v['a_elapsed']:.0f}s | {v['b_elapsed']:.0f}s |")
    md_text = "\n".join(md)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        open(args.out, "w", encoding="utf-8", newline="\n").write(md_text + "\n")
        print(f"[saved] {args.out}")
    if args.json:
        json.dump(dict(total=total, by_set=by_set, by_category=by_cat,
                       flips=[{k: r[k] for k in ("id", "category", "a_ok", "b_ok", "a_note", "b_note")} for r in flips],
                       rows=rows),
                  open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[saved] {args.json}")


if __name__ == "__main__":
    main()
