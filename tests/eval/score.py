"""Rule-based auto-grader for tests/eval/prompts.json (M20.3).

Reads a JSONL produced by tests/eval/run_eval.py and prints per-question
pass/fail with the reason, category totals and a JSON summary.  Each check is a
deterministic pattern over the *final answer* (``content``), never the
reasoning.  Borderline items are flagged with ``note`` for manual review.

Usage:
  python tests/eval/score.py --jsonl C:/LLaDA3-ROCm/logs/_m20_qa_asym.jsonl
  python tests/eval/score.py --jsonl a.jsonl b.jsonl --out docs/_score.json
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "prompts.json")


def _s(t):
    return re.sub(r"\s+", "", t)


def _any(t, *subs):
    return any(s in t for s in subs)


def _word(t, num):
    return re.search(r"(?<![\d.])" + str(num) + r"(?![\d])", t) is not None


def _strip_fence(t):
    s = t.strip()
    m = re.fullmatch(r"```[a-zA-Z]*\s*\n?(.*?)\n?```", s, re.S)
    return (m.group(1).strip() if m else s), bool(m)


def chk_K1(t):
    s = _s(t)
    ok1 = ("C10H16N2O8" in s) or ("C₁₀H₁₆N₂O₈" in s)
    ok2 = _any(s, "1:1", "1：1", "1∶1", "1比1")
    return ok1 and ok2, f"formula={ok1} ratio={ok2}"


def chk_K2(t):
    names = (
        ("Furchgott", "弗奇戈特", "弗奇高特", "弗奇哥特", "费奇戈特", "弗奇戈尔特"),
        ("Ignarro", "伊格纳罗", "伊格纳洛", "伊格纳诺", "伊格纳罗"),
        ("Murad", "穆拉德", "缪拉德"),
    )
    got = [any(n in t for n in group) for group in names]
    no = ("一氧化氮" in t) or re.search(r"\bNO\b", t) is not None
    return all(got) and no, f"names={got} NO={no}"


def chk_K3(t):
    neg = _any(t, "没有编年体", "不存在编年体", "并无编年体", "无编年体", "并非编年体",
               "不是编年体", "都不是编年体", "均非编年体", "没有一部", "没有哪一部",
               "都不属于", "均不属于", "并没有", "不存在所谓")
    if not neg and "纪传体" in t:
        neg = _any(t, "没有", "不存在", "并无", "全部", "均为", "都是", "全是") and "编年体" in t
    clarify = _any(t, "不属于", "不在二十四史", "不在《二十四史》", "并非二十四史", "不是二十四史",
                   "不算", "不在其列", "不在其中", "不是一部", "非二十四史")
    note = f"neg={neg}" + (f" clarify={clarify}" if "资治通鉴" in t else "")
    return neg, note


def chk_K4(t):
    ok1 = _any(t, "Post", "波斯特", "波斯特定")
    return ok1 and ("1946" in t) and _any(t, "不可判定", "不可决定", "undecidable", "不存在", "不能判定"), \
        f"who={ok1} 1946={'1946' in t} undec={'不可判定' in t or '不可决定' in t or 'undecidable' in t.lower()}"


def chk_M1(t):
    return _any(t, "不变", "没有变化", "没变", "相同", "一样", "回到原价", "等于原价", "与原价相等"), ""


def chk_M2(t):
    ok = re.search(r"余数\D{0,8}43", t) is not None or _word(t[-80:], 43)
    return ok, ""


def chk_M3(t):
    s = _s(t)
    # 正确答案为 1/3（= 1650/4950）。原 M17 参考写的 67/150 = 2211/4950 与题面不符，已更正。
    ok = _any(s, "1/3", "1650/4950", "0.333", "33.3%", r"\frac{1}{3}", r"\frac{1650}{4950}")
    return ok, ""


def chk_M4(t):
    return ("两端" in t) and ("45" in t), ""


def chk_M5(t):
    return _any(t, "星期五", "周五"), ""


def chk_G1(t):
    return _word(t, 113), ""


def chk_C1(t):
    return _word(t, 11), ""


def chk_C2(t):
    s = _s(t)
    # 合法修法：写成 ==0（x % 2 == 0）、not x % 2、或明确说明"保留偶数/排除奇数"
    fix = ("==0" in s) or ("notx%2" in s) or ("偶数" in t and "奇数" in t)
    out = _word(t, 4) and _word(t, 16)
    bug = _any(t, "奇数", "bug", "错误", "改为", "修正")
    return fix and out and bug, f"fix={fix} out={out} bug={bug}"


def chk_C3(t):
    u = t.upper()
    rank = _any(u, "ROW_NUMBER", "RANK()", "DENSE_RANK", "MAX(")
    src = _any(u, "GROUP BY", "PARTITION BY", "OVER (", "OVER(", "JOIN")
    return ("SELECT" in u) and ("SALARY" in u) and rank and src, f"rank={rank} src={src}"


def chk_I1(t):
    s, fenced = _strip_fence(t)
    try:
        obj = json.loads(s)
        ok = obj == {"a": 2, "b": "cba"}
    except Exception:
        ok = False
    return ok, f"fenced={fenced}"


def chk_I2(t):
    s = _s(t)
    lines = [x for x in t.strip().splitlines() if x.strip()]
    n = len(re.findall(r"[\u4e00-\u9fff]", s))
    ok = len(lines) == 1 and 0 < n <= 20 and "热" not in s
    return ok, f"lines={len(lines)} han={n} re={'热' in s}"


def chk_W1(t):
    n = len(_s(t))
    topic = _any(t, "成本", "推理", "步", "投机", "扩散", "计算")
    return n <= 50 and topic, f"len={n} topic={topic}"


def chk_L1(t):
    return ("频谱分析仪" in t) and ("14.6" in t), ""


def chk_L2(t):
    s = _s(t)
    ok = _any(s, "G-04", "G04", "G—04", "G–04") and ("三坐标" in t) and ("26.5" in t) \
        and _any(s, "1楼", "一楼", "1层")
    return ok, ""


def chk_E_M1(t):
    ok = re.search(r"余数\D{0,8}2(?![\d])", t) is not None or _word(t[-40:], 2)
    return ok, ""


def chk_E_M2(t):
    return _word(t, 75), ""


def chk_E_M3(t):
    return _word(t, 79), ""


def chk_E_M4(t):
    return re.search(r"2\s*个?\s*小时", t) is not None, ""


def chk_E_M5(t):
    return _word(t, 58), ""


def chk_E_M6(t):
    return re.search(r"(?:^|[^0-9.])[-−–]\s*6(?![\d])", t) is not None, ""


def chk_E_M7(t):
    return re.search(r"(?<![\d.])7(?![\d])|七(?:个|块|部分|区域)", t) is not None, ""


def chk_E_M8(t):
    return _word(t, 1683), ""


def chk_E_C1(t):
    s = _s(t)
    return ("[0,2,4]" in s), ""


def chk_E_C2(t):
    return _word(t, 15), ""


def chk_E_C3(t):
    return _word(t, 120), ""


def chk_E_C4(t):
    return _word(t, 4), ""


def chk_E_C5(t):
    s = _s(t).replace('"', "'")
    return ("('a',1),('b',2)" in s), ""


def chk_E_C6(t):
    # 相关子查询写法（FROM employees e WHERE salary > (SELECT AVG(salary) ... dept_id = e.dept_id)）
    # 与窗口函数 / GROUP BY JOIN 写法都算对，不再强制要求 OVER / GROUP BY。
    u = _s(t).upper()
    ok = ("SELECT" in u) and ("AVG" in u) and ("DEPT_ID" in u) and ("SALARY" in u) \
        and (">" in u) and ("EMPLOYEES" in u)
    return ok, ""


def chk_E_C7(t):
    return "ababc" in t, ""


def chk_E_C8(t):
    ok = re.search(r"def\s+add\s*\([^)]*\)\s*:", t) is not None \
        and re.search(r"return\s+[A-Za-z_]\w*\s*\+\s*[A-Za-z_]\w*", t) is not None
    return ok, ""


def chk_E_K1(t):
    return ("100" in t) and _any(t, "°C", "℃", "摄氏度", "度"), ""


def chk_E_K2(t):
    return _word(t, 1914), ""


def chk_E_K3(t):
    return _any(t, "沃森", "Watson") and _any(t, "克里克", "Crick"), ""


def chk_E_K4(t):
    return _any(t, "1.5", "1.496", "1.49", "1.50", "149.6", "1496") and _any(t, "亿", "150", "149.6", "1496"), ""


def chk_E_L1(t):
    return _word(t, 12) or "十二" in t, ""


def chk_E_L2(t):
    s = _s(t)
    return ("鸡" in t and "兔" in t and "6" in s and "4" in s), ""


def chk_E_L3(t):
    return _any(t, "不能", "不一定", "无法", "不必然", "不可以", "未必"), ""


def chk_E_L4(t):
    return _word(t, 13), ""


CHECKS = {k[4:]: v for k, v in dict(globals()).items() if k.startswith("chk_")}


def score_record(rec):
    pid = rec["id"]
    fn = CHECKS.get(pid)
    if fn is None:
        return dict(id=pid, ok=False, note="no checker", content=rec.get("content", ""))
    content = rec.get("content", "") or ""
    if not content.strip():
        return dict(id=pid, ok=False, note="empty content (truncated/thinking only)",
                    finish=rec.get("finish"), content="")
    ok, note = fn(content)
    return dict(id=pid, ok=bool(ok), note=note, finish=rec.get("finish"),
                content=content, reasoning_len=len(rec.get("reasoning", "") or ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", nargs="+", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--show", action="store_true", help="print first 160 chars of each content")
    args = ap.parse_args()

    prompts = {p["id"]: p for p in json.load(open(PROMPTS, encoding="utf-8"))}
    recs = {}
    for path in args.jsonl:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                r = json.loads(line)
                recs[r["id"]] = r

    rows = []
    for pid, p in prompts.items():
        if pid not in recs:
            continue
        r = score_record(recs[pid])
        r.update(set=p.get("set"), category=p["category"])
        rows.append(r)

    for r in rows:
        mark = "PASS" if r["ok"] else "FAIL"
        extra = "" if r["ok"] else f"  [{r['note']}]"
        line = f"  [{mark}] {r['id']:6s} {r['category']:11s}{extra}"
        print(line)
        if args.show or not r["ok"]:
            c = _s(r["content"])[:150]
            print(f"          -> {c!r}")

    def summary(sel):
        rs = [r for r in rows if sel(r)]
        return dict(n=len(rs), passed=sum(1 for r in rs if r["ok"]),
                    ids=[r["id"] for r in rs if r["ok"]],
                    failed=[r["id"] for r in rs if not r["ok"]])

    summ = dict(
        total=summary(lambda r: True),
        by_set={s: summary(lambda r, s=s: r["set"] == s) for s in ("m17", "ext")},
        by_category={c: summary(lambda r, c=c: r["category"] == c)
                     for c in sorted({r["category"] for r in rows})},
    )
    print("\n== summary ==")
    for s, v in summ["by_set"].items():
        print(f"  set {s:4s}: {v['passed']}/{v['n']}   failed={v['failed']}")
    for c, v in summ["by_category"].items():
        print(f"  cat {c:11s}: {v['passed']}/{v['n']}")
    print(f"  TOTAL: {summ['total']['passed']}/{summ['total']['n']}")
    if args.out:
        json.dump(dict(summary=summ, rows=rows), open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
