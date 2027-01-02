"""LLaDA3 quality eval driver (M20.3): HTTP to a running 18080 server.

Same wire format as the M17 eval (``_eval/run_eval.py``): one record per line in
JSONL, fields id/set/category/prompt/ref/content/reasoning/finish/usage/elapsed_s.

Usage:
  python tests/eval/run_eval.py --out C:/LLaDA3-ROCm/logs/_m20_qa_asym.jsonl
  python tests/eval/run_eval.py --set m17 --only K1,M2 --temp 0 --max-tokens 768
Resumes automatically (ids already in --out are skipped).
"""
import argparse
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "prompts.json")


def post(url, payload, timeout):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", choices=["m17", "ext", "all"], default="all")
    ap.add_argument("--only", default="")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()

    prompts = json.load(open(PROMPTS, encoding="utf-8"))
    if args.set != "all":
        prompts = [p for p in prompts if p["set"] == args.set]
    if args.only:
        want = [x.strip() for x in args.only.split(",") if x.strip()]
        prompts = [p for p in prompts if p["id"] in want]
        prompts.sort(key=lambda p: want.index(p["id"]))

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass

    for p in prompts:
        if p["id"] in done:
            print(f"[skip] {p['id']}", flush=True)
            continue
        payload = {
            "model": "llada3-air",
            "messages": [{"role": "user", "content": p["prompt"]}],
            "temperature": args.temp, "top_p": args.top_p, "top_k": args.top_k,
            "seed": args.seed, "max_tokens": args.max_tokens, "stream": False,
        }
        ok = False
        for attempt in range(args.retries + 1):
            try:
                body, dt = post(args.url, payload, args.timeout)
                ch = body["choices"][0]
                m = ch.get("message") or {}
                rec = dict(
                    id=p["id"], set=p["set"], category=p["category"], prompt=p["prompt"],
                    ref=p["ref"], content=m.get("content") or "",
                    reasoning=m.get("reasoning_content") or "",
                    finish=ch.get("finish_reason"), usage=body.get("usage") or {},
                    elapsed_s=round(dt, 2),
                )
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"[ok] {p['id']:6s} {p['category']:11s} {dt:6.1f}s "
                      f"think={len(rec['reasoning'])} content={len(rec['content'])} "
                      f"finish={rec['finish']}", flush=True)
                ok = True
                break
            except Exception as e:  # noqa: BLE001
                print(f"[err] {p['id']} attempt {attempt+1}: {type(e).__name__}: {e}", flush=True)
                time.sleep(3)
        if not ok:
            print(f"[fail] {p['id']} skipped", flush=True)


if __name__ == "__main__":
    main()
