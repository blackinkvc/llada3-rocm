"""M21.4: multi-turn prefix-cache TTFT check against a running 18080 server.

Sends three streaming chat requests and reports TTFT (time to first visible
delta), total time, prompt tokens and cached tokens for each:

  R1  long single-turn prompt (cold)
  R2  identical request again (expect full prefix reuse)
  R3  multi-turn: R1 prompt + assistant reply + follow-up user turn
      (expect reuse of the first two turns' prefix)

Usage: python probe/m21_prefix_ttft.py [--url http://127.0.0.1:18080/v1/chat/completions]
"""
import argparse
import json
import time
import urllib.request

LONG = (
    "人工智能正在改变我们工作和学习的方式。近年来，大语言模型在自然语言理解、代码生成、数学推理等任务上取得了显著进展。"
    "这些模型通常包含数百亿甚至上千亿参数，推理时需要大量的显存和内存带宽。为了在普通硬件上部署，工程师们发展出多种技术："
    "一是模型量化，例如把权重从十六位浮点数压缩到四位甚至更低；二是专家混合架构，通过稀疏激活使每个词元只经过少部分专家；"
    "三是缓存与复用技术，例如键值缓存、前缀缓存和提示词缓存，避免重复计算。与此同时，检索增强生成把外部知识库引入模型，"
    "使回答更加准确和及时。多模态模型还能够理解图像、音频和视频，进一步拓宽了应用范围。然而，模型的广泛应用也带来了"
    "能耗、隐私和版权等方面的担忧。如何在提升能力的同时控制成本、保证安全，是产业界和学术界共同面对的问题。"
    "请简要总结上面这段话的三到五个要点，用中文回答。"
)


def stream_request(url, payload, timeout=600):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    text = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                c = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if c:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text.append(c)
    return dict(ttft=ttft, total=time.perf_counter() - t0, usage=usage,
                text="".join(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    base = dict(model="llada3-air", temperature=0, top_p=1.0, top_k=0,
                max_tokens=args.max_tokens, stream=True)
    out = []
    r1 = stream_request(args.url, dict(base, messages=[{"role": "user", "content": LONG}]))
    out.append(("R1 cold", r1))
    reply = (r1["text"] or "").strip()[:120] or "好的。"
    r2 = stream_request(args.url, dict(base, messages=[{"role": "user", "content": LONG}]))
    out.append(("R2 same prompt", r2))
    msgs3 = [{"role": "user", "content": LONG},
             {"role": "assistant", "content": reply},
             {"role": "user", "content": "请用一句话说明上面讨论的核心问题。"}]
    r3 = stream_request(args.url, dict(base, messages=msgs3))
    out.append(("R3 multi-turn", r3))
    recs = []
    for tag, r in out:
        u = r["usage"] or {}
        pt = u.get("prompt_tokens")
        ct = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        print(f"{tag:<16} ttft {1000 * (r['ttft'] or 0):7.0f} ms  total {1000 * r['total']:7.0f} ms  "
              f"prompt_tokens {pt}  cached {ct}", flush=True)
        recs.append(dict(tag=tag, ttft_ms=round(1000 * (r["ttft"] or 0), 1),
                         total_ms=round(1000 * r["total"], 1), prompt_tokens=pt,
                         cached_tokens=ct))
    if args.json:
        json.dump(recs, open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
