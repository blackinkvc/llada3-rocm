"""M8: prefix-cache reuse benchmark -- multi-turn TTFT with/without cache.

Runs a 3-turn chat conversation through ``ChatEngine`` (greedy, thinking off)
twice: once with the M8 prefix state cache enabled and once with it disabled
(full prefill every turn), and reports prompt tokens, cached tokens, TTFT and
wall time per turn.

Usage:
  python probe/m8_prefix_bench.py --layers 42 --per-layer 208 --new 32
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.prefix_cache import PrefixCache  # noqa: E402
from llada3_rocm.server import (  # noqa: E402
    DEFAULT_META_DIR, ChatEngine, build_runtime,
)


def run_turn(engine, messages, max_tokens, temperature=0.0, top_k=0):
    """Stream one turn; returns (text, ttft_s, total_s, finish_event)."""
    t0 = time.time()
    first = None
    parts = []
    fin = None
    for ev in engine.stream_chat(messages, max_tokens=max_tokens,
                                 temperature=temperature, top_k=top_k):
        if ev["type"] == "delta":
            if first is None and (ev.get("content") or ev.get("reasoning")):
                first = time.time() - t0
            parts.append(ev.get("content") or "")
        elif ev["type"] == "finish":
            fin = ev
    total = time.time() - t0
    return "".join(parts), first, total, fin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=42)
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--prefix-entries", type=int, default=4)
    ap.add_argument("--prefix-min", type=int, default=32)
    ap.add_argument("--prefix-max-mb", type=int, default=1200)
    ap.add_argument("--meta", default=DEFAULT_META_DIR)
    args = ap.parse_args()

    rt = build_runtime(args.layers, args.per_layer, meta_dir=args.meta)
    pc = PrefixCache(max_entries=args.prefix_entries, min_prefix=args.prefix_min,
                     max_bytes=args.prefix_max_mb * 1_000_000, enabled=True)
    eng_cached = ChatEngine(rt, meta_dir=args.meta, engine="ar", prefix_cache=pc)
    eng_cold = ChatEngine(rt, meta_dir=args.meta, engine="ar",
                          prefix_cache=PrefixCache(enabled=False))

    qs = [
        "请用三句话介绍法国首都巴黎的地理位置、人口规模和著名地标。",
        "它的人口大约有多少？",
        "请把前两轮的回答压缩成一句话。",
    ]
    history = []
    print(f"[m8] layers={args.layers} per_layer={args.per_layer} max_new={args.new} "
          f"prefix_entries={args.prefix_entries} min={args.prefix_min}", flush=True)
    for ti, q in enumerate(qs):
        msgs = history + [{"role": "user", "content": q}]
        text, ttft, total, fin = run_turn(eng_cached, msgs, args.new)
        info = pc.info()
        print(f"[cached turn{ti}] prompt={fin['prompt_tokens']} cached={fin['cached_tokens']} "
              f"out={fin['completion_tokens']} ttft={ttft:.3f}s total={total:.2f}s "
              f"entries={info['entries']} snapshot_mb={info['bytes_mb']}", flush=True)
        print(f"    reply: {text[:60]!r}", flush=True)
        ctext, cttft, ctotal, cfin = run_turn(eng_cold, msgs, args.new)
        print(f"[cold   turn{ti}] prompt={cfin['prompt_tokens']} out={cfin['completion_tokens']} "
              f"ttft={cttft:.3f}s total={ctotal:.2f}s same_reply={ctext == text}", flush=True)
        if ctext != text:
            print(f"    cold reply: {ctext[:60]!r}", flush=True)
        history = msgs + [{"role": "assistant", "content": text}]
    print(f"[m8] prefix_cache={pc.info()}", flush=True)
    print(f"[m8] stats={rt.stats.snapshot()}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
