"""M5: resident non-expert + per-layer-quota W4 expert arena, full 42 layers on GPU.

Measures prefill / per-token decode latency, expert cache hit-rate and disk reads.

Usage:
    python probe/m5_resident.py --per-layer 56 --new 20
    python probe/m5_resident.py --per-layer 56 --new 1 --stream   # old streaming path for A/B
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import (  # noqa: E402
    DEFAULT_META_DIR,
    StreamingLLaDA3,
    TrackedCache,
)

DEFAULT_Q4 = r"C:/LLaDA3-ROCm/q4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=42)
    ap.add_argument("--arena", choices=["packed", "bf16"], default="packed")
    ap.add_argument("--per-layer", type=int, default=208,
                    help="expert slots per MoE layer (arena = 40 * per_layer * 11.8MB)")
    ap.add_argument("--new", type=int, default=20)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--q4", default=DEFAULT_Q4)
    ap.add_argument("--q4-disable", action="store_true", help="use BF16 experts from E: shards instead of W4")
    ap.add_argument("--stream", action="store_true", help="old streaming path (per-forward reload) for A/B")
    ap.add_argument("--eager", action="store_true", help="load every expert of every layer (needs lots of RAM)")
    ap.add_argument("--no-prebuild-graphs", action="store_true",
                    help="capture per-layer expert graphs lazily inside step 1")
    args = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    ids = tok.encode(args.prompt).ids
    print(f"prompt: {args.prompt!r} -> {len(ids)} tokens {ids}", flush=True)

    q4_dir = None if args.q4_disable else args.q4
    t0 = time.time()
    if args.stream:
        rt = StreamingLLaDA3(layer_limit=args.layers, expert_cache=args.per_layer * 40,
                             release_after_layer=True, q4_dir=q4_dir)
    else:
        rt = StreamingLLaDA3(layer_limit=args.layers, q4_dir=q4_dir,
                             per_layer_cache=None if args.eager else args.per_layer,
                             expert_cache=args.per_layer * 40,
                             resident_layers=True,
                             release_after_layer=False,
                             packed_arena=(args.arena == "packed"))
    init_s = time.time() - t0
    alloc = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[init] {init_s:.2f}s layers={rt.num_layers} mode={'stream' if args.stream else 'resident'} "
          f"q4={'off' if q4_dir is None else 'on'} per_layer={args.per_layer}", flush=True)
    print(f"[init] gpu allocated={alloc:.2f}GB", flush=True)
    if not args.stream and not args.no_prebuild_graphs:
        torch.cuda.synchronize()
        tw = time.time()
        ncap = rt.prebuild_expert_graphs()
        print(f"[warm] prebuilt {ncap} expert graphs in {time.time()-tw:.2f}s", flush=True)

    cache = TrackedCache()
    inp = torch.tensor([ids], dtype=torch.long)
    torch.cuda.synchronize()
    t0 = time.time()
    hidden, cache = rt.forward_step(inp, cache)
    logits = rt.logits(hidden)
    torch.cuda.synchronize()
    t_prefill = time.time() - t0
    s = rt.stats
    print(f"[prefill {len(ids)} tok] {t_prefill:.2f}s  "
          f"gb_read={s.bytes_read/1e9:.2f} expert_gb={s.expert_bytes/1e9:.2f} "
          f"hits={s.expert_hits} misses={s.expert_misses} "
          f"gpu={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    out_ids = list(ids)
    last = logits[0, -1].float()
    step_times = []
    for step in range(args.new):
        nxt = int(torch.argmax(last))
        out_ids.append(nxt)
        if step == args.new - 1:
            break
        h0, m0, b0 = s.expert_hits, s.expert_misses, s.expert_bytes
        torch.cuda.synchronize()
        t0 = time.time()
        hidden, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        last = rt.logits(hidden)[0, -1].float()
        torch.cuda.synchronize()
        dt = time.time() - t0
        step_times.append(dt)
        print(f"  step {step+1:2d}: tok={nxt:6d} {dt*1000:7.1f} ms  "
              f"hits+{s.expert_hits-h0} miss+{s.expert_misses-m0} "
              f"read {(s.expert_bytes-b0)/1e6:6.1f} MB", flush=True)

    text = tok.decode(out_ids[len(ids):])
    print(f"[gen] {out_ids[len(ids):]}  text={text!r}", flush=True)
    if step_times:
        avg = sum(step_times) / len(step_times)
        print(f"[decode] avg {avg*1000:.1f} ms/token = {1/avg:.2f} tok/s  "
              f"(min {min(step_times)*1000:.1f} max {max(step_times)*1000:.1f} ms)", flush=True)
    print("[stats]", rt.stats.snapshot(), flush=True)


if __name__ == "__main__":
    main()
