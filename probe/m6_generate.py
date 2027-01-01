"""M6 self-speculative decoding: full 42-layer trial.

Usage:
  # greedy self-spec, 48 new tokens, best steady config (warmup rounds uncounted)
  python probe/m6_generate.py --new 48 --width 8 --warmup 2
  # same + warmed AR greedy baseline and token-for-token comparison
  python probe/m6_generate.py --new 48 --width 8 --warmup 2 --ar 48 --ar-warm 8
  # stochastic sampling (rejection sampling)
  python probe/m6_generate.py --new 32 --width 8 --warmup 2 --sample --temp 1.0 --seed 0
  # optional draft-MoE expert cap (default: no cap; cap hurts the arena hit rate)
  python probe/m6_generate.py --new 48 --width 8 --cap 16 --warmup 2
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import (  # noqa: E402
    StreamingLLaDA3, TrackedCache, DEFAULT_META_DIR,
)
from llada3_rocm import selfspec as ss  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
SHARD = r"E:/LLaDA3-ROCm/weights/hf_bf16"
PROMPT_TEXT = "The capital of France is"
PROMPT_IDS = [678, 7706, 300, 11406, 341]  # default prompt


def build(layers, per_layer, meta):
    t0 = time.time()
    rt = StreamingLLaDA3(shard_dir=SHARD, layer_limit=layers, q4_dir=Q4,
                         per_layer_cache=per_layer, expert_cache=64,
                         resident_layers=True, packed_arena=True)
    torch.cuda.synchronize()
    init_s = time.time() - t0
    alloc = torch.cuda.memory_allocated() / 1e9
    print(f"[init] {init_s:.2f}s layers={rt.num_layers} per_layer={per_layer} "
          f"gpu_alloc={alloc:.2f}GB", flush=True)
    return rt


def decode(ids):
    try:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
        return tk.decode(ids)
    except Exception as e:  # pragma: no cover
        return f"<decode failed: {e}>"


@torch.inference_mode()
def run_ar(rt, prompt, new_tokens, greedy=True, temperature=1.0, seed=0, quiet=False):
    t0 = time.time()
    cache = TrackedCache()
    rt.forward_step(torch.tensor([prompt[:-1]]), cache)
    pending = prompt[-1]
    gen_torch = torch.Generator(device="cpu")
    gen_torch.manual_seed(seed)
    emitted = []
    step_ms = []
    for _ in range(new_tokens):
        t1 = time.time()
        h, cache = rt.forward_step(torch.tensor([[pending]]), cache)
        lg = rt.logits(h).float()[0, 0]
        if greedy:
            nxt = int(lg.argmax())
        else:
            p = torch.softmax(lg / temperature, dim=-1).cpu()
            nxt = int(torch.multinomial(p, 1, generator=gen_torch))
        torch.cuda.synchronize()
        step_ms.append((time.time() - t1) * 1000)
        emitted.append(nxt)
        pending = nxt
    total_s = time.time() - t0
    st = rt.stats.snapshot()
    if not quiet:
        print(f"[ar] {new_tokens} tok in {total_s:.2f}s = {new_tokens/total_s:.2f} tok/s "
              f"(avg {sum(step_ms)/len(step_ms):.1f} ms/tok, min {min(step_ms):.1f}) "
              f"hit={st['hit_rate']} gb_read={st['gb_read']} gpu_peak={st['gpu_peak_gb']}GB",
              flush=True)
    return emitted


@torch.inference_mode()
def run_selfspec(rt, prompt, new_tokens, width, cap, greedy, temperature, seed, warmup=0):
    cache = TrackedCache()
    rt.forward_step(torch.tensor([prompt[:-1]]), cache)
    pending = prompt[-1]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    pre = []
    for w in range(warmup):
        ph = ss.preview_forward(rt, cache, pending, width=width, cap=cap)
        d_ids, q = ss.draft_from_preview(rt, ph, greedy=greedy, temperature=temperature, generator=gen)
        inp = torch.cat([torch.tensor([[pending]], dtype=torch.long, device=d_ids.device),
                         d_ids.view(1, -1)], dim=1)
        vh, state = ss.verify_forward(rt, cache, inp, width=width)
        vlog = rt.logits(vh).float()[0]
        a, seq = ss.accept_verify(vlog, d_ids, q, greedy=greedy, temperature=temperature, generator=gen)
        ss.commit_verify(cache, state, 1 + a)
        pending = int(seq[-1])
        pre.extend(int(t) for t in seq)
        print(f"  [warmup {w}] a={a} emitted={seq}", flush=True)
    torch.cuda.synchronize()
    rt.stats = type(rt.stats)()
    t0 = time.time()
    emitted = list(pre)
    rounds = []
    t_preview = t_verify = 0.0
    gen_count = 0
    while gen_count < new_tokens:
        t1 = time.time()
        ph = ss.preview_forward(rt, cache, pending, width=width, cap=cap)
        d_ids, q = ss.draft_from_preview(rt, ph, greedy=greedy, temperature=temperature, generator=gen)
        torch.cuda.synchronize()
        t2 = time.time()
        inp = torch.cat([torch.tensor([[pending]], dtype=torch.long, device=d_ids.device),
                         d_ids.view(1, -1)], dim=1)
        vh, state = ss.verify_forward(rt, cache, inp, width=width)
        vlog = rt.logits(vh).float()[0]
        a, seq = ss.accept_verify(vlog, d_ids, q, greedy=greedy, temperature=temperature, generator=gen)
        ss.commit_verify(cache, state, 1 + a)
        torch.cuda.synchronize()
        t3 = time.time()
        t_preview += t2 - t1
        t_verify += t3 - t2
        emitted.extend(int(t) for t in seq)
        gen_count += len(seq)
        pending = int(seq[-1])
        rounds.append(int(a))
        print(f"  rd{len(rounds)-1:2d} a={a:2d} "
              f"emit={seq[:4]}{'...' if len(seq)>4 else ''} "
              f"prev={1000*(t2-t1):.0f}ms ver={1000*(t3-t2):.0f}ms gen_out={gen_count}",
              flush=True)
    total_s = time.time() - t0
    passes = 2 * len(rounds)
    full_emitted = sum(r + 1 for r in rounds)
    stats = rt.stats.snapshot()
    print(f"[selfspec] {new_tokens} tok in {total_s:.2f}s = {new_tokens/total_s:.2f} tok/s  "
          f"rounds={len(rounds)} passes={passes} mean_a={sum(rounds)/len(rounds):.2f} "
          f"tpf={full_emitted/passes:.2f}  preview={t_preview:.1f}s verify={t_verify:.1f}s",
          flush=True)
    print(f"[selfspec] accepts={rounds}", flush=True)
    print(f"[selfspec] hit={stats['hit_rate']} gb_read={stats['gb_read']} "
          f"expert_gb={stats['expert_gb']} gpu_peak={stats['gpu_peak_gb']}GB", flush=True)
    return emitted, rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=int, default=16)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--cap", type=int, default=None,
                    help="cap distinct draft-MoE experts per layer (default: no cap; "
                         "cap lowers the arena hit rate and is slower on 208-slot arena)")
    ap.add_argument("--cap-none", action="store_true", help="force no cap (default)")
    ap.add_argument("--layers", type=int, default=42)
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--meta", default=DEFAULT_META_DIR)
    ap.add_argument("--prompt", default="678,7706,300,11406,341")
    ap.add_argument("--warmup", type=int, default=0, help="uncounted warmup rounds (JIT + arena)")
    ap.add_argument("--ar", type=int, default=0, help="also run AR baseline for this many tokens")
    ap.add_argument("--ar-warm", type=int, default=0, help="uncounted AR warmup tokens")
    ap.add_argument("--sample", action="store_true", help="stochastic sampling instead of greedy")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    prompt_ids = [int(x) for x in args.prompt.split(",")]
    cap = None if (args.cap is None or args.cap_none) else args.cap
    greedy = not args.sample
    rt = build(args.layers, args.per_layer, args.meta)
    rt.prefill_chunk = 32
    ss_out = None
    if args.ar:
        if args.ar_warm:
            run_ar(rt, prompt_ids, args.ar_warm, greedy=greedy,
                   temperature=args.temp, seed=args.seed, quiet=True)
        ar_out = run_ar(rt, prompt_ids, args.ar, greedy=greedy,
                        temperature=args.temp, seed=args.seed)
        print("[ar] text:", repr(decode(ar_out)), flush=True)
    ss_out, rounds = run_selfspec(rt, prompt_ids, args.new, args.width, cap, greedy,
                                  args.temp, args.seed, warmup=args.warmup)
    print("[ss] text:", repr(decode(ss_out)), flush=True)
    print("[ss] ids:", ss_out, flush=True)
    if args.ar:
        m = min(len(ar_out), len(ss_out))
        eq = sum(1 for i in range(m) if ar_out[i] == ss_out[i])
        first_diff = next((i for i in range(m) if ar_out[i] != ss_out[i]), None)
        print(f"[cmp] AR vs selfspec (first {m} gen tokens): exact {eq}/{m}, "
              f"first_diff={first_diff}", flush=True)


if __name__ == "__main__":
    main()
