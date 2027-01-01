"""M5 correctness evidence: W4-resident (production path) vs official BF16 stream.

Both models are fed the *same* token sequence (prompt + W4-generated greedy
continuation, teacher forcing) so every position is comparable even after the
greedy choices diverge. Reports per-position top-1 agreement, KL and max abs
logit diff. BF16 uses the official weights from the E: shards (slow, ~10s/token).

Usage:
    python probe/m5_vs_bf16.py --new 12 --out C:/LLaDA3-ROCm/m5_vs_bf16.json
"""
import argparse
import json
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

Q4 = r"C:/LLaDA3-ROCm/q4"


def last_logits(rt, cache, ids):
    h, cache = rt.forward_step(ids, cache)
    return rt.logits(h)[0, -1].float(), cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=int, default=12)
    ap.add_argument("--per-layer", type=int, default=64)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--out", default=r"C:/LLaDA3-ROCm/m5_vs_bf16.json")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    ids = tok.encode(args.prompt).ids

    # ---------- W4 resident (production M5 config) ----------
    t0 = time.time()
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=args.per_layer,
                         expert_cache=args.per_layer * 40, resident_layers=True,
                         release_after_layer=False)
    cache = TrackedCache()
    lg, cache = last_logits(rt, cache, torch.tensor([ids], dtype=torch.long))
    w4_logits = [lg.cpu()]
    gen = [int(lg.argmax())]
    for i in range(1, args.new):
        lg, cache = last_logits(rt, cache, torch.tensor([[gen[-1]]], dtype=torch.long))
        w4_logits.append(lg.cpu())
        gen.append(int(lg.argmax()))
    t_w4 = time.time() - t0
    del rt
    torch.cuda.empty_cache()
    print(f"[w4] {t_w4:.1f}s gen={gen} text={tok.decode(gen)!r}", flush=True)

    # ---------- official BF16 streaming, teacher-forced on the same tokens ----------
    t0 = time.time()
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=None, expert_cache=64,
                         release_after_layer=True, patch_moe=True)
    cache = TrackedCache()
    lg, cache = last_logits(rt, cache, torch.tensor([ids], dtype=torch.long))
    bf16_logits = [lg.cpu()]
    print(f"[bf16] prefill {time.time()-t0:.1f}s read={rt.stats.bytes_read/1e9:.1f}GB", flush=True)
    for i, t in enumerate(gen[:-1]):
        t1 = time.time()
        lg, cache = last_logits(rt, cache, torch.tensor([[t]], dtype=torch.long))
        bf16_logits.append(lg.cpu())
        print(f"[bf16] pos {i+1}/{args.new-1} tok={t} {time.time()-t1:.1f}s "
              f"read={rt.stats.bytes_read/1e9:.1f}GB", flush=True)
    t_bf16 = time.time() - t0
    print(f"[bf16] total {t_bf16:.1f}s read={rt.stats.bytes_read/1e9:.1f}GB", flush=True)

    # ---------- compare ----------
    rows = []
    for i, (a, b) in enumerate(zip(w4_logits, bf16_logits)):
        pa = torch.softmax(a, dim=-1)
        pb = torch.softmax(b, dim=-1)
        kl = float((pa * (pa.clamp_min(1e-12).log() - pb.clamp_min(1e-12).log())).sum())
        ta, tb = int(a.argmax()), int(b.argmax())
        md = float((a - b).abs().max())
        rows.append({"pos": i, "w4_tok": ta, "bf16_tok": tb, "agree": ta == tb,
                     "kl": round(kl, 5), "max_abs_logit_diff": round(md, 4),
                     "bf16_top1_is_gen": tb == gen[i]})
        print(f"  pos {i:2d}: w4={ta:6d} bf16={tb:6d} {'agree' if ta==tb else 'DIFF ':5s} "
              f"KL={kl:.4f} max|dlogit|={md:.3f}", flush=True)
    n_ok = sum(r["agree"] for r in rows)
    n_bf_ok = sum(r["bf16_top1_is_gen"] for r in rows)
    mean_kl = sum(r["kl"] for r in rows) / len(rows)
    print(f"[summary] top1 agree {n_ok}/{len(rows)} ({n_ok/len(rows)*100:.0f}%), "
          f"mean KL={mean_kl:.4f}, bf16 greedy-stays-in-sync {n_bf_ok}/{len(rows)}, "
          f"tokens_same={gen == [r['bf16_tok'] for r in rows]}")
    print(f"[text] w4={tok.decode(gen)!r}")
    print(f"[text] bf16={tok.decode([r['bf16_tok'] for r in rows])!r}")

    rep = {"prompt_ids": ids, "gen_ids": gen, "w4_s": round(t_w4, 1),
           "bf16_s": round(t_bf16, 1), "positions": rows,
           "top1_agree": n_ok, "positions_n": len(rows), "mean_kl": round(mean_kl, 5),
           "tokens_same": gen == [r["bf16_tok"] for r in rows]}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
