"""M4: compare W4 g32 experts (q4 layer files) vs BF16 experts in the streaming runtime.

Both runs use the same official module tree, same prompt, same greedy decode;
only the source of the routed-expert weights differs:

  BF16 run: shards weights/hf_bf16 (11.8 MB / expert)
  Q4   run: C:/LLaDA3-ROCm/q4/layer_XX.q4 (3.32 MB / expert, dequantised on GPU)

Reports logits diff, top-1 agreement, generated tokens, wall time and disk reads.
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
    greedy_generate,
)


def compare(a_list, b_list):
    """Compare only logits computed from the same token prefix.

    greedy_generate records logits of prefill then one entry per decode step; once
    the two runs pick different next tokens, later entries see different inputs
    and are not comparable -> stop there.
    """
    worst_abs = 0.0
    kl_sum = 0.0
    top1_ok = 0
    tot = 0
    steps = 0
    for i, (sa, sb) in enumerate(zip(a_list, b_list)):
        sa = sa.reshape(-1, sa.shape[-1]).float()
        sb = sb.reshape(-1, sb.shape[-1]).float()
        assert sa.shape == sb.shape
        worst_abs = max(worst_abs, float((sa - sb).abs().max()))
        p = torch.softmax(sa, dim=-1)
        q = torch.softmax(sb, dim=-1)
        kl = (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(-1).mean()
        kl_sum += float(kl) * sa.shape[0]
        top1_ok += int((sa.argmax(-1) == sb.argmax(-1)).sum())
        tot += sa.shape[0]
        steps += 1
        if i == len(a_list) - 1:
            break
        if int(sa[-1].argmax()) != int(sb[-1].argmax()):
            break  # next decode step would see a different input token
    return worst_abs, kl_sum / max(tot, 1), top1_ok, tot, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=11)
    ap.add_argument("--capacity", type=int, default=32)
    ap.add_argument("--new", type=int, default=3)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--q4-dir", default=r"C:/LLaDA3-ROCm/q4")
    args = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    ids = tok.encode(args.prompt).ids
    print(f"prompt: {args.prompt!r} -> {len(ids)} tokens", flush=True)

    # ---------- BF16 ----------
    t0 = time.time()
    rt = StreamingLLaDA3(layer_limit=args.layers, expert_cache=args.capacity,
                         release_after_layer=True, patch_moe=True)
    ids_bf16, logits_bf16, _ = greedy_generate(rt, ids, args.new, verbose=False)
    t_bf16 = time.time() - t0
    stats_bf16 = rt.stats.snapshot()
    print(f"[bf16] {t_bf16:.2f}s gen={ids_bf16[len(ids):]} "
          f"text={tok.decode(ids_bf16[len(ids):])!r} read={stats_bf16['gb_read']}GB", flush=True)

    # ---------- W4 g32 ----------
    del rt
    torch.cuda.empty_cache()
    t0 = time.time()
    rt = StreamingLLaDA3(layer_limit=args.layers, expert_cache=args.capacity,
                         release_after_layer=True, patch_moe=True, q4_dir=args.q4_dir)
    ids_q4, logits_q4, _ = greedy_generate(rt, ids, args.new, verbose=False)
    t_q4 = time.time() - t0
    stats_q4 = rt.stats.snapshot()
    print(f"[q4]   {t_q4:.2f}s gen={ids_q4[len(ids):]} "
          f"text={tok.decode(ids_q4[len(ids):])!r} read={stats_q4['gb_read']}GB "
          f"expert_reads={stats_q4['expert_reads']}", flush=True)

    absmax, kl, ok, tot, steps = compare(logits_bf16, logits_q4)
    print(f"[compare] common_prefix_steps={steps}  logits max_abs_diff={absmax:.4g}  "
          f"mean_KL={kl:.5f}  top1_agree={ok}/{tot}  "
          f"tokens_same={ids_bf16 == ids_q4}  speedup={t_bf16 / max(t_q4, 1e-6):.2f}x", flush=True)


if __name__ == "__main__":
    main()
