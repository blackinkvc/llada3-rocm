"""M3a: real-weight streaming forward (shard 1 -> layers 0..2) vs eager reference.

- streaming runtime: router-first, layer weights loaded on demand & released to
  meta right after each layer; only the 8 routed experts / token / layer are read.
- reference: same official modules, all tensors of layers 0..2 (incl. all 512
  experts of layer 2) materialised on GPU, official forward code untouched.

Compares prefill + greedy decode logits.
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


def compare_logits(a_list, b_list):
    worst_abs = 0.0
    worst_rel = 0.0
    top1_ok = 0
    top1_tot = 0
    for sa, sb in zip(a_list, b_list):
        assert sa.shape == sb.shape, (sa.shape, sb.shape)
        sa = sa.reshape(-1, sa.shape[-1]).float()
        sb = sb.reshape(-1, sb.shape[-1]).float()
        diff = (sa - sb).abs()
        worst_abs = max(worst_abs, float(diff.max()))
        worst_rel = max(worst_rel, float((diff / sb.abs().clamp(min=1e-3)).max()))
        top1_ok += int((sa.argmax(-1) == sb.argmax(-1)).sum())
        top1_tot += sa.shape[0]
    return worst_abs, worst_rel, top1_ok, top1_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--capacity", type=int, default=32)
    ap.add_argument("--new", type=int, default=3)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--skip-ref", action="store_true")
    args = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    ids = tok.encode(args.prompt).ids
    print(f"prompt: {args.prompt!r} -> {len(ids)} tokens {ids}", flush=True)

    # ---------------- streaming ----------------
    t0 = time.time()
    rt = StreamingLLaDA3(
        layer_limit=args.layers,
        expert_cache=args.capacity,
        release_after_layer=True,
        patch_moe=True,
    )
    print(f"[init streaming] {time.time() - t0:.2f}s layers={rt.num_layers} "
          f"experts_in_layer2={len(rt.sw.experts_of_layer(2))}", flush=True)

    t0 = time.time()
    out_ids, s_logits, cache = greedy_generate(rt, ids, args.new, verbose=True)
    t_stream = time.time() - t0
    print(f"[stream] {t_stream:.2f}s  gen={out_ids[len(ids):]}  text={tok.decode(out_ids[len(ids):])!r}")
    print("[stream stats]", rt.stats.snapshot(), flush=True)

    if args.skip_ref:
        return

    # ---------------- eager reference ----------------
    del rt, cache
    torch.cuda.empty_cache()

    t0 = time.time()
    ref = StreamingLLaDA3(
        layer_limit=args.layers,
        expert_cache=512,
        release_after_layer=False,
        patch_moe=False,
        install_hooks=False,
    )
    ref.materialize_all()
    print(f"[init ref] {time.time() - t0:.2f}s, gpu={torch.cuda.memory_allocated() / 1e9:.2f}GB", flush=True)

    t0 = time.time()
    r_out, r_logits, _ = greedy_generate(ref, ids, args.new, verbose=False)
    print(f"[ref] {time.time() - t0:.2f}s gen={r_out[len(ids):]} "
          f"text={tok.decode(r_out[len(ids):])!r}", flush=True)

    absmax, relmax, ok, tot = compare_logits(s_logits, r_logits)
    print(f"[compare] max_abs_logit_diff={absmax:.4g} max_rel={relmax:.4g} "
          f"top1_agree={ok}/{tot} tokens_same={out_ids == r_out}")


if __name__ == "__main__":
    main()
