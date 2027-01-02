"""M22.1 equivalence probe: dump decode logits (prefill last + N greedy steps) and
compare the int8-row non-expert MLP path (default) against bf16 (LLADA3_NO_NONEXPERT_W8=1).

Run twice in fresh processes, then pass both .npz files to --compare:
  python probe/m22_nonexpert_equiv.py --out C:/LLaDA3-ROCm/logs/_m22_logits_on.npz
  (LLADA3_NO_NONEXPERT_W8=1) python probe/m22_nonexpert_equiv.py --out ..._off.npz
  python probe/m22_nonexpert_equiv.py --compare a.npz b.npz
"""
import argparse
import os
import sys

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache, _W8Linear  # noqa: E402

Q4 = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")
PROMPT = [678, 7706, 300, 11406, 341]  # "The capital of France is"


def micro_check(rt):
    """Each installed _W8Linear: fast GEMV vs dequantised-bf16 F.linear on its own x."""
    dev = rt.device
    out = {}
    targets = []
    for li in (0, 1):
        targets.append((f"dense.L{li}", rt.layers[li].mlp))
    for li in (2, 20, 41):
        targets.append((f"shared.L{li}", rt.layers[li].mlp.shared_experts))
    g = torch.Generator(device=dev).manual_seed(0)
    for tag, mlp in targets:
        for name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, name)
            if not isinstance(mod, _W8Linear):
                continue
            x = torch.randn((1, 1, mod.in_features), dtype=torch.bfloat16, device=dev, generator=g)
            with torch.inference_mode():
                fast = mod(x)
                w = (mod.w8.float() * mod.scale[:, None]).to(torch.bfloat16)
                ref = torch.nn.functional.linear(x, w, None)
            d = (fast.float() - ref.float()).abs()
            out[f"{tag}.{name}"] = {
                "max_abs": float(d.max()), "mean_abs": float(d.mean()),
                "rel_max": float(d.max() / (ref.float().abs().max() + 1e-6)),
                "n_diff": int((d > 0).sum()),
            }
    return out


@torch.inference_mode()
def dump(args):
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=args.q4, per_layer_cache=args.per_layer,
                         expert_cache=args.per_layer * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([PROMPT]), cache)
    logits = [rt.logits(h).float()[0, -1].cpu().numpy()]
    toks = []
    for _ in range(args.steps):
        nxt = int(np.argmax(logits[-1]))
        toks.append(nxt)
        h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
        logits.append(rt.logits(h).float()[0, -1].cpu().numpy())
    micro = micro_check(rt) if rt.rc.nonexpert_w8 else {}
    np.savez(args.out, logits=np.stack(logits), toks=np.array(toks),
             micro=np.array(str(micro)), kwargs=str({"rc": rt.rc.as_dict()}))
    print("TOKS", toks)
    if micro:
        for k, v in micro.items():
            print(f"micro {k:24s} max_abs={v['max_abs']:.5f} rel={v['rel_max']:.5f} "
                  f"n_diff={v['n_diff']}")
    print(f"[saved] {args.out}")


def compare(p1, p2):
    a, b = np.load(p1, allow_pickle=True), np.load(p2, allow_pickle=True)
    la, lb = a["logits"], b["logits"]
    d = np.abs(la - lb)
    print("steps", la.shape[0], "toks_equal", bool(np.array_equal(a["toks"], b["toks"])))
    print("argmax_equal", bool(np.array_equal(la.argmax(-1), lb.argmax(-1))))
    print("top1_maxdiff_per_step", np.round(d[np.arange(d.shape[0]), la.argmax(-1)], 5).tolist())
    print("max_abs_diff_per_step", np.round(d.max(-1), 4).tolist())
    print("overall max_abs_diff", float(d.max()), "mean_abs_diff", float(d.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4", default=Q4)
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", default=r"C:/LLaDA3-ROCm/logs/_m22_logits.npz")
    ap.add_argument("--compare", nargs=2, default=None)
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        dump(args)


if __name__ == "__main__":
    main()
