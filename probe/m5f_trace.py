"""Stage-2 GPU timeline trace per layer (CUDA events, no profiler).

Records an event at every layer entry/exit and around each MoE block for one
steady decode step, then reports where the GPU time actually goes:
  layer_span = attention + norms + residual + gate + MoE + shared
  moe_span   = gate + topk sync wait + expert unpack/MLP + shared_experts
"""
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


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    ids = tok.encode("The capital of France is").ids
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=r"C:/LLaDA3-ROCm/q4", per_layer_cache=208,
                         expert_cache=208 * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
    nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
    for _ in range(12):
        h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))

    ev = lambda: torch.cuda.Event(enable_timing=True)
    L = rt.num_layers
    lay = [(ev(), ev()) for _ in range(L)]
    moe = [(ev(), ev()) for _ in range(L)]

    def pre(i):
        def f(m, inp):
            lay[i][0].record()
        return f

    def post(i):
        def f(m, inp, out):
            lay[i][1].record()
        return f

    for i, layer in enumerate(rt.layers):
        layer.register_forward_pre_hook(pre(i))
        layer.register_forward_hook(post(i))
        mlp = layer.mlp
        if hasattr(mlp, "experts"):
            orig = mlp.forward

            def wrap(hs, *a, _orig=orig, _i=i, **kw):
                moe[_i][0].record()
                out = _orig(hs, *a, **kw)
                moe[_i][1].record()
                return out

            mlp.forward = wrap

    for trial in range(3):
        torch.cuda.synchronize()
        g0, g1 = ev(), ev()
        t0 = time.perf_counter()
        g0.record()
        h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        g1.record()
        host_issue = time.perf_counter() - t0
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        tot = g0.elapsed_time(g1)
        ls = [a.elapsed_time(b) for a, b in lay]
        ms = [moe[i][0].elapsed_time(moe[i][1]) if hasattr(rt.layers[i].mlp, "experts") else 0.0
              for i in range(L)]
        moe_layers = [i for i in range(L) if hasattr(rt.layers[i].mlp, "experts")]
        print(f"[trial {trial}] wall {wall*1000:.1f} ms  gpu-span {tot:.1f} ms  host-issue {host_issue*1000:.1f} ms")
        print(f"  sum(layer spans) {sum(ls):.1f} ms | sum(moe spans) {sum(ms):.1f} ms | "
              f"non-MoE part {sum(ls)-sum(ms):.1f} ms")
        print("  MoE per layer (ms): min %.2f med %.2f max %.2f" % (
            min(ms[i] for i in moe_layers),
            sorted(ms[i] for i in moe_layers)[len(moe_layers)//2],
            max(ms[i] for i in moe_layers)))
        if trial == 2:
            for i in range(L):
                print(f"   L{i:02d}: layer {ls[i]:6.2f}  moe {ms[i]:6.2f}  attn+rest {ls[i]-ms[i]:6.2f}")
            print(f"  [outside layers] total - sum(layer) = {tot - sum(ls):.2f} ms")


if __name__ == "__main__":
    main()
