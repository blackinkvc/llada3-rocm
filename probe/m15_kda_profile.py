"""M15 micro-profile: KDA layer cost split (conv / projections / recurrence / o_norm / rest)."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache, import_official  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
PROMPT = [678, 7706, 300, 11406, 341]


def main():
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         resident_layers=True, packed_arena=True)
    rt.prebuild_expert_graphs(sync=True)
    M = import_official(rt.meta_dir)
    rec = []

    def _ev():
        return torch.cuda.Event(enable_timing=True)

    def wrap_fn(obj, name, kind):
        orig = getattr(obj, name)

        def fn(*a, _orig=orig, _k=kind, **kw):
            e0 = _ev(); e0.record()
            out = _orig(*a, **kw)
            e1 = _ev(); e1.record()
            rec.append((_k, e0, e1))
            return out
        setattr(obj, name, fn)

    # real fla symbols resolved into the modeling module
    if hasattr(M, "fused_recurrent_kda"):
        wrap_fn(M, "fused_recurrent_kda", "recur")
    if hasattr(M, "ShortConvolution"):
        wrap_fn(M.ShortConvolution, "forward", "conv")
    if hasattr(M, "FusedRMSNormGated"):
        wrap_fn(M.FusedRMSNormGated, "forward", "onorm")
    for i, layer in enumerate(rt.layers):
        att = getattr(layer, "attention", None)
        if getattr(layer, "attention_layer_type", "") == "attention":
            continue
        wrap_fn(att, "forward", "attn")
        for nm in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "b_proj", "o_proj"):
            mod = getattr(att, nm, None)
            if mod is not None:
                wrap_fn(mod, "forward", "proj")
    print("patched classes:", getattr(M.ShortConvolution, "__module__", "?"),
          getattr(M.FusedRMSNormGated, "__module__", "?"),
          getattr(M.fused_recurrent_kda, "__module__", "?"), flush=True)

    cache = TrackedCache()
    with torch.inference_mode():
        h, cache = rt.forward_step(torch.tensor([PROMPT]), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        for _ in range(10):
            h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
            nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        for step in range(3):
            rec.clear()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
            nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) * 1000
            agg = {}
            cnt = {}
            for k, a, b in rec:
                agg[k] = agg.get(k, 0.0) + a.elapsed_time(b)
                cnt[k] = cnt.get(k, 0) + 1
            print(f"[step {step}] wall {wall:.1f} ms | " +
                  " | ".join(f"{k} {agg[k]:.1f}ms x{cnt[k]}" for k in
                             ["attn", "conv", "proj", "recur", "onorm"] if k in agg), flush=True)


if __name__ == "__main__":
    main()
