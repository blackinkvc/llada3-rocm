"""M18 host-side breakdown of one AR decode step (42 layers, C-drive q4).

Splits the 40 MoE layers into host-wall segments inside ``_stream_moe_forward``:
  gate      launching the router (gate linear + group topk kernels)
  sync      ``topk_idx.cpu()``  (waits for the gate kernels + D2H copy)
  submit    issuing the parallel reads for missed experts
  load      waiting on reads + copying records into the arena slots
  g_idx     building/sending the slot-index tensor to the GPU (pageable H2D)
  g_flat    copying the hidden state into the graph input buffer
  replay    graph launch
  shared    shared-expert forward (host)
and the logits tail:
  lm_head / float / argmax / final sync.

Run:  python probe/m18_host_profile.py [--steps 6] [--warm 12]
"""
import argparse
import os
import sys
import time
from collections import defaultdict

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
PROMPT = [678, 7706, 300, 11406, 341]

KEYS = ["gate", "sync", "submit", "load", "g_idx", "g_flat", "replay",
        "shared", "mlp_host", "attn_host", "lm_head", "cast", "argmax", "sync_end"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warm", type=int, default=12)
    ap.add_argument("--per-layer", type=int, default=208)
    args = ap.parse_args()

    rt = StreamingLLaDA3(
        layer_limit=42, q4_dir=Q4, per_layer_cache=args.per_layer,
        resident_layers=True, packed_arena=True)
    t0 = time.perf_counter()
    rt.prebuild_expert_graphs(sync=True)
    print(f"[init] graphs in {time.perf_counter()-t0:.2f}s", flush=True)

    prof = defaultdict(float)
    n_miss = [0]

    cache = TrackedCache()
    with torch.inference_mode():
        h, cache = rt.forward_step(torch.tensor([PROMPT], dtype=torch.long), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        for _ in range(args.warm):
            h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
            nxt = int(torch.argmax(rt.logits(h).float()[0, -1]))

        orig_submit = rt._decode_submit_misses

        def submit_wrap(layer_idx, experts):
            n_miss[0] += len(experts)
            return orig_submit(layer_idx, experts)

        rt._decode_submit_misses = submit_wrap
        rt._moe_prof = prof

        for i, layer in enumerate(rt.layers):
            for name, attr in (("mlp_host", "mlp"), ("attn_host", "attention")):
                obj = getattr(layer, attr)
                orig = obj.forward

                def wrap(*a, _orig=orig, _k=name, **kw):
                    t = time.perf_counter()
                    out = _orig(*a, **kw)
                    prof[_k] += time.perf_counter() - t
                    return out
                obj.forward = wrap
            se = getattr(layer.mlp, "shared_experts", None)
            if se is not None:
                orig_se = se.forward

                def wrap_se(*a, _orig=orig_se, **kw):
                    t = time.perf_counter()
                    out = _orig(*a, **kw)
                    prof["shared"] += time.perf_counter() - t
                    return out
                se.forward = wrap_se

        tot = defaultdict(float)
        n_steps = args.steps
        for _ in range(n_steps):
            prof.clear()
            n_miss[0] = 0
            t0 = time.perf_counter()
            h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
            t1 = time.perf_counter()
            logits = rt.logits(h)
            t2 = time.perf_counter()
            lg = logits.float()[0, -1]
            t3 = time.perf_counter()
            nxt = int(torch.argmax(lg))
            t4 = time.perf_counter()
            torch.cuda.synchronize()
            t5 = time.perf_counter()
            prof["lm_head"] += t2 - t1
            prof["cast"] += t3 - t2
            prof["argmax"] += t4 - t3
            prof["sync_end"] += t5 - t4
            prof["step"] = (t5 - t0) * 1000
            prof["n_miss"] = n_miss[0]
            for k in KEYS:
                tot[k] += prof[k] * 1000
            tot["step"] += prof["step"]
            tot["n_miss"] += prof["n_miss"]

        print(f"\n== host wall breakdown, avg over {n_steps} steps (42 layers, per_layer={args.per_layer}) ==")
        print(f"  {'step_wall':10s} {tot['step']/n_steps:8.2f} ms   ({1000/(tot['step']/n_steps):.2f} tok/s)"
              f"   misses/step {tot['n_miss']/n_steps:.1f}")
        for k in KEYS:
            print(f"  {k:10s} {tot[k]/n_steps:8.2f} ms")
        fwd = tot["step"] - tot["lm_head"] - tot["cast"] - tot["argmax"] - tot["sync_end"]
        print(f"  {'fwd_total':10s} {fwd/n_steps:8.2f} ms")
        acct = tot["attn_host"] + tot["mlp_host"]
        print(f"  {'other':10s} {(fwd/n_steps) - acct/n_steps:8.2f} ms   (embeddings, norms, residual, python loop)")
        print(f"  moe: gate+sync+submit+load+g_idx+g_flat+replay+shared = "
              f"{(tot['gate']+tot['sync']+tot['submit']+tot['load']+tot['g_idx']+tot['g_flat']+tot['replay']+tot['shared'])/n_steps:.2f} ms"
              f"  (mlp_host {tot['mlp_host']/n_steps:.2f} ms)")


if __name__ == "__main__":
    main()
