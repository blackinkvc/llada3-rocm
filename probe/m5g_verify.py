"""M5g full-42-layer check: eager packed vs torch-graph (M5f) vs fused-graph (M5g).

Runs the same prompt + decode steps on three configurations that share the
packed W4 arena and reports token agreement and logits differences.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import (  # noqa: E402
    StreamingLLaDA3,
    TrackedCache,
)

SHARD_DIR = os.environ.get("LLADA3_SHARD_DIR", r"E:/LLaDA3-ROCm/weights/hf_bf16")
Q4_DIR = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4")
PROMPT_IDS = [678, 7706, 300, 11406, 341]  # "The capital of France is"
STEPS = 5


def run(mode):
    rt = StreamingLLaDA3(shard_dir=SHARD_DIR, layer_limit=42, q4_dir=Q4_DIR,
                         per_layer_cache=208, expert_cache=208 * 40,
                         resident_layers=True, packed_arena=True)
    if mode == "eager":
        rt.use_fused_gemv = False
        rt.use_expert_graph = False
    elif mode == "torch_graph":
        rt.use_fused_gemv = False
        rt.use_expert_graph = True
    elif mode == "fused_graph":
        pass  # defaults
    out = []
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([PROMPT_IDS]), cache)
    lg = rt.logits(h)[0, -1].float()
    out.append((int(torch.argmax(lg)), lg.cpu()))
    for _ in range(STEPS):
        h, cache = rt.forward_step(torch.tensor([[out[-1][0]]]), cache)
        lg = rt.logits(h)[0, -1].float()
        out.append((int(torch.argmax(lg)), lg.cpu()))
    del rt
    torch.cuda.empty_cache()
    return out


def main():
    a = run("eager")
    b = run("torch_graph")
    c = run("fused_graph")
    ta = [t for t, _ in a]
    print("eager       :", ta, flush=True)
    for name, r in (("torch_graph", b), ("fused_graph", c)):
        tr = [t for t, _ in r]
        diffs = [(x - y).abs() for (_, x), (_, y) in zip(a, r)]
        mx = float(max(d.max() for d in diffs))
        mag = float(max(max(x.abs().max(), y.abs().max()) for (_, x), (_, y) in zip(a, r)))
        nz = [float((d > 0).float().mean()) for d in diffs]
        kls = []
        for (_, x), (_, y) in zip(a, r):
            lx = torch.log_softmax(x, dim=-1)
            ly = torch.log_softmax(y, dim=-1)
            kls.append(float((lx.exp() * (lx - ly)).sum()))
        print(f"{name:12s}: {tr} tokens_equal={tr == ta} "
              f"maxdiff={mx:.5f} maxlogit={mag:.2f} rel={mx/max(mag,1e-9):.5f} "
              f"KL_mean={sum(kls)/len(kls):.6f} KL_max={max(kls):.6f} "
              f"mean_frac_nonzero={sum(nz)/len(nz):.5f}", flush=True)
    assert [t for t, _ in b] == ta, "M5f path diverged"
    assert [t for t, _ in c] == ta, "M5g path diverged"


if __name__ == "__main__":
    main()
