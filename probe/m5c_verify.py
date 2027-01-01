"""Verify batched decode miss loading is bit-identical to the legacy path.

Runs the same decode stream twice on one runtime instance, toggling
``rt.decode_batched_load``, and compares logits / token ids step by step.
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

Q4 = r"C:/LLaDA3-ROCm/q4"


def run(rt, ids, steps, flag):
    rt.decode_batched_load = flag
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
    logits = rt.logits(h)[0, -1].float()
    out = [(int(torch.argmax(logits)), logits.clone())]
    for _ in range(steps):
        nxt = out[-1][0]
        h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        lg = rt.logits(h)[0, -1].float()
        out.append((int(torch.argmax(lg)), lg.clone()))
    return out


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    ids = tok.encode("The capital of France is").ids
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=48,
                         expert_cache=48 * 40, resident_layers=True,
                         release_after_layer=False)
    steps = 12
    t0 = time.time()
    a = run(rt, ids, steps, False)
    ta = time.time() - t0
    t0 = time.time()
    b = run(rt, ids, steps, True)
    tb = time.time() - t0
    ok = True
    for i, ((ia, la), (ib, lb)) in enumerate(zip(a, b)):
        d = (la - lb).abs().max().item()
        same = (ia == ib) and d == 0.0
        ok &= same
        print(f"step {i:2d}: legacy tok={ia:6d}  batched tok={ib:6d}  maxdiff={d:.3e}  {'OK' if same else 'DIFF'}")
    print(f"[result] {'ALL BIT-IDENTICAL' if ok else 'MISMATCH'}  legacy {ta:.2f}s batched {tb:.2f}s ({steps+1} tok each)")
    assert ok


if __name__ == "__main__":
    main()
