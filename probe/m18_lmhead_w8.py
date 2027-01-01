"""M18c: int8 lm_head quality + speed vs bf16 lm_head (157184 x 2560)."""
import os
import sys
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from llada3_rocm import quant as Q  # noqa: E402
from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
PROMPT = [678, 7706, 300, 11406, 341]


def ev_time(fn, reps=100):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


@torch.inference_mode()
def main():
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         resident_layers=True, packed_arena=True)
    W = rt.lm_head.weight
    t0 = time.perf_counter()
    wq, sc = Q.quantize_w8_rowwise(W)
    print(f"quantize lm_head in {time.perf_counter()-t0:.2f}s  wq {wq.shape} {wq.dtype} "
          f"({wq.numel()/1e9:.3f} GB)")

    # collector of hidden states along a real decode trajectory
    hs = []
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([PROMPT]), cache)
    for i in range(10):
        lg = rt.logits(h).float()[0, -1]
        hs.append(h[0, -1].contiguous().clone())
        nxt = int(torch.argmax(lg))
        h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)

    print(f"{'step':>4} {'top1':>5} {'top5ov':>6} {'maxabs':>7} {'meanabs':>8} {'KL':>8}")
    agree = 0
    for i, x in enumerate(hs):
        ref = F.linear(x.view(1, -1), W).float()[0]
        y = Q.gpu_w8_gemv(x, wq, sc)
        got = y.float()
        t1 = int(ref.argmax()) == int(got.argmax())
        agree += t1
        r5 = set(ref.topk(5).indices.tolist())
        g5 = set(got.topk(5).indices.tolist())
        d = (ref - got).abs()
        p = torch.softmax(ref, -1)
        q = torch.softmax(got, -1)
        kl = float((p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum())
        print(f"{i:4d} {int(t1):5d} {len(r5 & g5):6d} {float(d.max()):7.3f} "
              f"{float(d.mean()):8.4f} {kl:8.2e}")
    print(f"top1 agreement {agree}/{len(hs)}")

    x = hs[-1]
    print("\ntiming (ms/step):")
    print(f"  bf16 lm_head       {ev_time(lambda: F.linear(x.view(1, -1), W)):6.3f}")
    for bn, bk, nw in ((4, 256, 4), (8, 256, 4), (8, 512, 4), (16, 256, 4), (8, 128, 4), (2, 256, 2)):
        try:
            us = ev_time(lambda bn=bn, bk=bk, nw=nw: Q.gpu_w8_gemv(
                x, wq, sc, block_n=bn, block_k=bk, num_warps=nw))
            print(f"  w8 bn={bn:2d} bk={bk:3d} nw={nw}: {us:6.3f}")
        except Exception as e:  # noqa: BLE001
            print(f"  w8 bn={bn} bk={bk} nw={nw}: FAIL {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
