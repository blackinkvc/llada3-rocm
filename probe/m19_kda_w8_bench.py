"""M19 micro-benchmark: int8 row GEMV vs bf16 F.linear on KDA projection shapes.

Uses a ring of distinct matrices (total > L2) to approximate cold-weight reads.
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from llada3_rocm import quant as Q  # noqa: E402


def bench(fn, n=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(True)
    e1 = torch.cuda.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n * 1000.0  # us per call of fn


def one(rows, k, nm=14):
    x = torch.randn(k, dtype=torch.bfloat16, device="cuda")
    ws = [torch.randn(rows, k, dtype=torch.bfloat16, device="cuda") * 0.02 for _ in range(nm)]
    t_bf = bench(lambda: [torch.nn.functional.linear(x, w) for w in ws]) / nm
    print(f"{rows}x{k}: bf16 cold {t_bf:.1f} us ({rows*k*2/(t_bf*1e-6)/1e9:.0f} GB/s)", flush=True)
    qs = [Q.quantize_w8_rowwise(w) for w in ws]
    out = torch.empty(rows, dtype=torch.bfloat16, device="cuda")
    for bk, nw in [(256, 2), (256, 4), (512, 2), (512, 4), (512, 8)]:
        if k % bk:
            continue
        try:
            fn = lambda: [Q.gpu_w8_gemv_row(x, wq, sc, out=out, block_k=bk, num_warps=nw) for wq, sc in qs]
            t = bench(fn) / nm
            print(f"  w8row bk={bk} nw={nw}: {t:.1f} us ({rows*k/(t*1e-6)/1e9:.0f} GB/s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  w8row bk={bk} nw={nw}: FAIL {type(exc).__name__}: {str(exc)[:80]}", flush=True)
    # correctness on first matrix
    wq, sc = qs[0]
    o = Q.gpu_w8_gemv_row(x, wq, sc, block_k=512, num_warps=4)
    ref = torch.nn.functional.linear(x, (wq.float() * sc[:, None]).to(torch.bfloat16))
    d = (o.float() - ref.float()).abs()
    print(f"  maxdiff {d.max().item():.4f} meanabs {d.mean().item():.5f}", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    one(4096, 2560)
    one(2560, 4096)
    one(32, 2560)
    print(f"total {time.time()-t0:.1f}s")
