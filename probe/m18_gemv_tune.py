"""M18 microbench: tune block_k / num_warps of the existing W4 GEMV kernel."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm import quant as Q  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"


def timeit(fn, reps=60):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps * 1000  # us


def main():
    L = Q.load_layout(Q4)
    eb = int(L["expert_bytes"])
    group = int(L["group"])
    mo = {m["name"]: m for m in L["matrices"]}
    dev = "cuda"
    rec = torch.zeros((8, eb), dtype=torch.uint8, device=dev)
    rec_f16 = rec.view(torch.float16)
    slots = torch.arange(8, dtype=torch.long, device=dev)
    triton, kernel = Q._get_triton_gemv()

    for name, k_in in (("gate_proj", 2560), ("up_proj", 2560), ("down_proj", 768)):
        m = mo[name]
        rows, cols = int(m["rows"]), int(m["cols"])
        x = torch.randn((cols,), dtype=torch.bfloat16, device=dev)
        out = torch.empty((8, rows), dtype=torch.bfloat16, device=dev)
        print(f"== {name}: rows={rows} k={cols} ==")
        for bk in (64, 128, 256):
            if cols % bk:
                continue
            for nw in (1, 2, 4):
                if nw * 32 > bk:
                    continue
                def fn(bk=bk, nw=nw):
                    kernel[(8, rows)](x, rec, rec_f16, slots, out,
                                      ROWS=rows, K=cols, GROUP=group, EB=eb,
                                      POFF=int(m["packed_off"]), SOFF=int(m["scales_off"]),
                                      SHARED_X=True, X_STRIDE=0,
                                      BLOCK_K=bk, ZOFF=int(m.get("zmin_off", 0)),
                                      ZPB=int(m.get("zmin_bytes", 0) // rows), num_warps=nw)
                us = min(timeit(fn) for _ in range(3))
                print(f"  block_k={bk:4d} warps={nw}: {us:7.1f} us  ({8*rows*cols / (us * 1e-6) / 1e9:.1f} Gelem/s)")


if __name__ == "__main__":
    main()
