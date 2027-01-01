"""M15 microbench: baseline vs row-blocked gpu_w4_gemv for 8 experts (gate/up/down)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from llada3_rocm import quant as Q  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"


@triton.jit
def _w4_gemv_v2(
    x_ptr, rec_ptr, sc_ptr, slot_ptr, out_ptr,
    ROWS: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr,
    EB: tl.constexpr, POFF: tl.constexpr, SOFF: tl.constexpr,
    SHARED_X: tl.constexpr, X_STRIDE: tl.constexpr,
    BK: tl.constexpr, RN: tl.constexpr,
):
    pid = tl.program_id(0)
    rblocks = tl.cdiv(ROWS, RN)
    e = pid // rblocks
    rb = (pid % rblocks) * RN
    slot = tl.load(slot_ptr + e)
    base = slot * EB
    if SHARED_X:
        xbase = x_ptr
    else:
        xbase = x_ptr + e * X_STRIDE
    ih = tl.arange(0, BK // 2)
    for rr in tl.static_range(RN):
        row = rb + rr
        if row < ROWS:
            p_row = rec_ptr + base + POFF + row * (K // 2)
            s_row = sc_ptr + slot * (EB // 2) + (SOFF // 2) + row * (K // GROUP)
            acc = tl.zeros([BK // 2], dtype=tl.float32)
            for k0 in tl.static_range(0, K, BK):
                b = tl.load(p_row + k0 // 2 + ih)
                lo = (b & 0x0F).to(tl.int32)
                hi = ((b >> 4) & 0x0F).to(tl.int32)
                qlo = tl.where(lo > 7, lo - 16, lo).to(tl.float32)
                qhi = tl.where(hi > 7, hi - 16, hi).to(tl.float32)
                sc = tl.load(s_row + (k0 // GROUP) + ih // (GROUP // 2)).to(tl.float32)
                wlo = (qlo * sc).to(tl.bfloat16).to(tl.float32)
                whi = (qhi * sc).to(tl.bfloat16).to(tl.float32)
                xe = tl.load(xbase + k0 + 2 * ih).to(tl.float32)
                xo = tl.load(xbase + k0 + 2 * ih + 1).to(tl.float32)
                acc += wlo * xe + whi * xo
            y = tl.sum(acc, axis=0)
            tl.store(out_ptr + e * ROWS + row, y.to(tl.bfloat16))


def v2(x, rec_u8, rec_f16, slots, out, rows, k, group, eb, poff, soff,
       shared_x=True, bk=256, rn=4, num_warps=4):
    ne = int(slots.numel())
    grid = (ne * triton.cdiv(rows, rn),)
    _w4_gemv_v2[grid](x, rec_u8, rec_f16, slots, out,
                      ROWS=rows, K=k, GROUP=group, EB=eb, POFF=poff, SOFF=soff,
                      SHARED_X=shared_x, X_STRIDE=k if not shared_x else 0,
                      BK=bk, RN=rn, num_warps=num_warps)
    return out


def main():
    L = Q.load_layout(Q4)
    eb, g = L["expert_bytes"], L["group"]
    mats = {m["name"]: m for m in L["matrices"]}
    ne = 8
    dev = "cuda"
    rec = torch.zeros((ne + 1) * eb, dtype=torch.uint8, device=dev)
    rec.random_(0, 256)
    slots = torch.arange(1, ne + 1, dtype=torch.long, device=dev)
    rec_f16 = rec.view(torch.float16)
    hp, ip = L["hidden"], L["inter"]

    def bench(fn, name, rows, k, shared_x, label, **kw):
        torch.manual_seed(0)
        x = torch.randn((ne, k), dtype=torch.bfloat16, device=dev) if not shared_x else \
            torch.randn(k, dtype=torch.bfloat16, device=dev)
        out = torch.empty((ne, rows), dtype=torch.bfloat16, device=dev)
        m = mats[name]
        for _ in range(5):
            fn(x, rec, rec_f16, slots, out, rows=rows, k=k, group=g, eb=eb,
               poff=m["packed_off"], soff=m["scales_off"],
               zoff=m.get("zmin_off", 0), zpb=(m.get("zmin_bytes", 0) // m["rows"]),
               shared_x=shared_x, **kw)
        torch.cuda.synchronize()
        ms = 0.0
        n = 100
        for _ in range(n):
            e0 = torch.cuda.Event(True); e0.record()
            fn(x, rec, rec_f16, slots, out, rows=rows, k=k, group=g, eb=eb,
               poff=m["packed_off"], soff=m["scales_off"],
               zoff=m.get("zmin_off", 0), zpb=(m.get("zmin_bytes", 0) // m["rows"]),
               shared_x=shared_x, **kw)
            e1 = torch.cuda.Event(True); e1.record()
            torch.cuda.synchronize()
            ms += e0.elapsed_time(e1)
        avg = ms / n
        wbytes = ne * rows * k * 0.5 * 1.0625
        print(f"{label:22s} {name:10s} {avg*1000:6.1f} us ({wbytes/1e6/(avg/1000)/1000:5.1f} GB/s)")
        return out.clone()

    def base(x, rec, rec_f16, slots, out, **kw):
        return Q.gpu_w4_gemv(x, rec, rec_f16, slots, out, **kw)

    for name, rows, k, sx in (("gate_proj", ip, hp, True), ("up_proj", ip, hp, True),
                              ("down_proj", hp, ip, False)):
        ref = bench(base, name, rows, k, sx, "base")
        for bk, rn, nw in ((256, 4, 4), (256, 8, 4), (512, 4, 8), (256, 2, 4), (128, 2, 2)):
            o = bench(lambda *a, **kw: v2(*a, **kw, bk=bk, rn=rn, num_warps=nw),
                      name, rows, k, sx, f"v2 bk{bk} rn{rn} w{nw}")
            md = (o.float() - ref.float()).abs().max().item()
            print(f"    maxdiff vs base = {md:.4f}")


if __name__ == "__main__":
    main()
