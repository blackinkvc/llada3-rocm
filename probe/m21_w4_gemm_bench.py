"""M21.2 grouped W4 GEMM correctness + micro-benchmark (one layer of real q4 records).

Checks the Triton kernel `quant.gpu_w4_grouped_gemm` against the old prefill path
(unpack record -> bf16 matrices -> F.linear) on real experts of layer 2, for both
formats (sym `q4_sym_m18`, asym `q4`), several per-expert token counts (1..65),
then times old vs new for a 208-expert / 504-token shaped batch.

Run:
  python probe/m21_w4_gemm_bench.py            # sym, correctness + bench
  python probe/m21_w4_gemm_bench.py --q4 C:/LLaDA3-ROCm/q4   # asym
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from llada3_rocm import quant as _quant  # noqa: E402
from llada3_rocm.runtime_config import DEFAULT_Q4_DIR  # noqa: E402


def load_records(q4_dir, layer, experts):
    L = _quant.load_layout(q4_dir)
    eb = int(L["expert_bytes"])
    path = _quant.q4_layer_path(q4_dir, layer)
    recs = np.empty((len(experts), eb), dtype=np.uint8)
    with open(path, "rb") as f:
        for i, e in enumerate(experts):
            f.seek(e * eb)
            got = f.readinto(recs[i])
            assert got == eb
    dev = torch.device("cuda")
    rec_u8 = torch.from_numpy(recs).to(dev).contiguous()
    return L, rec_u8


def unpack_ref(L, raw, e_index):
    """Record -> {name: bf16 [rows, cols]} via the production unpack kernel."""
    g = int(L["group"])
    out = {}
    for m in L["matrices"]:
        rows, cols = int(m["rows"]), int(m["cols"])
        packed = raw[m["packed_off"]: m["packed_off"] + m["packed_bytes"]].view(rows, cols // 2)
        scales = raw[m["scales_off"]: m["scales_off"] + m["scales_bytes"]].view(torch.float16).reshape(rows, cols // g)
        zp = None
        if "zmin_off" in m and m.get("zmin_bytes", 0):
            zpb = int(m["zmin_bytes"]) // rows
            zp = raw[m["zmin_off"]: m["zmin_off"] + m["zmin_bytes"]].view(rows, zpb)
        out[m["name"]] = _quant.gpu_unpack_g32(packed, scales, g, zp=zp)
    return out


def ref_mlp(xe, w, lim=None):
    gate = F.silu(F.linear(xe, w["gate_proj"]))
    up = F.linear(xe, w["up_proj"])
    if lim is not None:
        gate = gate.clamp(max=lim)
        up = up.clamp(min=-lim, max=lim)
    return F.linear(gate * up, w["down_proj"])


def new_mlp(xs, rec_u8, rec_f16, slots, starts, ends, mats, eb, group, lim=None, max_r=None,
            out=None):
    gate_m, up_m, down_m = mats
    P, h = xs.shape
    inter = gate_m["rows"]
    gate = torch.empty((P, inter), dtype=torch.bfloat16, device=xs.device)
    up = torch.empty((P, inter), dtype=torch.bfloat16, device=xs.device)
    if out is None:
        out = torch.empty((P, h), dtype=torch.bfloat16, device=xs.device)
    for m, dst in ((gate_m, gate), (up_m, up)):
        _quant.gpu_w4_grouped_gemm(
            xs, rec_u8, rec_f16, slots, starts, ends, dst,
            rows=m["rows"], k=m["cols"], group=group, eb=eb,
            poff=m["packed_off"], soff=m["scales_off"],
            zoff=m.get("zmin_off", 0), zpb=(m.get("zmin_bytes", 0) // m["rows"]) if m.get("zmin_bytes") else 0,
            max_r=max_r)
    g = F.silu(gate)
    if lim is not None:
        g = g.clamp(max=lim)
        up = up.clamp(min=-lim, max=lim)
    g = g * up
    _quant.gpu_w4_grouped_gemm(
        g, rec_u8, rec_f16, slots, starts, ends, out,
        rows=down_m["rows"], k=down_m["cols"], group=group, eb=eb,
        poff=down_m["packed_off"], soff=down_m["scales_off"],
        zoff=down_m.get("zmin_off", 0), zpb=(down_m.get("zmin_bytes", 0) // down_m["rows"]) if down_m.get("zmin_bytes") else 0,
        max_r=max_r)
    return out


def cmp(name, a, b):
    d = (a.float() - b.float()).abs()
    rel = d.max().item() / max(1e-6, b.float().abs().max().item())
    cos = F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
    print(f"  {name:<28} max_abs={d.max().item():.4f} rel={rel:.5f} cos={cos:.6f} "
          f"mean_abs={d.mean().item():.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4", default=DEFAULT_Q4_DIR)
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--bench-experts", type=int, default=208)
    ap.add_argument("--bench-tokens", type=int, default=504)
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda")
    L, rec_u8 = load_records(args.q4, args.layer, list(range(args.experts)))
    rec_f16 = rec_u8.view(torch.float16)
    eb = int(L["expert_bytes"])
    g = int(L["group"])
    mats = [m for m in L["matrices"] if m["name"] in ("gate_proj", "up_proj", "down_proj")]
    gate_m, up_m, down_m = mats
    h = int(gate_m["cols"])
    print(f"q4={args.q4} format={L.get('format', 'w4g32')} eb={eb} group={g} experts={args.experts}",
          flush=True)

    # ---- correctness: variable rows per expert, tiled (TILE_T=16) -----------
    torch.manual_seed(0)
    counts = [1, 3, 14, 15, 16, 17, 31, 65][: args.experts]
    xs = torch.randn((sum(counts), h), dtype=torch.bfloat16, device=dev) * 0.5
    starts = torch.tensor(np.cumsum([0] + counts[:-1]), dtype=torch.int32, device=dev)
    ends = torch.tensor(np.cumsum(counts), dtype=torch.int32, device=dev)
    slots = torch.arange(len(counts), dtype=torch.int32, device=dev)
    ref = torch.empty_like(xs)
    old_ws = []
    for e in range(len(counts)):
        w = unpack_ref(L, rec_u8[e], e)
        old_ws.append(w)
        a, b = int(starts[e]), int(ends[e])
        ref[a:b] = ref_mlp(xs[a:b], w)
    got = new_mlp(xs, rec_u8, rec_f16, slots, starts, ends, mats, eb, g, max_r=max(counts))
    print("correctness (vs unpack + F.linear, bf16):", flush=True)
    cmp("new grouped W4 GEMM", got, ref)
    diff_tokens = (got.float() - ref.float()).abs().max(dim=1).values
    print(f"  per-row max_abs: max={diff_tokens.max().item():.4f} rows>0.5: "
          f"{int((diff_tokens > 0.5).sum())}/{len(counts) and sum(counts)}")
    if args.skip_bench:
        return

    # ---- micro-bench: 208 experts, 504 tokens x k=8 pairs (counts ~ 19) ------
    rng = np.random.default_rng(1)
    ne = args.bench_experts
    n_pairs = args.bench_tokens * 8
    # realistic skew: power-law-ish counts over experts summing to n_pairs
    wts = rng.pareto(1.5, ne) + 0.2
    cnt = np.maximum(1, (wts / wts.sum() * n_pairs).round().astype(np.int32))
    cnt[-1] += n_pairs - int(cnt.sum())
    cnt = np.maximum(cnt, 1)
    xs_b = torch.randn((int(cnt.sum()), h), dtype=torch.bfloat16, device=dev) * 0.5
    st_b = torch.tensor(np.cumsum([0] + cnt.tolist()[:-1]), dtype=torch.int32, device=dev)
    en_b = torch.tensor(np.cumsum(cnt.tolist()), dtype=torch.int32, device=dev)
    sl_b = torch.arange(ne, dtype=torch.int32, device=dev)
    # records: tile the 8 loaded records over ne slots (only for the timing run)
    rec_b = rec_u8.repeat((ne + rec_u8.shape[0] - 1) // rec_u8.shape[0], 1)[:ne].contiguous()
    rec_b16 = rec_b.view(torch.float16)
    out_b = torch.empty_like(xs_b)
    scratch = [torch.empty((m["rows"], m["cols"]), dtype=torch.bfloat16, device=dev) for m in mats]

    def old_path():
        for e in range(ne):
            raw = rec_b[e]
            for m, s in zip(mats, scratch):
                rows, cols = m["rows"], m["cols"]
                packed = raw[m["packed_off"]: m["packed_off"] + m["packed_bytes"]].view(rows, cols // 2)
                scales = raw[m["scales_off"]: m["scales_off"] + m["scales_bytes"]].view(torch.float16).reshape(rows, cols // g)
                zp = None
                if m.get("zmin_bytes"):
                    zpb = int(m["zmin_bytes"]) // rows
                    zp = raw[m["zmin_off"]: m["zmin_off"] + m["zmin_bytes"]].view(rows, zpb)
                _quant.gpu_unpack_g32(packed, scales, g, out=s, zp=zp)
            a, b = int(st_b[e]), int(en_b[e])
            xe = xs_b[a:b]
            gate = F.silu(F.linear(xe, scratch[0]))
            up = F.linear(xe, scratch[1])
            out_b[a:b] = F.linear(gate * up, scratch[2])

    def new_path():
        new_mlp(xs_b, rec_b, rec_b16, sl_b, st_b, en_b, mats, eb, g, max_r=int(cnt.max()), out=out_b)

    for name, fn in (("old unpack+F.linear", old_path), ("new grouped W4 GEMM", new_path)):
        fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        ts.sort()
        print(f"[bench] {name:<22} n={ne} pairs={int(cnt.sum())} (mean r={cnt.mean():.1f}, max {cnt.max()}) "
              f"median {ts[2]*1000:.1f} ms  min {ts[0]*1000:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
