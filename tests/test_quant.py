"""M4: W4 g32 quantization round-trip and real-expert error checks."""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from llada3_rocm.quant import (  # noqa: E402
    dequant_expert_from_record,
    make_layout,
    pack_matrix,
    pack_matrix_asym,
    quantize_expert,
    unpack_matrix,
    unpack_matrix_asym,
)
from llada3_rocm.weights import ShardedWeights  # noqa: E402

META = r"E:/LLaDA3-ROCm/weights/meta"
SHARD = r"E:/LLaDA3-ROCm/weights/hf_bf16"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_pack_roundtrip_random():
    torch.manual_seed(0)
    w = torch.randn(64, 256, dtype=torch.float32) * 0.05
    p, s = pack_matrix(w)
    assert p.dtype == torch.uint8 and p.shape == (64, 128)
    assert s.dtype == torch.float16 and s.shape == (64, 8)
    d = unpack_matrix(p, s)
    err = (d - w).abs()
    # each element must be within half a quantization step (scale/2) of the input
    step = s.float().repeat_interleave(32, dim=1) * 0.5
    assert (err <= step + 1e-3).all(), err.max().item()
    rel = err.norm() / w.norm()
    # theoretical W4 g32 relative error on gaussian data is ~0.1 (scale/2/sqrt(3)/sigma)
    assert rel < 0.12, rel.item()


def test_pack_zeros_and_negatives():
    w = torch.zeros(4, 64)
    p, s = pack_matrix(w)
    d = unpack_matrix(p, s)
    assert torch.equal(d, w)
    w = torch.tensor([[-7.0, -1.0, 0.0, 7.0] * 8])
    p, s = pack_matrix(w)
    assert s[0, 0].item() == 1.0 and torch.allclose(unpack_matrix(p, s), w)


def test_asym_pack_roundtrip_and_gain():
    """M19 asymmetric W4 g32: same bytes + 4-bit zero point, better error."""
    torch.manual_seed(0)
    w = torch.randn(64, 256, dtype=torch.float32) * 0.05 + 0.004  # slight mean shift
    p, s, z = pack_matrix_asym(w)
    assert p.dtype == torch.uint8 and p.shape == (64, 128)
    assert s.dtype == torch.float16 and s.shape == (64, 8)
    assert z.dtype == torch.uint8 and z.shape == (64, 4)
    d = unpack_matrix_asym(p, s, z)
    rel_asym = ((d - w).norm() / w.norm()).item()
    ps, ss = pack_matrix(w)
    ds = unpack_matrix(ps, ss)
    rel_sym = ((ds - w).norm() / w.norm()).item()
    assert rel_asym < rel_sym, (rel_asym, rel_sym)
    # zeros stay exactly zero
    p0, s0, z0 = pack_matrix_asym(torch.zeros(4, 64))
    assert torch.equal(unpack_matrix_asym(p0, s0, z0), torch.zeros(4, 64))
    # layout: +zp block per matrix
    lay = make_layout(fmt="w4g32_asym")
    assert lay["format"] == "w4g32_asym"
    assert lay["matrices"][0]["zmin_bytes"] == 768 * 40
    assert lay["matrices"][2]["zmin_bytes"] == 2560 * 12
    assert lay["expert_bytes"] == 3_409_920


def test_real_expert_quantize_error():
    """Layer 2 expert 0 (from shard 1): round-trip error of the three matrices."""
    layout = make_layout()
    assert layout["expert_bytes"] == 2 * (768 * 1280 + 768 * 80 * 2) + (2560 * 384 + 2560 * 24 * 2)
    sw = ShardedWeights(META, shard_dir=SHARD)
    rec = quantize_expert(sw, 2, 0, layout, device=DEV)
    assert len(rec) == layout["expert_bytes"] == 3_317_760
    dq = dequant_expert_from_record(rec, layout)
    rels = {}
    for m in layout["matrices"]:
        name = m["name"]
        key = f"model.layers.2.mlp.experts.0.{name}.weight"
        w = sw.tensor(key).float()
        d = dq[name].float()
        assert d.shape == w.shape
        rel = ((d - w).norm() / w.norm()).item()
        rels[name] = round(rel, 5)
        # W4 g32 theoretical rel error on ~gaussian weights is ~0.1; sanity bound only
        assert rel < 0.15, (name, rel)
    print("real expert rel err:", rels)
    # And a synthetic SwiGLU forward (down(silu(gate x) * up x)) error
    x = torch.randn(4, 2560, device=DEV)
    w = {m["name"]: sw.tensor(f"model.layers.2.mlp.experts.0.{m['name']}.weight").to(DEV).float()
         for m in layout["matrices"]}
    d = {k: v.to(DEV).float() for k, v in dq.items()}
    y0 = torch.nn.functional.silu(x @ w["gate_proj"].T) * (x @ w["up_proj"].T)
    y0 = y0 @ w["down_proj"].T
    y1 = torch.nn.functional.silu(x @ d["gate_proj"].T) * (x @ d["up_proj"].T)
    y1 = y1 @ d["down_proj"].T
    rel = ((y1 - y0).norm() / y0.norm()).item()
    print("swiglu rel err:", round(rel, 5))
    assert rel < 0.30, rel
