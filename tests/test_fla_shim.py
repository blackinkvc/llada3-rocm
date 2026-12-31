"""Unit tests for llada3_rocm.fla_shim (pure-torch replacement for fla/Triton symbols).

Run:  python tests/test_fla_shim.py
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import torch  # noqa: E402

from llada3_rocm import fla_shim  # noqa: E402


def _load_fla_naive():
    """Load fla/ops/kda/naive.py directly by path (independent reference implementation)."""
    path = r"E:\LLaDA3-ROCm\.pylib\fla\ops\kda\naive.py"
    spec = importlib.util.spec_from_file_location("_fla_kda_naive", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _maxerr(a, b):
    return (a.float() - b.float()).abs().max().item()


def test_imports_via_shim():
    fla_shim.install()
    # exactly what weights/meta/modeling_llada3_moe_vl.py imports
    from fla.ops.simple_gla.fused_recurrent import fused_recurrent_simple_gla  # noqa: F401
    from fla.ops.simple_gla.chunk import chunk_simple_gla  # noqa: F401
    from fla.modules import FusedRMSNormGated, ShortConvolution  # noqa: F401
    from fla.ops.kda import chunk_kda, fused_recurrent_kda  # noqa: F401
    from fla.ops.utils.index import prepare_cu_seqlens_from_mask, prepare_lens_from_mask  # noqa: F401
    from fla.utils import tensor_cache  # noqa: F401
    print("[ok] fla imports resolve to pure-torch shim")


def test_chunk_equals_recurrent():
    torch.manual_seed(0)
    B, T, H, K, V = 2, 128, 4, 32, 32
    q = torch.nn.functional.normalize(torch.randn(B, T, H, K), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, T, H, K), dim=-1)
    v = torch.randn(B, T, H, V)
    g = -torch.rand(B, T, H, K) * 0.2
    beta = torch.sigmoid(torch.randn(B, T, H))
    naive = _load_fla_naive()
    o_r, s_r = naive.naive_recurrent_kda(q, k, v, g, beta, output_final_state=True)
    o_c, s_c = naive.naive_chunk_kda(q, k, v, g, beta, output_final_state=True)
    print(f"  recurrent vs fla naive chunk: o maxerr={_maxerr(o_r, o_c):.2e} state maxerr={_maxerr(s_r, s_c):.2e}")
    # our copy vs fla naive
    o_ours, s_ours = fla_shim.naive_chunk_kda(q, k, v, g, beta, output_final_state=True)
    print(f"  shim chunk vs fla naive chunk: o maxerr={_maxerr(o_ours, o_c):.2e} state maxerr={_maxerr(s_ours, s_c):.2e}")
    assert _maxerr(o_r, o_c) < 2e-5
    assert _maxerr(o_ours, o_c) < 1e-6 and _maxerr(s_ours, s_c) < 1e-6
    print("[ok] chunk == recurrent == fla naive")


def test_kda_adapter_matches_manual_composition():
    torch.manual_seed(1)
    naive = _load_fla_naive()
    B, T, H, K, V = 1, 96, 4, 32, 32
    q = torch.randn(B, T, H, K)
    k = torch.randn(B, T, H, K)
    v = torch.randn(B, T, H, V)
    g_raw = torch.randn(B, T, H, K)
    beta = torch.sigmoid(torch.randn(B, T, H))
    A_log = torch.randn(H)
    dt_bias = torch.randn(H * K)

    # --- independent manual reference ---
    def l2n(x, eps=1e-6):
        return x / torch.sqrt((x.float() ** 2).sum(-1, keepdim=True) + eps)
    qn, kn = l2n(q), l2n(k)
    gg = (g_raw.float() + dt_bias.view(H, K))
    gate = -5.0 * torch.sigmoid(A_log.view(H, 1).exp() * gg)
    o_ref, s_ref = naive.naive_recurrent_kda(qn, kn, v, gate, beta, output_final_state=True)

    # --- shim entry (chunk mode; T=96 not %64 -> recurrent inside) ---
    o, s = fla_shim.chunk_kda(
        q=q, k=k, v=v, g=g_raw, beta=beta, A_log=A_log, dt_bias=dt_bias,
        initial_state=None, output_final_state=True,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        safe_gate=True, lower_bound=-5.0, cu_seqlens=None,
    )
    print(f"  adapter vs manual: o maxerr={_maxerr(o, o_ref):.2e} state maxerr={_maxerr(s, s_ref):.2e} dtype(o)={o.dtype} dtype(s)={s.dtype}")
    assert _maxerr(o, o_ref) < 2e-5 and _maxerr(s, s_ref) < 2e-5

    # --- chunk path when T % 64 == 0 ---
    o2, s2 = fla_shim.chunk_kda(
        q=q[:, :64], k=k[:, :64], v=v[:, :64], g=g_raw[:, :64], beta=beta[:, :64],
        A_log=A_log, dt_bias=dt_bias, output_final_state=True,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        safe_gate=True, lower_bound=-5.0,
    )
    o_ref2, s_ref2 = naive.naive_chunk_kda(qn[:, :64], kn[:, :64], v[:, :64], gate[:, :64], beta[:, :64],
                                           output_final_state=True)
    print(f"  adapter(chunk path) vs fla naive chunk: o maxerr={_maxerr(o2, o_ref2):.2e} state maxerr={_maxerr(s2, s_ref2):.2e}")
    assert _maxerr(o2, o_ref2) < 1e-5
    print("[ok] KDA adapter (l2norm + safe gate + lower_bound) matches manual composition")


def test_decode_one_step_equals_full_prefix():
    """Feeding tokens one-by-one with initial_state must equal a full-sequence run."""
    torch.manual_seed(2)
    B, T, H, K, V = 1, 32, 4, 32, 32
    q = torch.randn(B, T, H, K)
    k = torch.randn(B, T, H, K)
    v = torch.randn(B, T, H, V)
    g = torch.randn(B, T, H, K)
    beta = torch.sigmoid(torch.randn(B, T, H))
    A_log = torch.randn(H)
    dt_bias = torch.randn(H * K)
    kw = dict(A_log=A_log, dt_bias=dt_bias, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
              safe_gate=True, lower_bound=-5.0)
    o_full, s_full = fla_shim.fused_recurrent_kda(q, k, v, g, beta, output_final_state=True, **kw)
    state = None
    outs = []
    for t in range(T):
        o_t, state = fla_shim.fused_recurrent_kda(
            q[:, t:t + 1], k[:, t:t + 1], v[:, t:t + 1], g[:, t:t + 1], beta[:, t:t + 1],
            initial_state=state, output_final_state=True, **kw)
        outs.append(o_t)
    o_step = torch.cat(outs, dim=1)
    print(f"  step-by-step vs full: o maxerr={_maxerr(o_step, o_full):.2e} state maxerr={_maxerr(state, s_full):.2e}")
    assert _maxerr(o_step, o_full) < 1e-4 and _maxerr(state, s_full) < 1e-4
    print("[ok] incremental decode with recurrent state matches full prefill")


def test_short_conv_and_cache():
    torch.manual_seed(3)
    conv = fla_shim.ShortConvolution(hidden_size=16, kernel_size=4, activation="silu")
    conv.weight.data.normal_(0, 0.1)
    x = torch.randn(1, 10, 16)
    y_full, st_full = conv(x, output_final_state=True)
    # step by step with cache
    cache = None
    ys = []
    for t in range(10):
        y_t, cache = conv(x[:, t:t + 1], cache=cache, output_final_state=True)
        ys.append(y_t)
    y_step = torch.cat(ys, dim=1)
    print(f"  conv full vs cached: maxerr={_maxerr(y_full, y_step):.2e}, cache shape={tuple(cache.shape)}")
    assert _maxerr(y_full, y_step) < 1e-5
    assert _maxerr(cache, st_full) < 1e-6
    print("[ok] ShortConvolution cache equivalence")


def test_fused_rmsnorm_gated():
    torch.manual_seed(4)
    norm = fla_shim.FusedRMSNormGated(32, eps=1e-5, activation="sigmoid")
    norm.weight.data.uniform_(0.5, 1.5)
    x = torch.randn(2, 7, 4, 32)
    g = torch.randn(2, 7, 4, 32)
    y = norm(x, g)
    ref = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5) * norm.weight.float() * torch.sigmoid(g.float())
    print(f"  gated rmsnorm maxerr={_maxerr(y, ref):.2e} dtype={y.dtype}")
    assert _maxerr(y, ref) < 1e-6
    print("[ok] FusedRMSNormGated matches formula")


def test_varlen():
    torch.manual_seed(5)
    naive = _load_fla_naive()
    H, K, V = 4, 32, 32
    lens = [40, 24]
    T = sum(lens)
    q = torch.randn(1, T, H, K)
    k = torch.randn(1, T, H, K)
    v = torch.randn(1, T, H, V)
    g = -torch.rand(1, T, H, K) * 0.2
    beta = torch.sigmoid(torch.randn(1, T, H))
    cu = torch.tensor([0, 40, 64], dtype=torch.int32)
    o, s = fla_shim.fused_recurrent_kda(q, k, v, g, beta, output_final_state=True, cu_seqlens=cu)
    # reference: separate runs
    o1, s1 = naive.naive_recurrent_kda(q[:, :40], k[:, :40], v[:, :40], g[:, :40], beta[:, :40], output_final_state=True)
    o2, s2 = naive.naive_recurrent_kda(q[:, 40:], k[:, 40:], v[:, 40:], g[:, 40:], beta[:, 40:], output_final_state=True)
    print(f"  varlen maxerr={_maxerr(o, torch.cat([o1, o2], dim=1)):.2e} states={tuple(s.shape)}")
    assert _maxerr(o, torch.cat([o1, o2], dim=1)) < 1e-5 and s.shape == (2, H, K, V)
    print("[ok] cu_seqlens varlen path")


if __name__ == "__main__":
    test_imports_via_shim()
    test_chunk_equals_recurrent()
    test_kda_adapter_matches_manual_composition()
    test_decode_one_step_equals_full_prefix()
    test_short_conv_and_cache()
    test_fused_rmsnorm_gated()
    test_varlen()
    print("\nALL TESTS PASSED")
