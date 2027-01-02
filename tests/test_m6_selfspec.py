"""M6 self-speculative decoding tests.

Pure-torch unit tests (no weights / GPU needed):
  - greedy + stochastic acceptance (exact distribution-consistency property)
  - ``_kda_run`` forward/reverse/record semantics (beta=0 analytic check)
  - causal conv cache snapshots match the conv state after each prefix
  - ``commit_verify`` advances MLA/KDA caches to exactly ``k`` tokens

GPU integration (skipped when q4/GPU unavailable):
  - fused multi-token spec MoE path == non-fused path (small tolerance)
  - ``self_spec_generate`` is deterministic for greedy and seeded sampling
"""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("numpy")
import torch.nn.functional as F  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

SHARD_DIR = os.environ.get("LLADA3_SHARD_DIR", r"E:/LLaDA3-ROCm/weights/hf_bf16")
Q4_DIR = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")
PROMPT_IDS = [678, 7706, 300, 11406, 341]  # "The capital of France is"


def _have_q4(*layers):
    return torch.cuda.is_available() and all(
        os.path.exists(os.path.join(Q4_DIR, f"layer_{L:02d}.q4")) for L in layers
    )


# --------------------------------------------------------------------------
# acceptance
# --------------------------------------------------------------------------


def test_accept_verify_greedy():
    from llada3_rocm import selfspec as ss

    W, V = 4, 7
    logits = torch.zeros(W, V)
    amax = [1, 2, 3, 4]
    for i, t in enumerate(amax):
        logits[i, t] = 5.0

    # mismatch at draft index 2 -> a=2, correction = argmax[2]
    a, seq = ss.accept_verify(logits, torch.tensor([1, 2, 6]), None, greedy=True)
    assert a == 2 and seq == [1, 2, 3]

    # mismatch at index 0 -> a=0, seq = [argmax[0]]
    a, seq = ss.accept_verify(logits, torch.tensor([6, 2, 3]), None, greedy=True)
    assert a == 0 and seq == [1]

    # all drafts accepted -> a = W-1, bonus = argmax[W-1]
    a, seq = ss.accept_verify(logits, torch.tensor([1, 2, 3]), None, greedy=True)
    assert a == W - 1 and seq == [1, 2, 3, 4]


def test_accept_verify_sampling_matches_target_distribution():
    """Speculative rejection sampling with draft ~ Q reproduces target P."""
    from llada3_rocm import selfspec as ss

    torch.manual_seed(0)
    W, V = 2, 5
    logits = torch.tensor([[2.0, 0.0, -1.0, 0.5, 0.2],
                           [0.1, 0.3, 1.2, 0.0, -0.5]])
    q = torch.softmax(torch.tensor([[0.0, 1.0, 0.2, -0.3, 0.5]]), dim=-1)  # [W-1, V]
    p = torch.softmax(logits, dim=-1)
    gen = torch.Generator(device="cpu").manual_seed(1234)

    n = 4000
    first = torch.zeros(V)
    second = torch.zeros(V)
    n_second = 0
    for _ in range(n):
        d = torch.multinomial(q[0], 1, generator=gen)  # draft ~ Q
        a, seq = ss.accept_verify(logits, d, q, greedy=False, temperature=1.0, generator=gen)
        assert 0 <= a <= W - 1 and len(seq) == a + 1
        first[seq[0]] += 1
        if len(seq) == 2:
            second[seq[1]] += 1
            n_second += 1
    # first emitted token is exactly P_0
    assert torch.allclose(first / n, p[0], atol=0.03), (first / n, p[0])
    # acceptance probability = sum_i min(P_i, Q_i)
    acc_theory = float(torch.minimum(p[0], q[0]).sum())
    assert abs(n_second / n - acc_theory) < 0.03
    # conditional on full acceptance, the bonus token is drawn from P_1
    assert n_second > 500
    assert torch.allclose(second / n_second, p[1], atol=0.04), (second / n_second, p[1])


def test_draft_from_preview_greedy_and_sampling():
    from llada3_rocm import selfspec as ss

    class FakeRT:
        @staticmethod
        def logits(h):
            # hidden [1, W-1, V] is used directly as logits
            return h

    torch.manual_seed(0)
    V = 6
    h = torch.zeros(1, 4, V)
    # position i (0-based in draft slots) prefers token i+1
    for i in range(3):
        h[0, 1 + i, i + 1] = 3.0
    rt = FakeRT()
    ids, logits = ss.draft_from_preview(rt, h, greedy=True)
    assert ids.tolist() == [1, 2, 3] and logits.shape == (3, V)

    h2 = torch.zeros(1, 4, V)
    h2[0, 1:, 0] = 10.0  # near-deterministic token 0
    gen = torch.Generator(device="cpu").manual_seed(0)
    ids2, q = ss.draft_from_preview(rt, h2, greedy=False, temperature=1.0, generator=gen)
    assert ids2.tolist() == [0, 0, 0]
    assert q.shape == (3, V)
    assert torch.allclose(q.sum(-1), torch.ones(3), atol=1e-5)


# --------------------------------------------------------------------------
# M11: top_k / top_p filtering in the self-spec sampling path
# --------------------------------------------------------------------------


def test_filter_logits_topk():
    from llada3_rocm import selfspec as ss

    logits = torch.tensor([[0.0, 3.0, 2.0, 1.0, -5.0]])
    l = ss._filter_logits(logits, temperature=1.0, top_k=2, top_p=1.0)
    # only the top-2 logits (indices 1, 2) survive; others are -inf
    assert l[0, 1] == 3.0 and l[0, 2] == 2.0
    assert torch.isinf(l[0, 0]) and l[0, 0] < 0
    assert torch.isinf(l[0, 3]) and l[0, 3] < 0
    assert torch.isinf(l[0, 4]) and l[0, 4] < 0


def test_filter_logits_topp():
    from llada3_rocm import selfspec as ss

    logits = torch.tensor([[10.0, 1.0, 1.0, 1.0, 1.0]])
    l = ss._filter_logits(logits, temperature=1.0, top_k=0, top_p=0.5)
    # top_p=0.5 keeps only the dominant token (index 0); rest -> -inf
    assert not torch.isinf(l[0, 0])
    for i in range(1, 5):
        assert torch.isinf(l[0, i]) and l[0, i] < 0


def test_filter_logits_nofilter_identity():
    from llada3_rocm import selfspec as ss

    logits = torch.randn(3, 8) * 3.0
    l = ss._filter_logits(logits, temperature=0.7, top_k=0, top_p=1.0)
    assert torch.allclose(l, logits / 0.7, atol=1e-5)


def test_draft_from_preview_topk_sampling():
    from llada3_rocm import selfspec as ss

    class FakeRT:
        @staticmethod
        def logits(h):
            return h

    h = torch.zeros(1, 2, 5)
    h[0, 1, 0] = 5.0
    h[0, 1, 1] = 4.0  # top-2 = {0, 1}
    gen = torch.Generator(device="cpu").manual_seed(0)
    ids, q = ss.draft_from_preview(FakeRT(), h, greedy=False, temperature=1.0,
                                   top_k=2, top_p=1.0, generator=gen)
    assert ids.tolist() == [0] or ids.tolist() == [1]
    # q only has mass on {0, 1}
    assert float(q[0, 0]) > 0 and float(q[0, 1]) > 0
    assert torch.allclose(q[0, 2:], torch.zeros(3), atol=1e-6)
    assert torch.allclose(q.sum(-1), torch.ones(1), atol=1e-5)


def test_accept_verify_sampling_seeded_reproducible():
    from llada3_rocm import selfspec as ss

    logits = torch.randn(4, 16)
    q = torch.softmax(torch.randn(3, 16), dim=-1)
    d = torch.tensor([3, 1, 7])
    runs = []
    for _ in range(2):
        gen = torch.Generator(device="cpu").manual_seed(42)
        a, seq = ss.accept_verify(logits, d, q, greedy=False, temperature=0.8,
                                  top_k=8, top_p=0.9, generator=gen)
        runs.append((a, seq))
    assert runs[0] == runs[1]


# --------------------------------------------------------------------------
# KDA recurrence + conv snapshots
# --------------------------------------------------------------------------


def test_kda_run_forward_reverse_record_semantics():
    from llada3_rocm import selfspec as ss

    torch.manual_seed(0)
    B, T, H, K, V = 1, 4, 2, 3, 5
    qf = torch.randn(B, T, H, K)
    kf = torch.randn(B, T, H, K)
    vf = torch.randn(B, T, H, V)
    decay = torch.rand(B, T, H, K) * 0.5 + 0.5
    beta = torch.zeros(B, T, H)  # beta=0: pure decay, no delta update
    S0 = torch.randn(B, H, K, V)

    # forward: read after decay; recording gives S after each step
    o_f, snaps = ss._kda_run(qf, kf, vf, decay, beta, S0, record=True)
    assert snaps.shape == (T, B, H, K, V)
    prod = torch.cumprod(decay, dim=1)  # [B,T,H,K]
    for t in range(T):
        St = S0 * prod[:, t, :, :, None]
        exp = (qf[:, t, :, :, None] * St).sum(-2)
        assert torch.allclose(o_f[:, t], exp, atol=1e-5)
        assert torch.allclose(snaps[t], St, atol=1e-5)
    # non-recording forward returns the final state
    o_f2, S_fin = ss._kda_run(qf, kf, vf, decay, beta, S0)
    assert torch.allclose(o_f2, o_f, atol=1e-6)
    assert torch.allclose(S_fin, snaps[-1], atol=1e-5)
    # reverse from zero state with beta=0 -> all zeros
    o_z, _ = ss._kda_run(qf, kf, vf, decay, beta, None, reverse=True)
    assert torch.allclose(o_z, torch.zeros_like(o_z), atol=1e-6)
    # reverse from S0: read before updating -> at t state is S0*prod_{s>t} g_s
    o_r, _ = ss._kda_run(qf, kf, vf, decay, beta, S0, reverse=True)
    for t in range(T):
        p_after = prod[:, T - 1] / prod[:, t]  # product of g_{t+1..T-1}
        St = S0 * p_after[..., None]
        exp = (qf[:, t, :, :, None] * St).sum(-2)
        assert torch.allclose(o_r[:, t], exp, atol=1e-5)


def test_conv_snapshots_match_prefix_states():
    from llada3_rocm import selfspec as ss

    torch.manual_seed(0)
    B, T, D, W = 1, 5, 4, 4

    class FakeConv:
        def __init__(self):
            self.weight = torch.randn(D, 1, W)
            self.bias = torch.randn(D)
            self.activation = "silu"

    mod = FakeConv()
    raw = torch.randn(B, T, D)
    y, final_cache = ss._kda_causal_conv(mod, raw, None)
    assert y.shape == (B, T, D) and final_cache.shape == (B, D, W)

    # direct causal conv reference (left pad with 3 zeros)
    inp = F.pad(raw, (0, 0, W - 1, 0)).transpose(1, 2)
    ref = F.silu(F.conv1d(inp, mod.weight, mod.bias, groups=D).transpose(1, 2))
    assert torch.allclose(y, ref, atol=1e-5)

    snaps = ss._conv_state_snapshots(raw, None)  # [T, B, D, W]
    assert snaps.shape == (T, B, D, W)
    for k in range(1, T + 1):
        _, ck = ss._kda_causal_conv(mod, raw[:, :k], None)
        assert torch.allclose(snaps[k - 1], ck, atol=1e-6)


# --------------------------------------------------------------------------
# cache commit
# --------------------------------------------------------------------------


def test_commit_verify_advances_mla_and_kda():
    from llada3_rocm import selfspec as ss
    from llada3_rocm.stream_model import TrackedCache

    torch.manual_seed(0)
    cache = TrackedCache()
    W = 4
    ks = torch.randn(1, 2, W, 6)
    vs = torch.randn(1, 2, W, 6)
    rec = torch.randn(W, 1, 2, 3, 4)
    conv_q = torch.randn(W, 1, 8, 4)
    conv_k = torch.randn(W, 1, 8, 4)
    conv_v = torch.randn(W, 1, 8, 4)
    state = {"kda": {0: (rec, (conv_q, conv_k, conv_v))}, "mla": {2: (ks, vs)}}

    ss.commit_verify(cache, state, 3)
    assert cache.seen == 3
    assert torch.equal(cache.layers[2].keys, ks[:, :, :3])
    assert torch.equal(cache.layers[2].values, vs[:, :, :3])
    assert torch.equal(cache.layers[0].keys, rec[2])
    assert len(cache.layers[0].values) == 3
    assert torch.equal(cache.layers[0].values[0], conv_q[2])

    # appending another k=1 keeps the earlier KV and advances KDA to snap 0
    ss.commit_verify(cache, state, 1)
    assert cache.seen == 4
    assert cache.layers[2].keys.shape[2] == 4
    assert torch.equal(cache.layers[2].keys[:, :, 3], ks[:, :, 0])
    assert torch.equal(cache.layers[0].keys, rec[0])


# --------------------------------------------------------------------------
# GPU integration
# --------------------------------------------------------------------------


@pytest.mark.skipif(not _have_q4(2), reason="q4 layer 2 not quantized / no GPU")
def test_spec_fused_moe_matches_non_fused_small():
    """M6 fused multi-token spec MoE path matches the eager expert-graph path."""
    from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache

    rt = StreamingLLaDA3(shard_dir=SHARD_DIR, layer_limit=3, q4_dir=Q4_DIR,
                         per_layer_cache=64, expert_cache=192,
                         resident_layers=True, packed_arena=True)
    assert rt.spec_fused_moe
    x = torch.tensor([PROMPT_IDS], dtype=torch.long)  # 5 tokens > 1 -> spec MoE path

    rt.spec_fused_moe = True
    rt._spec_pass = True
    try:
        h_a, _ = rt.forward_step(x, TrackedCache())
    finally:
        rt._spec_pass = False
    lg_a = rt.logits(h_a).float()[0, -1]

    rt.spec_fused_moe = False
    h_b, _ = rt.forward_step(x, TrackedCache())
    lg_b = rt.logits(h_b).float()[0, -1]

    diff = float((lg_a - lg_b).abs().max())
    assert diff <= 0.25, f"spec MoE logits diff too large: {diff}"
    assert int(lg_a.argmax()) == int(lg_b.argmax())


@pytest.mark.skipif(not _have_q4(2), reason="q4 layer 2 not quantized / no GPU")
def test_self_spec_generate_deterministic_small():
    """Greedy + seeded sampling self-spec runs are deterministic on a 3-layer model."""
    from llada3_rocm import selfspec as ss
    from llada3_rocm.stream_model import StreamingLLaDA3

    rt = StreamingLLaDA3(shard_dir=SHARD_DIR, layer_limit=3, q4_dir=Q4_DIR,
                         per_layer_cache=64, expert_cache=192,
                         resident_layers=True, packed_arena=True)
    out1, st1 = ss.self_spec_generate(rt, PROMPT_IDS, new_tokens=8, width=4, cap=16,
                                      greedy=True, seed=0)
    out2, st2 = ss.self_spec_generate(rt, PROMPT_IDS, new_tokens=8, width=4, cap=16,
                                      greedy=True, seed=0)
    assert out1 == out2 and len(out1) == 8
    for st in (st1, st2):
        assert st["rounds"] == len(st["accepts"])
        assert st["passes"] == 2 * st["rounds"]
        assert st["emitted_total"] == sum(a + 1 for a in st["accepts"])
        assert st["greedy"] is True
    assert st1["accepts"] == st2["accepts"]

    s1, _ = ss.self_spec_generate(rt, PROMPT_IDS, new_tokens=6, width=4, cap=16,
                                  greedy=False, temperature=1.0, seed=7)
    s2, _ = ss.self_spec_generate(rt, PROMPT_IDS, new_tokens=6, width=4, cap=16,
                                  greedy=False, temperature=1.0, seed=7)
    assert s1 == s2 and len(s1) == 6
