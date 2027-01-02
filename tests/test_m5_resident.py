"""M5 integration tests: resident non-expert layers + per-layer-quota W4 expert arena.

- resident vs streaming: on the same W4 weights (q4_dir) the two runtimes must
  produce bit-identical logits / tokens (only the cache policy differs).
- per-layer quota: with quota < 8 (experts used per layer per decode step), the
  LRU must evict back to meta but the logits must stay identical to a big quota.
- Triton g32 unpack must match the torch reference exactly.
"""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("numpy")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

SHARD_DIR = os.environ.get("LLADA3_SHARD_DIR", r"E:/LLaDA3-ROCm/weights/hf_bf16")
Q4_DIR = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")
PROMPT_IDS = [678, 7706, 300, 11406, 341]  # "The capital of France is"


def _have_q4(*layers):
    return torch.cuda.is_available() and all(
        os.path.exists(os.path.join(Q4_DIR, f"layer_{L:02d}.q4")) for L in layers
    )


def _logits_equal(a_list, b_list):
    worst = 0.0
    for sa, sb in zip(a_list, b_list):
        assert sa.shape == sb.shape
        worst = max(worst, float((sa.float() - sb.float()).abs().max()))
    return worst


@pytest.mark.skipif(not _have_q4(2), reason="q4 layer 2 not quantized / no GPU")
def test_resident_q4_matches_streaming_q4(monkeypatch):
    # M19: resident layers quantise the KDA projections to int8 (KDA W8);
    # the streaming runtime cannot (weights are materialised per forward).
    # M22.1: resident layers also quantise the dense L0-1 MLP and the shared
    # experts to int8 row-wise; the streaming runtime keeps bf16.
    # This test is about cache policy only -> pin the same bf16 projections.
    monkeypatch.setenv("LLADA3_NO_KDA_W8", "1")
    monkeypatch.setenv("LLADA3_NO_NONEXPERT_W8", "1")
    from llada3_rocm.stream_model import StreamingLLaDA3, greedy_generate

    # streaming: reload non-experts every forward, global LRU of 16 experts
    rt_s = StreamingLLaDA3(
        shard_dir=SHARD_DIR, layer_limit=3, q4_dir=Q4_DIR,
        expert_cache=16, release_after_layer=True, patch_moe=True,
    )
    out_s, logits_s, _ = greedy_generate(rt_s, PROMPT_IDS, new_tokens=3)
    assert rt_s.stats.layer_loads == 3 * 4  # 4 forwards
    del rt_s
    torch.cuda.empty_cache()

    # resident: all non-experts loaded once, per-layer quota 12
    rt_r = StreamingLLaDA3(
        shard_dir=SHARD_DIR, layer_limit=3, q4_dir=Q4_DIR,
        per_layer_cache=12, expert_cache=48, resident_layers=True,
    )
    # pin the bit-exact eager path; the M5g fused-GEMV/graph defaults are
    # covered separately by test_fused_gemv_path_matches_within_ulp
    rt_r.use_fused_gemv = False
    rt_r.use_expert_graph = False
    out_r, logits_r, _ = greedy_generate(rt_r, PROMPT_IDS, new_tokens=3)

    assert out_s == out_r
    # M21.2: the resident (packed arena) runtime runs prefill through the
    # grouped W4 GEMM, which dequantises in fp32 and casts once; the streaming
    # runtime still uses unpack-to-bf16 + F.linear.  Same tokens, logits within
    # one bf16 ulp at typical magnitudes (cf. test_fused_gemv_path_matches_within_ulp).
    assert _logits_equal(logits_s, logits_r) <= 0.0625
    snap = rt_r.stats.snapshot()
    assert snap["layer_loads"] == 3  # only at init
    assert snap["layer_releases"] == 0
    assert snap["expert_hits"] > 0
    assert snap["hit_rate"] > 0.0
    assert snap["gpu_alloc_gb"] == snap["gpu_alloc_gb"]  # present


@pytest.mark.skipif(not _have_q4(2), reason="q4 layer 2 not quantized / no GPU")
def test_per_layer_quota_evicts_but_is_exact():
    from llada3_rocm.stream_model import StreamingLLaDA3, greedy_generate

    kw = dict(shard_dir=SHARD_DIR, layer_limit=3, q4_dir=Q4_DIR, resident_layers=True)
    rt_small = StreamingLLaDA3(per_layer_cache=4, expert_cache=16, **kw)
    rt_small.use_fused_gemv = False
    rt_small.use_expert_graph = False
    out_a, logits_a, _ = greedy_generate(rt_small, PROMPT_IDS, new_tokens=3)
    by_layer = rt_small.pool.by_layer
    assert all(len(d) <= 4 for d in by_layer.values())
    assert max(len(d) for d in by_layer.values()) == 4
    snap = rt_small.stats.snapshot()
    assert snap["expert_misses"] > 0
    del rt_small
    torch.cuda.empty_cache()

    rt_big = StreamingLLaDA3(per_layer_cache=128, expert_cache=512, **kw)
    rt_big.use_fused_gemv = False
    rt_big.use_expert_graph = False
    out_b, logits_b, _ = greedy_generate(rt_big, PROMPT_IDS, new_tokens=3)

    assert out_a == out_b
    assert _logits_equal(logits_a, logits_b) == 0.0
    # quota=4 per layer forces the eviction loop on a 5-token prefill
    # (up to 40 distinct experts per layer), yet the output is unchanged.
    snap_big = rt_big.stats.snapshot()
    assert snap_big["hit_rate"] >= snap["hit_rate"]


@pytest.mark.skipif(not _have_q4(2), reason="q4 layer 2 not quantized / no GPU")
def test_packed_arena_matches_bf16_arena():
    """M5e: packed W4 arena (unpack on hit) == bf16 arena, bitwise."""
    from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache

    def run_steps(packed, cap, n=4):
        rt = StreamingLLaDA3(shard_dir=SHARD_DIR, layer_limit=3, q4_dir=Q4_DIR,
                             per_layer_cache=cap, expert_cache=cap * 40,
                             resident_layers=True, packed_arena=packed)
        rt.use_fused_gemv = False
        rt.use_expert_graph = False
        cache = TrackedCache()
        h, cache = rt.forward_step(torch.tensor([PROMPT_IDS]), cache)
        lg = rt.logits(h)[0, -1].float()
        out = [(int(torch.argmax(lg)), lg.cpu())]
        for _ in range(n):
            h, cache = rt.forward_step(torch.tensor([[out[-1][0]]]), cache)
            lg = rt.logits(h)[0, -1].float()
            out.append((int(torch.argmax(lg)), lg.cpu()))
        return out

    a = run_steps(False, 8)   # bf16 ExpertLRU arena
    b = run_steps(True, 8)    # packed W4 arena
    assert [t for t, _ in a] == [t for t, _ in b]
    # M21.2: the packed arena prefills with the grouped W4 GEMM (fp32
    # accumulation), the bf16 arena with unpack + bf16 F.linear -> <= 1 ulp.
    assert _logits_equal([x for _, x in a], [x for _, x in b]) <= 0.0625


@pytest.mark.skipif(not _have_q4(2), reason="q4 layer 2 not quantized / no GPU")
def test_fused_gemv_path_matches_within_ulp():
    """M5g default path (fused W4 dequant-GEMV + per-layer CUDA graph).

    fp32 accumulation order differs from unpack + F.linear, so allow <= 1 bf16
    ulp at typical logit magnitudes; tokens must be identical.
    """
    from llada3_rocm.stream_model import StreamingLLaDA3, greedy_generate

    kw = dict(shard_dir=SHARD_DIR, layer_limit=3, q4_dir=Q4_DIR,
              per_layer_cache=64, expert_cache=256, resident_layers=True)

    rt_ref = StreamingLLaDA3(**kw)
    assert rt_ref.use_fused_gemv and rt_ref.use_expert_graph
    rt_ref.use_fused_gemv = False
    rt_ref.use_expert_graph = False
    out_a, logits_a, _ = greedy_generate(rt_ref, PROMPT_IDS, new_tokens=3)
    del rt_ref
    torch.cuda.empty_cache()

    rt_new = StreamingLLaDA3(**kw)  # defaults: graph + fused GEMV
    out_b, logits_b, _ = greedy_generate(rt_new, PROMPT_IDS, new_tokens=3)
    assert out_a == out_b
    diff = _logits_equal(logits_a, logits_b)
    assert diff <= 0.0625, f"fused GEMV logits diff too large: {diff}"
    assert len(rt_new._expert_graphs) > 0  # graphs were actually captured


@pytest.mark.skipif(not _have_q4(2), reason="q4 layer 2 not quantized / no GPU")
def test_nonexpert_w8_install_and_gemv_ulp(monkeypatch):
    """M22.1: dense L0-1 MLP + shared experts become _W8Linear in resident mode.

    The single-token int8 row-GEMV must match the dequantised-bf16 linear to
    <= 1 bf16 ulp (fp32 accumulation order differs), and the switch must
    restore plain bf16 linears.
    """
    from llada3_rocm.stream_model import StreamingLLaDA3, _W8Linear

    kw = dict(shard_dir=SHARD_DIR, layer_limit=3, q4_dir=Q4_DIR,
              per_layer_cache=64, expert_cache=256, resident_layers=True)
    rt = StreamingLLaDA3(**kw)
    # 2 dense layers + 1 shared expert x 3 linears each
    assert rt.nonexpert_w8_modules == 9
    targets = [rt.layers[0].mlp, rt.layers[1].mlp, rt.layers[2].mlp.shared_experts]
    for mlp in targets:
        for name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, name)
            assert isinstance(mod, _W8Linear), f"{name} not W8"
            g = torch.Generator(device="cuda").manual_seed(1)
            x = torch.randn((1, 1, mod.in_features), dtype=torch.bfloat16,
                            device="cuda", generator=g)
            with torch.inference_mode():
                fast = mod(x)
                w = (mod.w8.float() * mod.scale[:, None]).to(torch.bfloat16)
                ref = torch.nn.functional.linear(x, w, None)
            d = (fast.float() - ref.float()).abs().max().item()
            assert d <= 0.0625, f"{name} diff {d}"
    del rt
    torch.cuda.empty_cache()

    monkeypatch.setenv("LLADA3_NO_NONEXPERT_W8", "1")
    rt2 = StreamingLLaDA3(**kw)
    assert rt2.nonexpert_w8_modules == 0
    assert isinstance(rt2.layers[0].mlp.gate_proj, torch.nn.Linear)
    assert isinstance(rt2.layers[2].mlp.shared_experts.gate_proj, torch.nn.Linear)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_triton_unpack_matches_reference():
    from llada3_rocm.quant import gpu_unpack_g32, unpack_matrix

    rows, cols = 768, 2560
    g = torch.Generator(device="cpu").manual_seed(0)
    w = torch.randn(rows, cols, generator=g, dtype=torch.float32) * 0.1
    from llada3_rocm.quant import pack_matrix

    packed, scales = pack_matrix(w)
    ref = unpack_matrix(packed, scales, 32, dtype=torch.bfloat16)
    out = gpu_unpack_g32(packed.cuda(), scales.cuda())
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert torch.equal(out.cpu(), ref)
    # M19 asym format: decoded as (q - zp) * scale
    from llada3_rocm.quant import pack_matrix_asym, unpack_matrix_asym

    packed, scales, zp = pack_matrix_asym(w)
    ref = unpack_matrix_asym(packed, scales, zp, 32, dtype=torch.bfloat16)
    out = gpu_unpack_g32(packed.cuda(), scales.cuda(), zp=zp.cuda())
    assert torch.equal(out.cpu(), ref)


def test_arena_fixed_partition_evicts_only_elastic():
    """M22.2 synthetic: fixed experts are never evicted while elastic slots exist."""
    import types
    from llada3_rocm.stream_model import PackedExpertArena, StreamStats

    class FakeLayer:
        pass

    layers = []
    for _ in range(2):
        l = FakeLayer()
        l.mlp = types.SimpleNamespace(experts=[object() for _ in range(8)])
        layers.append(l)
    rt = types.SimpleNamespace(layers=layers, stats=StreamStats(),
                               rc=types.SimpleNamespace(arena_split=True))
    arena = PackedExpertArena(rt, 4, 8, torch.device("cpu"))
    for e in (0, 1, 2, 3):
        arena.alloc(0, e)
    arena.commit_prefill(0, [0, 1, 2, 3], fixed=[2, 3])
    assert arena.fixed[0] == {2, 3}
    arena.alloc(0, 4)  # evicts elastic LRU 0
    arena.alloc(0, 5)  # evicts elastic LRU 1
    assert arena.lookup(0, 2) >= 0 and arena.lookup(0, 3) >= 0
    assert arena.lookup(0, 4) >= 0 and arena.lookup(0, 5) >= 0
    arena.touch(0, 4)
    arena.alloc(0, 6)  # all elastic: evicts 5 (LRU), never fixed 2/3
    assert arena.lookup(0, 6) >= 0 and arena.lookup(0, 5) < 0
    assert arena.lookup(0, 2) >= 0 and arena.lookup(0, 3) >= 0
    # new prompt: commit replaces the fixed set (here {2, 3} -> {7})
    arena3 = PackedExpertArena(rt, 4, 8, torch.device("cpu"))
    for e in (0, 1, 2, 3):
        arena3.alloc(0, e)
    arena3.commit_prefill(0, [0, 1, 2, 3], fixed=[2, 3])
    arena3.alloc(0, 7)  # evicts 0
    arena3.alloc(0, 4)  # evicts 1
    arena3.commit_prefill(0, [2, 3, 7, 4], fixed=[7])
    assert arena3.fixed[0] == {7}
    assert set(arena3.by_layer[0]) == {2, 3, 7, 4}
    arena3.alloc(0, 5)  # 2 is elastic now -> evicted; fixed 7 stays
    assert arena3.lookup(0, 7) >= 0 and arena3.lookup(0, 2) < 0
    # if every remaining slot is fixed the alloc falls back (ignores fixed)
    arena2 = PackedExpertArena(rt, 2, 8, torch.device("cpu"))
    for e in (1, 2):
        arena2.alloc(0, e)
    arena2.commit_prefill(0, [1, 2], fixed=[1, 2])
    slot = arena2.alloc(0, 3)
    assert arena2.lookup(0, 3) >= 0 and slot in (0, 1)
