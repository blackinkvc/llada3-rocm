"""M3 integration tests: real-weight streaming forward vs eager reference.

- layers 0..2 (shard 1): KDA dense x2 + KDA MoE
- layers 0..5 (shards 1-3): adds KDA MoE layers 3-4 + the **first Gated MLA layer 5**
  (RoPE pair-interleave, KV cache at layer_idx=5 alongside KDA recurrent states)

Runtime: ~30s (3 layers), ~2min (6 layers, eager reference materialises 4x512 experts = ~27GB GPU).
Skipped when the required shards are not on disk.
"""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

SHARD_DIR = os.environ.get("LLADA3_SHARD_DIR", r"E:/LLaDA3-ROCm/weights/hf_bf16")
PROMPT_IDS = [678, 7706, 300, 11406, 341]  # "The capital of France is"


def _have_shards(*nums):
    ok = all(
        os.path.exists(os.path.join(SHARD_DIR, f"model-{n:05d}-of-00024.safetensors")) for n in nums
    )
    return ok and torch.cuda.is_available()


def _stream_vs_eager(layer_limit, expert_cache, new_tokens=2):
    from llada3_rocm.stream_model import StreamingLLaDA3, greedy_generate

    # --- streaming: per-layer load, release to meta, LRU of experts ---
    rt = StreamingLLaDA3(
        shard_dir=SHARD_DIR, layer_limit=layer_limit, expert_cache=expert_cache,
        release_after_layer=True, patch_moe=True,
    )
    assert rt.num_layers == layer_limit
    out_s, logits_s, _ = greedy_generate(rt, PROMPT_IDS, new_tokens=new_tokens)
    snap = rt.stats.snapshot()
    n_fwd = 1 + new_tokens
    assert snap["layer_loads"] == layer_limit * n_fwd
    assert snap["layer_releases"] == layer_limit * n_fwd
    # router-first: never more than 8 routed experts per token per MoE layer
    moe_layers = max(0, layer_limit - rt.config.first_k_dense_replace)
    assert snap["expert_misses"] <= 8 * len(PROMPT_IDS) * moe_layers + 8 * new_tokens * moe_layers
    # a full MoE layer is 512 x 11.8MB = 6GB; we must read a tiny fraction of it
    full_layers_gb = moe_layers * 6.04
    assert snap["expert_gb"] < full_layers_gb * 0.25
    assert len(rt.pool.lru) <= expert_cache

    del rt
    torch.cuda.empty_cache()

    # --- eager reference: all tensors materialised, official forward untouched ---
    ref = StreamingLLaDA3(
        shard_dir=SHARD_DIR, layer_limit=layer_limit, expert_cache=512,
        release_after_layer=False, patch_moe=False, install_hooks=False,
    )
    ref.materialize_all()
    out_r, logits_r, _ = greedy_generate(ref, PROMPT_IDS, new_tokens=new_tokens)

    assert out_s == out_r, (out_s, out_r)
    worst = 0.0
    top1_ok = top1_tot = 0
    for sa, sb in zip(logits_s, logits_r):
        a = sa.reshape(-1, sa.shape[-1]).float()
        b = sb.reshape(-1, sb.shape[-1]).float()
        worst = max(worst, float((a - b).abs().max()))
        top1_ok += int((a.argmax(-1) == b.argmax(-1)).sum())
        top1_tot += a.shape[0]
    assert worst < 0.05, f"logit drift {worst}"
    assert top1_ok == top1_tot


@pytest.mark.skipif(not _have_shards(1), reason="shard 1 (layers 0..2) not downloaded")
def test_stream_matches_eager_layers_0_2():
    _stream_vs_eager(layer_limit=3, expert_cache=16)  # 16 forces LRU eviction mid-run


@pytest.mark.skipif(not _have_shards(1, 2, 3), reason="shards 1-3 (layers 0..5 incl. MLA 5) not downloaded")
def test_stream_matches_eager_layers_0_5_mla():
    _stream_vs_eager(layer_limit=6, expert_cache=32)
