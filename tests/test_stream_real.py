"""M3a integration test: real-weight streaming forward vs eager reference (shard 1).

Needs the full shard 1 (layers 0..2) on disk; skipped otherwise.
Runtime ~1 min on the 8060S (model init 2x ~12-18s + Triton KDA warm).
"""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

SHARD_DIR = os.environ.get("LLADA3_SHARD_DIR", r"E:/LLaDA3-ROCm/weights/hf_bf16")
SHARD1 = os.path.join(SHARD_DIR, "model-00001-of-00024.safetensors")
PROMPT_IDS = [678, 7706, 300, 11406, 341]  # "The capital of France is"

pytestmark = [
    pytest.mark.skipif(not os.path.exists(SHARD1), reason="shard 1 (layers 0..2) not downloaded"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm/CUDA GPU"),
]


def test_stream_matches_eager_reference():
    from llada3_rocm.stream_model import StreamingLLaDA3, greedy_generate

    # --- streaming: load per layer, release to meta, LRU of 16 experts ---
    rt = StreamingLLaDA3(layer_limit=3, expert_cache=16, release_after_layer=True, patch_moe=True)
    assert rt.num_layers == 3
    out_s, logits_s, _ = greedy_generate(rt, PROMPT_IDS, new_tokens=2)
    snap = rt.stats.snapshot()
    assert snap["layer_loads"] == 9 and snap["layer_releases"] == 9
    # router-first: at most 8 routed experts per token per MoE layer were read,
    # never the 512 experts of layer 2
    assert snap["expert_misses"] <= 8 * (len(PROMPT_IDS) + 2)  # <= 56 experts read
    assert snap["expert_gb"] < 0.8  # 56 experts x 11.8MB; a full MoE layer would be 6GB
    assert len(rt.pool.lru) <= 16

    del rt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- eager reference: all tensors of layers 0..2 materialised, official forward ---
    ref = StreamingLLaDA3(
        layer_limit=3,
        expert_cache=512,
        release_after_layer=False,
        patch_moe=False,
        install_hooks=False,
    )
    ref.materialize_all()
    out_r, logits_r, _ = greedy_generate(ref, PROMPT_IDS, new_tokens=2)

    assert out_s == out_r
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
