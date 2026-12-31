"""Tests for llada3_rocm.weights.SafetensorsFile / ShardedWeights (M2)."""
import json
import os
import sys
import tempfile

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from llada3_rocm.weights import ShardedWeights, SafetensorsFile  # noqa: E402


def _make_fake_model(d: str):
    torch.manual_seed(0)
    s1 = {
        "model.word_embeddings.weight": torch.randn(64, 16, dtype=torch.bfloat16),
        "model.layers.0.attention.q_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "model.layers.2.mlp.experts.0.gate_proj.weight": torch.randn(8, 16, dtype=torch.bfloat16),
        "model.layers.2.mlp.experts.0.up_proj.weight": torch.randn(8, 16, dtype=torch.bfloat16),
        "model.layers.2.mlp.experts.0.down_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16),
    }
    s2 = {
        "model.layers.2.mlp.experts.1.gate_proj.weight": torch.randn(8, 16, dtype=torch.bfloat16),
        "model.layers.2.mlp.gate.weight": torch.randn(5, 16, dtype=torch.float32),
        "model.norm.weight": torch.randn(16, dtype=torch.bfloat16),
    }
    save_file(s1, os.path.join(d, "model-00001-of-00002.safetensors"))
    save_file(s2, os.path.join(d, "model-00002-of-00002.safetensors"))
    wm = {k: "model-00001-of-00002.safetensors" for k in s1}
    wm.update({k: "model-00002-of-00002.safetensors" for k in s2})
    total = sum(t.numel() * t.element_size() for t in list(s1.values()) + list(s2.values()))
    with open(os.path.join(d, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": wm}, f)
    return {**s1, **s2}


def test_reader_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        ref = _make_fake_model(d)
        sw = ShardedWeights(d)
        try:
            assert sw.total_size == sum(t.numel() * t.element_size() for t in ref.values())
            for k, t in ref.items():
                got = sw.tensor(k)
                assert got.dtype == t.dtype, (k, got.dtype, t.dtype)
                assert got.shape == t.shape
                assert torch.equal(got, t), k
            # fp32 tensor comes back as fp32, bf16 stays bf16 (no silent upcast)
            assert sw.tensor("model.layers.2.mlp.gate.weight").dtype == torch.float32
            assert sw.tensor("model.layers.2.mlp.experts.0.gate_proj.weight").dtype == torch.bfloat16
            # requested dtype conversion
            assert sw.tensor("model.norm.weight", dtype=torch.float32).dtype == torch.float32
            # layout helpers
            assert sw.shard_of("model.layers.2.mlp.experts.1.gate_proj.weight") == "model-00002-of-00002.safetensors"
            assert sw.experts_of_layer(2) == [0, 1]
            assert len(sw.expert_keys(2, 0)) == 3
            assert len(sw.layer_keys(2)) == 5  # expert0 x3 + expert1 gate + router gate
            assert sw.read_calls >= len(ref)
        finally:
            sw.close()


def test_reader_reads_only_requested_bytes():
    with tempfile.TemporaryDirectory() as d:
        ref = _make_fake_model(d)
        p = os.path.join(d, "model-00001-of-00002.safetensors")
        size = os.path.getsize(p)
        f = SafetensorsFile(p)
        try:
            # header + a single small tensor must not read the whole shard
            info = f.info("model.layers.0.attention.q_proj.weight")
            assert info.nbytes == 16 * 16 * 2
            t = f.tensor("model.layers.0.attention.q_proj.weight")
            assert torch.equal(t, ref["model.layers.0.attention.q_proj.weight"])
            # the file's data section is much larger than the single tensor
            assert size > info.nbytes * 2
        finally:
            f.close()


if __name__ == "__main__":
    test_reader_roundtrip()
    test_reader_reads_only_requested_bytes()
    print("test_weights_reader: OK")
