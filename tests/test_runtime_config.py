"""M20.5: RuntimeConfig parses every LLADA3_* switch from the environment."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from llada3_rocm.runtime_config import RuntimeConfig, SWITCHES  # noqa: E402


def test_defaults():
    rc = RuntimeConfig.from_env({})
    assert rc.lm_head_w8 and rc.kda_w8 and rc.rmsnorm_fast
    assert rc.nonexpert_w8 and rc.adaptive_residency
    assert rc.residency_fixed == 96 and rc.residency_recent == 32
    assert rc.kda_graph and rc.mla_graph
    assert not rc.mlp_aux_graph and not rc.gidx_pin
    assert not rc.miss_overlap and not rc.expert_tail_fuse
    assert rc.dec_splits == 4 and rc.read_workers == 8
    assert rc.gemv_cfg == "64:1"
    assert rc.gemv_block_k == 64 and rc.gemv_num_warps == 1
    assert rc.diff_from_defaults() == {}


def test_env_overrides():
    env = {
        "LLADA3_NO_KDA_W8": "1",
        "LLADA3_NO_NONEXPERT_W8": "1",
        "LLADA3_NO_ADAPTIVE_RESIDENCY": "1",
        "LLADA3_NO_LMHEAD_W8": "yes",
        "LLADA3_NO_RMSNORM_FAST": "true",
        "LLADA3_NO_KDA_GRAPH": "on",
        "LLADA3_NO_MLA_GRAPH": "TRUE",
        "LLADA3_MLP_AUX_GRAPH": "1",
        "LLADA3_GIDX_PIN": "yes",
        "LLADA3_MISS_OVERLAP": "1",
        "LLADA3_EXPERT_TAIL_FUSE": "on",
        "LLADA3_DEC_SPLITS": "2",
        "LLADA3_READ_WORKERS": "16",
        "LLADA3_GEMV_CFG": "256:4",
        "LLADA3_RESIDENCY_FIXED": "64",
        "LLADA3_RESIDENCY_RECENT": "16",
    }
    rc = RuntimeConfig.from_env(env)
    assert not rc.kda_w8 and not rc.lm_head_w8 and not rc.rmsnorm_fast
    assert not rc.kda_graph and not rc.mla_graph
    assert rc.mlp_aux_graph and rc.gidx_pin and rc.miss_overlap and rc.expert_tail_fuse
    assert rc.dec_splits == 2 and rc.read_workers == 16
    assert rc.gemv_block_k == 256 and rc.gemv_num_warps == 4
    assert rc.residency_fixed == 64 and rc.residency_recent == 16 and not rc.adaptive_residency
    assert set(rc.diff_from_defaults()) == {
        "lm_head_w8", "kda_w8", "nonexpert_w8", "adaptive_residency",
        "rmsnorm_fast", "kda_graph", "mla_graph",
        "mlp_aux_graph", "gidx_pin", "miss_overlap", "expert_tail_fuse",
        "dec_splits", "read_workers", "gemv_cfg", "residency_fixed",
        "residency_recent"}


def test_false_values_and_bad_int():
    rc = RuntimeConfig.from_env({"LLADA3_NO_KDA_W8": "0", "LLADA3_MLP_AUX_GRAPH": "",
                                 "LLADA3_DEC_SPLITS": "abc", "LLADA3_GEMV_CFG": "junk"})
    assert rc.kda_w8 and not rc.mlp_aux_graph
    assert rc.dec_splits == 4 and rc.gemv_cfg == "64:1"


def test_table_lists_every_switch():
    table = RuntimeConfig.table()
    for _field, env, *_rest in SWITCHES:
        assert env in table
    assert "LLADA3_NO_KDA_W8" in table and "LLADA3_GEMV_CFG" in table
