"""RuntimeConfig — single table of every ``LLADA3_*`` environment switch (M20.5).

Before M20.5 the switches were read with scattered ``os.environ.get(...)`` calls
inside ``stream_model.py``.  They are now declared once here, parsed once in
``StreamingLLaDA3.__init__`` into ``self.rc`` (a :class:`RuntimeConfig`), and
still honoured from the environment exactly as before (the env var wins over
the dataclass default; ``RuntimeConfig(...)`` can also be passed explicitly).

Boolean env vars accept ``1/true/yes/on`` (case-insensitive) as true and any
other non-empty value as false; ``NO_*`` switches are inverted so the default
is "feature on".
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict, fields
from typing import Optional

_TRUE = ("1", "true", "yes", "on")

# Default W4 weight directory (M20.6).  Gate A (docs/M20_QUALITY.md) showed the
# asymmetric format gave no quality / speed gain over the symmetric one while
# costing +0.76 GB device alloc and +2.7% bytes per expert, so the default is
# now the symmetric ``q4_sym_m18`` conversion.  The M19 asymmetric ``q4/``
# directory is kept on disk and can still be selected with ``--q4`` or the
# ``LLADA3_Q4_DIR`` environment variable.
DEFAULT_Q4_DIR = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")


def _flag(env, name: str, default: bool) -> bool:
    v = env.get(name)
    if v is None:
        return default
    return v.strip().lower() in _TRUE


# (field, env var, default, invert, doc)
SWITCHES = [
    ("lm_head_w8", "LLADA3_NO_LMHEAD_W8", True, True,
     "int8 row-wise lm_head GEMV for single-token logits (M18c)"),
    ("kda_w8", "LLADA3_NO_KDA_W8", True, True,
     "int8 row-wise KDA projections q/k/v/f/g/o (M19)"),
    ("nonexpert_w8", "LLADA3_NO_NONEXPERT_W8", True, True,
     "int8 row-wise dense L0-1 MLP + 40 shared experts (M22.1)"),
    ("adaptive_residency", "LLADA3_NO_ADAPTIVE_RESIDENCY", True, True,
     "M22.2 prompt-adaptive residency: recency-boosted prefill fill + fixed/elastic slot partition"),
    ("rmsnorm_fast", "LLADA3_NO_RMSNORM_FAST", True, True,
     "single Triton RMSNorm kernel fast path (M18)"),
    ("kda_graph", "LLADA3_NO_KDA_GRAPH", True, True,
     "per-layer decode CUDA graph for the 35 KDA layers (M15)"),
    ("mla_graph", "LLADA3_NO_MLA_GRAPH", True, True,
     "per-layer decode CUDA graph for the 7 MLA layers (M18b)"),
    ("mlp_aux_graph", "LLADA3_MLP_AUX_GRAPH", False, False,
     "per-layer decode graphs for gate + shared expert (M18a, opt-in)"),
    ("gidx_pin", "LLADA3_GIDX_PIN", False, False,
     "pinned staging for expert-graph slot index (M18a, opt-in)"),
    ("miss_overlap", "LLADA3_MISS_OVERLAP", False, False,
     "overlap hit-expert GEMV with miss disk reads (M15b, opt-in)"),
    ("prefill_w4_gemm", "LLADA3_NO_PREFILL_W4_GEMM", True, True,
     "grouped W4 GEMM for expert-major prefill MoE (M21.2; =1 falls back to unpack+linear)"),
    ("arena_split", "LLADA3_NO_ARENA_SPLIT", True, True,
     "allocate the packed arena as one tensor per layer instead of a single 27.6GB block (M21.2b)"),
    ("expert_tail_fuse", "LLADA3_EXPERT_TAIL_FUSE", False, False,
     "fuse weighted-sum + shared expert into the expert graph (M18a, opt-in)"),
    ("dec_splits", "LLADA3_DEC_SPLITS", 4, False,
     "split factor per expert record for decode miss reads"),
    ("read_workers", "LLADA3_READ_WORKERS", 8, False,
     "thread-pool workers for q4 record reads"),
    ("gemv_cfg", "LLADA3_GEMV_CFG", "64:1", False,
     "Triton W4 GEMV launch config block_k:num_warps inside expert graphs"),
    ("residency_fixed", "LLADA3_RESIDENCY_FIXED", 96, False,
     "M22.2 pinned (fixed) slots per layer after prefill; 0 disables the partition"),
    ("residency_recent", "LLADA3_RESIDENCY_RECENT", 32, False,
     "M22.2 recency boost: experts of the last N prompt tokens are ranked first at fill time"),
]


def _parse_int(env, name, default):
    v = env.get(name)
    if v is None:
        return int(default)
    try:
        return int(v)
    except (TypeError, ValueError):
        return int(default)


def _parse_gemv(env, name, default):
    raw = env.get(name, default)
    try:
        bk, nw = str(raw).split(":")
        return int(bk), int(nw)
    except Exception:  # noqa: BLE001
        bk, nw = str(default).split(":")
        return int(bk), int(nw)


@dataclass(frozen=True)
class RuntimeConfig:
    lm_head_w8: bool = True
    kda_w8: bool = True
    nonexpert_w8: bool = True
    adaptive_residency: bool = True
    rmsnorm_fast: bool = True
    kda_graph: bool = True
    mla_graph: bool = True
    mlp_aux_graph: bool = False
    gidx_pin: bool = False
    miss_overlap: bool = False
    prefill_w4_gemm: bool = True
    arena_split: bool = True
    expert_tail_fuse: bool = False
    dec_splits: int = 4
    read_workers: int = 8
    gemv_cfg: str = "64:1"
    residency_fixed: int = 96
    residency_recent: int = 32

    @property
    def gemv_block_k(self) -> int:
        return int(str(self.gemv_cfg).split(":")[0])

    @property
    def gemv_num_warps(self) -> int:
        return int(str(self.gemv_cfg).split(":")[1])

    @classmethod
    def from_env(cls, env: Optional[dict] = None) -> "RuntimeConfig":
        env = os.environ if env is None else env
        kw = {}
        for field, name, default, invert, _doc in SWITCHES:
            if isinstance(default, bool):
                if invert:  # NO_* switch: feature on unless env var is truthy
                    kw[field] = not _flag(env, name, False)
                else:
                    kw[field] = _flag(env, name, default)
            elif field == "gemv_cfg":
                bk, nw = _parse_gemv(env, name, default)
                kw[field] = f"{bk}:{nw}"
            else:
                kw[field] = _parse_int(env, name, default)
        return cls(**kw)

    def as_dict(self) -> dict:
        return asdict(self)

    def diff_from_defaults(self) -> dict:
        d = self.as_dict()
        base = RuntimeConfig()
        return {k: v for k, v in d.items() if getattr(base, k) != v}

    @staticmethod
    def table() -> str:
        lines = ["| 字段 | 环境变量 | 默认 | 说明 |", "|---|---|---|---|"]
        for field, name, default, invert, doc in SWITCHES:
            if isinstance(default, bool):
                if invert:
                    dflt = f"开（`{name}=1` 关闭）"
                else:
                    dflt = f"关（`{name}=1` 开启）"
            else:
                dflt = str(default)
            lines.append(f"| `{field}` | `{name}` | {dflt} | {doc} |")
        return "\n".join(lines)


def field_names():
    return [f.name for f in fields(RuntimeConfig)]
