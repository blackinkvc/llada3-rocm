"""M8 prefix state cache tests.

Pure-torch tests (no weights / GPU needed):
  - snapshot/restore deep-copies every layer state (later mutations never leak)
  - PrefixCache lookup (longest exact prefix of prompt[:-1], min length, LRU),
    dedupe, eviction and byte budget

GPU integration (skipped when q4 / weights unavailable):
  - restoring a snapshot of prompt[:k] and forwarding the suffix matches a
    full prefill (KDA recurrent/conv states + MLA KV, 6 layers incl. MLA)
  - ChatEngine reuses the cached prefix on the second turn (cached_tokens > 0)
    and produces the same greedy reply as a cold engine
"""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

SHARD_DIR = os.environ.get("LLADA3_SHARD_DIR", r"E:/LLaDA3-ROCm/weights/hf_bf16")
Q4_DIR = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")
META_DIR = os.environ.get("LLADA3_META_DIR", r"E:/LLaDA3-ROCm/weights/meta")


def _have_q4(*layers):
    return torch.cuda.is_available() and all(
        os.path.exists(os.path.join(Q4_DIR, f"layer_{L:02d}.q4")) for L in layers
    )


# --------------------------------------------------------------------------
# pure tests
# --------------------------------------------------------------------------
def _toy_cache(seen, ksize=8):
    from llada3_rocm.stream_model import TrackedCache
    from transformers.cache_utils import DynamicLayer

    c = TrackedCache()
    l0 = DynamicLayer()
    l0.keys = torch.arange(8, dtype=torch.float32).view(2, 4)
    l0.values = (torch.ones(2, 3), torch.zeros(2, 3), torch.full((2, 3), 2.0))
    l1 = DynamicLayer()
    l1.keys = torch.arange(4 * seen, dtype=torch.float32).view(1, 2, seen, 2)
    l1.values = torch.arange(3 * seen, dtype=torch.float32).view(1, 1, seen, 3)
    c.layers = [l0, l1]
    c.seen = seen
    return c


def test_snapshot_restore_isolation():
    from llada3_rocm.prefix_cache import restore_cache, snapshot_cache

    c = _toy_cache(5)
    orig_k1 = c.layers[1].keys.clone()
    orig_v0 = c.layers[0].values[0].clone()
    snap = snapshot_cache(c)
    assert snap["seen"] == 5 and snap["bytes"] > 0

    # mutate the source cache in place -> snapshot must be untouched
    c.layers[0].keys.add_(100.0)
    c.layers[0].values[0].fill_(-1.0)
    c.layers[1].keys.zero_()
    c.seen = 99

    r = restore_cache(snap)
    assert r.seen == 5
    assert torch.equal(r.layers[0].keys, torch.arange(8, dtype=torch.float32).view(2, 4))
    assert torch.equal(r.layers[0].values[0], orig_v0)
    assert isinstance(r.layers[0].values, tuple) and len(r.layers[0].values) == 3
    assert torch.equal(r.layers[1].keys, orig_k1)
    assert r.layers[1].keys.shape == (1, 2, 5, 2)

    # mutate the restored cache -> snapshot intact for the next restore
    r.layers[1].keys.fill_(7.0)
    r2 = restore_cache(snap)
    assert torch.equal(r2.layers[1].keys, orig_k1)


def test_prefix_cache_find_save_evict():
    from llada3_rocm.prefix_cache import PrefixCache

    pc = PrefixCache(max_entries=2, min_prefix=3, max_tokens=16, max_bytes=10**9)
    toks_a = [1, 2, 3, 4, 5]

    # refused saves: too short, seen mismatch, longer than max_tokens
    assert pc.save([1, 2], _toy_cache(2)) is None
    assert pc.save(toks_a, _toy_cache(4)) is None
    assert pc.save(list(range(20)), _toy_cache(20)) is None

    c5 = _toy_cache(5)
    snap_k1 = c5.layers[1].keys.clone()
    e_a = pc.save(toks_a, c5)
    assert e_a is not None and pc.has(toks_a) and not pc.has(toks_a + [6])
    assert pc.stats["saves"] == 1

    # find: entry tokens must be a prefix of prompt[:-1]
    hit = pc.find(toks_a + [9])
    assert hit is not None and hit["tokens"] == tuple(toks_a)
    assert pc.find(toks_a) is None  # prompt == cached tokens: no token left to prefill
    assert pc.find([1, 2, 3, 4, 8, 9]) is None  # diverges at position 4
    assert pc.find([1, 2, 3]) is None           # too short / no room for a suffix
    assert pc.stats["hits"] == 1 and pc.stats["misses"] == 3

    # restoring gives independent clones each time
    r1 = pc.restore(hit)
    assert r1.seen == 5 and torch.equal(r1.layers[1].keys, snap_k1)
    r1.layers[1].keys.fill_(0.0)
    r2 = pc.restore(hit)
    assert torch.equal(r2.layers[1].keys, snap_k1)

    # longest prefix wins (entries: a=5 tokens, b=7 tokens)
    toks_b = [1, 2, 3, 4, 5, 6, 7]
    pc.save(toks_b, _toy_cache(7))
    hit = pc.find(toks_b + [8])
    assert hit is not None and len(hit["tokens"]) == 7
    # duplicate save replaces instead of duplicating (still 2 entries)
    pc.save(toks_b, _toy_cache(7))
    assert len(pc.entries) == 2

    # LRU order is now [a, b]; saving c evicts a
    toks_c = [4, 5, 6, 7, 8]
    pc.save(toks_c, _toy_cache(5))
    assert len(pc.entries) == 2 and pc.stats["evicts"] == 1
    assert pc.has(toks_b) and pc.has(toks_c) and not pc.has(toks_a)


def test_prefix_cache_byte_budget():
    from llada3_rocm.prefix_cache import PrefixCache

    big = _toy_cache(5)
    # inflate one layer so the snapshot exceeds the budget
    big.layers[1].keys = torch.zeros(1000, 2, 5, 2)
    size = big.layers[1].keys.numel() * 4
    pc = PrefixCache(max_entries=4, min_prefix=3, max_bytes=size // 2)
    assert pc.save([1, 2, 3, 4, 5], big) is None
    assert len(pc.entries) == 0 and pc.stats["bytes"] == 0

    pc2 = PrefixCache(max_entries=4, min_prefix=3, max_bytes=size + 1024)
    e1 = pc2.save([1, 2, 3, 4, 5], big)
    assert e1 is not None and pc2.stats["bytes"] > 0
    e2 = pc2.save([5, 4, 3, 2, 1], big)
    assert e2 is not None
    # second snapshot would exceed the budget -> oldest evicted
    assert len(pc2.entries) == 1 and pc2.has([5, 4, 3, 2, 1])
    assert pc2.stats["bytes"] <= pc2.max_bytes


# --------------------------------------------------------------------------
# GPU integration
# --------------------------------------------------------------------------
def _build_rt(layers=6):
    from llada3_rocm.stream_model import StreamingLLaDA3

    return StreamingLLaDA3(shard_dir=SHARD_DIR, layer_limit=layers, q4_dir=Q4_DIR,
                           per_layer_cache=64, expert_cache=192,
                           resident_layers=True, packed_arena=True)


@pytest.mark.skipif(not _have_q4(2, 3, 4, 5), reason="q4 layers missing / no GPU")
def test_restore_equivalence_kda_mla():
    """Suffix forward from a restored snapshot matches a full prefill."""
    from llada3_rocm.prefix_cache import PrefixCache, restore_cache, snapshot_cache
    from llada3_rocm.stream_model import TrackedCache

    rt = _build_rt(6)
    ids = [678, 7706, 300, 11406, 341, 17, 355, 42, 99, 250, 1000, 77, 678, 7706]
    x = torch.tensor([ids], dtype=torch.long)

    h_full, c_full = rt.forward_step(x, TrackedCache())
    lg_full = rt.logits(h_full).float()[0]
    assert c_full.seen == len(ids)

    # at least one MLA layer (4-D KV with T == len(ids)) and KDA layers present
    mla = [i for i, l in enumerate(c_full.layers)
           if torch.is_tensor(l.keys) and l.keys.ndim == 4]
    assert mla, "expected an MLA layer within 6 layers"

    split = 5
    c_pre = TrackedCache()
    rt.forward_step(torch.tensor([ids[:split]], dtype=torch.long), c_pre)
    assert c_pre.seen == split
    snap = snapshot_cache(c_pre)
    assert snap["bytes"] > 0

    c_res = restore_cache(snap)
    assert c_res.seen == split
    h_suf, c_res = rt.forward_step(torch.tensor([ids[split:]], dtype=torch.long), c_res)
    assert c_res.seen == len(ids)
    for i in mla:
        assert c_res.layers[i].keys.shape == c_full.layers[i].keys.shape

    lg_suf = rt.logits(h_suf).float()[0]
    n_suffix = len(ids) - split
    diff = float((lg_full[-n_suffix:] - lg_suf).abs().max())
    scale = float(lg_full[-n_suffix:].abs().max())
    # bf16 GEMM tiling differs between a 14-token prefill and a 9-token suffix
    # prefill, so allow a few bf16 ulps; argmax must agree.
    assert diff <= max(0.5, 0.03 * scale), f"restored suffix logits differ: {diff} (scale {scale})"
    assert int(lg_full[-1].argmax()) == int(lg_suf[-1].argmax())

    # end-to-end through PrefixCache.find / restore
    pc = PrefixCache(max_entries=2, min_prefix=3)
    pc.save(ids[:split], c_pre)
    e = pc.find(ids + [1234])
    assert e is not None and len(e["tokens"]) == split
    c_pc = pc.restore(e)
    h_pc, _ = rt.forward_step(torch.tensor([ids[split:] + [1234]], dtype=torch.long), c_pc)
    h_ref, _ = rt.forward_step(torch.tensor([[1234]], dtype=torch.long), c_full)
    l_pc = rt.logits(h_pc).float()[0, -1]
    l_ref = rt.logits(h_ref).float()[0, -1]
    d2 = float((l_ref - l_pc).abs().max())
    assert d2 <= max(0.5, 0.03 * float(l_ref.abs().max())), f"one-token continuation mismatch: {d2}"
    assert int(l_ref.argmax()) == int(l_pc.argmax())


@pytest.mark.skipif(not (_have_q4(2, 3, 4, 5)
                         and os.path.exists(os.path.join(META_DIR, "chat_template.jinja"))),
                    reason="q4 / meta missing")
def test_engine_prefix_reuse_multiturn():
    from llada3_rocm.prefix_cache import PrefixCache
    from llada3_rocm.server import ChatEngine

    rt = _build_rt(6)
    pc = PrefixCache(max_entries=2, min_prefix=8)
    eng = ChatEngine(rt, meta_dir=META_DIR, prefix_cache=pc)
    msgs1 = [{"role": "user", "content": "The capital of France is"}]
    r1 = list(eng.stream_chat(msgs1, max_tokens=4, temperature=0.0, top_k=0))
    f1 = r1[-1]
    c1 = "".join(e["content"] for e in r1 if e["type"] == "delta")
    assert f1["type"] == "finish" and f1["cached_tokens"] == 0
    assert pc.stats["saves"] >= 1

    msgs2 = msgs1 + [{"role": "assistant", "content": c1},
                     {"role": "user", "content": "And of Germany?"}]
    r2 = list(eng.stream_chat(msgs2, max_tokens=4, temperature=0.0, top_k=0))
    f2 = r2[-1]
    c2 = "".join(e["content"] for e in r2 if e["type"] == "delta")
    assert f2["cached_tokens"] >= 8, f"expected prefix reuse, got {f2['cached_tokens']}"
    assert pc.stats["hits"] >= 1 and pc.stats["reused_tokens"] >= 8

    # cold reference (prefix cache disabled) must give the same greedy reply
    eng_b = ChatEngine(rt, meta_dir=META_DIR, prefix_cache=PrefixCache(enabled=False))
    r2b = list(eng_b.stream_chat(msgs2, max_tokens=4, temperature=0.0, top_k=0))
    f2b = r2b[-1]
    c2b = "".join(e["content"] for e in r2b if e["type"] == "delta")
    assert f2b["cached_tokens"] == 0
    assert c2 == c2b, (c2, c2b)


@pytest.mark.skipif(not (_have_q4(2, 3, 4, 5)
                         and os.path.exists(os.path.join(META_DIR, "chat_template.jinja"))),
                    reason="q4 / meta missing")
def test_engine_prefix_reuse_selfspec():
    from llada3_rocm.prefix_cache import PrefixCache
    from llada3_rocm.server import ChatEngine

    rt = _build_rt(6)
    pc = PrefixCache(max_entries=2, min_prefix=8)
    eng = ChatEngine(rt, meta_dir=META_DIR, engine="selfspec", width=4, prefix_cache=pc)
    msgs1 = [{"role": "user", "content": "The capital of France is"}]
    r1 = list(eng.stream_chat(msgs1, max_tokens=4, temperature=0.0, top_k=0))
    assert r1[-1]["type"] == "finish" and r1[-1]["cached_tokens"] == 0
    assert pc.stats["saves"] >= 1

    msgs2 = msgs1 + [{"role": "assistant", "content": "Paris"},
                     {"role": "user", "content": "And of Germany?"}]
    r2 = list(eng.stream_chat(msgs2, max_tokens=4, temperature=0.0, top_k=0))
    f2 = r2[-1]
    assert f2["type"] == "finish" and f2["cached_tokens"] >= 8
    assert pc.stats["hits"] >= 1


# --------------------------------------------------------------------------
# M10: snapshot storage (cpu / pinned / disk offload)
# --------------------------------------------------------------------------
def test_snapshot_offload_cpu():
    from llada3_rocm.prefix_cache import restore_cache, snapshot_cache

    c = _toy_cache(5)
    snap = snapshot_cache(c, device="cpu")
    assert snap["device"] == "cpu"
    # a plain CPU tensor (not CUDA) stays CPU
    assert not snap["layers"][0]["keys"].is_cuda

    # restore without an explicit device keeps the snapshot's own device
    r = restore_cache(snap)
    assert r.seen == 5
    assert torch.equal(r.layers[1].keys, torch.arange(4 * 5, dtype=torch.float32).view(1, 2, 5, 2))


def test_snapshot_offload_pinned():
    from llada3_rocm.prefix_cache import restore_cache, snapshot_cache

    c = _toy_cache(5)
    snap = snapshot_cache(c, device="pinned")
    assert snap["device"] == "pinned"
    # pinned memory is a CPU tensor (is_pinned may be False on some systems,
    # but it must not be on CUDA)
    assert not snap["layers"][0]["keys"].is_cuda
    r = restore_cache(snap)
    assert r.seen == 5


def test_prefix_cache_storage_cpu_budget():
    from llada3_rocm.prefix_cache import PrefixCache

    pc = PrefixCache(max_entries=2, min_prefix=3, storage="cpu")
    e = pc.save([1, 2, 3, 4, 5], _toy_cache(5))
    assert e is not None
    assert e["state"]["device"] == "cpu"
    assert pc.info()["storage"] == "cpu"
    r = pc.restore(e)
    assert r.seen == 5
    expect = torch.arange(4 * 5, dtype=torch.float32).view(1, 2, 5, 2).to(r.layers[1].keys.device)
    assert torch.equal(r.layers[1].keys, expect)


def test_prefix_cache_storage_disk(tmp_path):
    from llada3_rocm.prefix_cache import PrefixCache

    pc = PrefixCache(max_entries=2, min_prefix=3, storage="disk",
                     disk_dir=str(tmp_path))
    e = pc.save([1, 2, 3, 4, 5], _toy_cache(5))
    assert e is not None and e["disk_path"]
    assert pc.info()["storage"] == "disk"
    assert (tmp_path / f"prefix_{abs(hash(tuple([1, 2, 3, 4, 5]))) & 0x7fffffff:08x}.pt").exists() \
        or any(tmp_path.glob("prefix_*.pt"))
    # state is cleared off memory (kept on disk)
    assert e["state"]["layers"] == []
    r = pc.restore(e)
    assert r.seen == 5
    expect = torch.arange(4 * 5, dtype=torch.float32).view(1, 2, 5, 2).to(r.layers[1].keys.device)
    assert torch.equal(r.layers[1].keys, expect)


def test_prefix_cache_disk_evict_removes_file(tmp_path):
    from llada3_rocm.prefix_cache import PrefixCache

    pc = PrefixCache(max_entries=1, min_prefix=3, storage="disk",
                     disk_dir=str(tmp_path))
    pc.save([1, 2, 3, 4, 5], _toy_cache(5))
    files_before = list(tmp_path.glob("prefix_*.pt"))
    assert len(files_before) == 1
    pc.save([9, 8, 7, 6, 5], _toy_cache(5))  # evicts the first
    assert len(list(tmp_path.glob("prefix_*.pt"))) == 1


# --------------------------------------------------------------------------
# M9: arbitrary-length prefix reuse via intermediate checkpoints
# --------------------------------------------------------------------------
def test_checkpoint_every_saves_intermediate_prefixes():
    from llada3_rocm.prefix_cache import PrefixCache

    # checkpoint_every=4 with min_prefix=3: a 12-token prompt saved in chunks
    # of 4 yields checkpoints at lengths 4, 8, 12 (and the final prompt).
    pc = PrefixCache(max_entries=16, min_prefix=3, checkpoint_every=4)
    # simulate the chunked prefill helper: save after each 4-token chunk
    ids = list(range(12))
    for i in range(4, 13, 4):
        pc.save(ids[:i], _toy_cache(i))
    assert pc.stats["saves"] == 3
    # an intermediate prefix (length 8) is now reusable
    hit = pc.find(ids[:8] + [100, 101])
    assert hit is not None and len(hit["tokens"]) == 8
    # a longer prefix (length 12) is also reusable
    hit = pc.find(ids + [100, 101])
    assert hit is not None and len(hit["tokens"]) == 12


def test_checkpoint_every_zero_matches_m8():
    from llada3_rocm.prefix_cache import PrefixCache

    # checkpoint_every=0 preserves the M8 behaviour (only the final prompt)
    pc = PrefixCache(max_entries=16, min_prefix=3, checkpoint_every=0)
    assert pc.info()["checkpoint_every"] == 0


def test_prefill_checkpointed_chunks():
    """The engine's checkpointed prefill forwards in chunks and snapshots each."""
    from llada3_rocm.prefix_cache import PrefixCache
    from llada3_rocm.server import ChatEngine
    from llada3_rocm.stream_model import TrackedCache

    class FakeRT:
        def __init__(self):
            self.calls = []
        def forward_step(self, ids, cache):
            self.calls.append(ids.shape[1])
            cache.seen += ids.shape[1]
            return ids, cache
        def logits(self, h):
            return h

    rt = FakeRT()
    pc = PrefixCache(max_entries=16, min_prefix=1, checkpoint_every=4)
    # a minimal engine instance (no model/tokenizer needed for this path)
    eng = ChatEngine.__new__(ChatEngine)
    eng.rt = rt
    cache = TrackedCache()
    cache_ids = []
    suffix = list(range(10))
    h = eng._prefill_checkpointed(cache, cache_ids, suffix, pc)
    # 10 tokens in chunks of 4 -> chunks [4,4,2]
    assert rt.calls == [4, 4, 2]
    assert cache_ids == suffix
    # three checkpoints saved (lengths 4, 8, 10)
    assert pc.stats["saves"] == 3
    assert pc.has(list(range(4))) and pc.has(list(range(8))) and pc.has(list(range(10)))
