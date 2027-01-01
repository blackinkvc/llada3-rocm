"""Stage-2 microbenchmarks on the packed-arena resident runtime (no profiler).

Times each decode-step building block with CUDA events so the sum can be
compared against the measured 265ms step: expert unpack, expert MLP, router
gate (+topk sync), shared_experts, attention layer, lm_head, embed.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from llada3_rocm.stream_model import (  # noqa: E402
    DEFAULT_META_DIR,
    StreamingLLaDA3,
    TrackedCache,
    _quant,
)
from llada3_rocm import quant as Q  # noqa: E402


def bench(fn, n=200, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    ids = tok.encode("The capital of France is").ids
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=r"C:/LLaDA3-ROCm/q4", per_layer_cache=208,
                         expert_cache=208 * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
    nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
    for _ in range(12):
        h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))

    dev = rt.device
    li = 2  # a MoE layer
    slot = rt.arena.lookup(li, next(iter(rt.arena.by_layer[li])))
    raw = rt.arena.slot_view(li)[slot]
    flat = torch.randn(1, 2560, dtype=torch.bfloat16, device=dev) * 0.1

    t_unpack = bench(lambda: rt._unpack_raw_to_scratch(raw))
    rt._unpack_raw_to_scratch(raw)
    sc = rt._ensure_packed_scratch()
    wg, wu, wd = sc

    def mlp_regs():
        gate = F.silu(F.linear(flat, wg))
        up = F.linear(flat, wu)
        gate = gate.clamp(max=7.0)
        up = up.clamp(min=-7.0, max=7.0)
        return F.linear(gate * up, wd)

    t_mlp = bench(mlp_regs)
    lim = rt.layers[li].mlp.expert_swiglu_limit
    t_all = bench(lambda: rt._packed_expert_mlp(li, slot, flat, lim))

    layer = rt.layers[li]
    x = torch.randn(1, 1, 2560, dtype=torch.bfloat16, device=dev) * 0.1
    gate_mod = layer.mlp.gate

    def gate_fn():
        return gate_mod(x)

    t_gate = bench(gate_fn)
    gi, gw, gr = gate_mod(x)

    def gate_topk_sync():
        a, b, c = gate_mod(x)
        idx = a.cpu().numpy()
        return idx

    t_gate_sync = bench(gate_topk_sync, n=100)
    t_shared = bench(lambda: layer.mlp.shared_experts(x))

    def attn_ln():
        return layer.input_layernorm(x)

    t_ln = bench(attn_ln)

    # full step
    def step():
        hh, cc = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
        return hh

    t_step_gpu = bench(step, n=10, warm=3)
    h = rt.logits(torch.randn(1, 1, 2560, dtype=torch.bfloat16, device=dev) * 0.1)
    hx = torch.randn(1, 1, 2560, dtype=torch.bfloat16, device=dev) * 0.1
    t_lm = bench(lambda: rt.logits(hx))
    emb = rt.model.word_embeddings
    t_emb = bench(lambda: emb(torch.tensor([[nxt]], device=dev)))

    print(f"[micro] step (cuda-event span) {t_step_gpu:.1f} ms", flush=True)
    print(f"[micro] unpack 3 mats: {t_unpack*1000:.1f} us", flush=True)
    print(f"[micro] mlp (3 mm + elem): {t_mlp*1000:.1f} us", flush=True)
    print(f"[micro] unpack+mlp (per expert): {t_all*1000:.1f} us  x320 = {t_all*320:.1f} ms/step", flush=True)
    print(f"[micro] gate router: {t_gate*1000:.1f} us  x40 = {t_gate*40:.1f} ms", flush=True)
    print(f"[micro] gate+topk sync(cpu): {t_gate_sync*1000:.1f} us  x40 = {t_gate_sync*40:.1f} ms", flush=True)
    print(f"[micro] shared_experts: {t_shared*1000:.1f} us  x40 = {t_shared*40:.1f} ms", flush=True)
    print(f"[micro] input_layernorm: {t_ln*1000:.1f} us", flush=True)
    print(f"[micro] lm_head: {t_lm:.2f} ms", flush=True)
    print(f"[micro] embed: {t_emb*1000:.1f} us", flush=True)


if __name__ == "__main__":
    main()
