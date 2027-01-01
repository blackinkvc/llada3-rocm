"""Profile one self-spec round (preview+verify) on 42 layers: per-phase GPU time."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache, import_official  # noqa: E402
from llada3_rocm import selfspec as ss  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
SHARD = r"E:/LLaDA3-ROCm/weights/hf_bf16"
PROMPT = [678, 7706, 300, 11406, 341]


def timed_layers(rt, cache, h, position_ids, mode, width, cap):
    M = import_official(rt.meta_dir)
    cos, sin = rt.model.rotary_emb(h, position_ids)
    state = {"kda": {}, "mla": {}} if mode == "verify" else None
    ev = []
    marks = []
    for i, layer in enumerate(rt.layers):
        res = h
        x = layer.input_layernorm(h)
        attn = layer.attention
        ev.append(("attn_start", i, torch.cuda.Event(enable_timing=True)))
        ev[-1][2].record()
        if layer.attention_layer_type == "attention":
            ck, cv = ss._cache_mla(cache, i)
            if mode == "preview":
                y = ss._mla_preview_layer(attn, x, cos, sin, (ck, cv), M)
            else:
                y, ks, vs = ss._mla_verify_layer(attn, x, cos, sin, (ck, cv), M)
                state["mla"][i] = (ks, vs)
        else:
            rs, cs = ss._cache_kda(cache, i)
            if mode == "preview":
                y = ss._kda_preview_layer(attn, x, rs, cs, i, rt)
            else:
                y, rec_snaps, conv_snaps = ss._kda_verify_layer(attn, x, rs, cs)
                state["kda"][i] = (rec_snaps, conv_snaps)
        ev.append(("attn_end", i, torch.cuda.Event(enable_timing=True))); ev[-1][2].record()
        h = res + y
        res = h
        x = layer.post_attention_layernorm(h)
        if cap is not None and mode == "preview" and hasattr(layer.mlp, "_m3_layer_idx"):
            y = ss._capped_moe(rt, layer.mlp, x, cap)
        else:
            out = layer.mlp(x)
            y = out[0] if isinstance(out, tuple) else out
        ev.append(("mlp_end", i, torch.cuda.Event(enable_timing=True))); ev[-1][2].record()
        h = res + y.to(res.device)
    h = rt.model.norm(h)
    torch.cuda.synchronize()
    sums = {"attn": 0.0, "mlp": 0.0, "kda_attn": 0.0, "mla_attn": 0.0}
    for k in range(0, len(ev), 3):
        i = ev[k][1]
        dt_a = ev[k][2].elapsed_time(ev[k + 1][2])
        dt_m = ev[k + 1][2].elapsed_time(ev[k + 2][2])
        t = rt.layers[i].attention_layer_type
        sums["attn"] += dt_a
        sums["kda_attn" if t != "attention" else "mla_attn"] += dt_a
        sums["mlp"] += dt_m
    return h, state, sums


@torch.inference_mode()
def main():
    rt = StreamingLLaDA3(shard_dir=SHARD, layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         expert_cache=64, resident_layers=True, packed_arena=True)
    cache = TrackedCache()
    rt.forward_step(torch.tensor([PROMPT[:-1]]), cache)
    pending = PROMPT[-1]
    width = 8
    for it in range(3):
        # preview
        rt.moe_prof = {}
        st0 = rt.stats.snapshot()
        t0 = time.time()
        ids = torch.full((1, width), 156894, dtype=torch.long, device=rt.device)
        ids[0, 0] = pending
        h = rt.model.word_embeddings(ids)
        pos = torch.arange(cache.seen, cache.seen + width, device=rt.device).unsqueeze(0)
        ph, _, sums_p = timed_layers(rt, cache, h, pos, "preview", width, None)
        torch.cuda.synchronize()
        t1 = time.time()
        st1 = rt.stats.snapshot()
        d_ids, q = ss.draft_from_preview(rt, ph, greedy=True)
        prof_p = rt.moe_prof
        rt.moe_prof = {}
        # verify
        inp = torch.cat([torch.tensor([[pending]], device=rt.device), d_ids.view(1, -1)], dim=1)
        h2 = rt.model.word_embeddings(inp)
        pos2 = torch.arange(cache.seen, cache.seen + width, device=rt.device).unsqueeze(0)
        vh, state, sums_v = timed_layers(rt, cache, h2, pos2, "verify", width, None)
        torch.cuda.synchronize()
        t2 = time.time()
        st2 = rt.stats.snapshot()
        vlog = rt.logits(vh).float()[0]
        a, seq = ss.accept_verify(vlog, d_ids, q, greedy=True)
        torch.cuda.synchronize()
        t3 = time.time()
        ss.commit_verify(cache, state, 1 + a)
        torch.cuda.synchronize()
        t4 = time.time()
        print(f"[it{it}] preview {1000*(t1-t0):.0f}ms  verify {1000*(t2-t1):.0f}ms  accept {1000*(t3-t2):.0f}ms "
              f"commit {1000*(t4-t3):.0f}ms  a={a}", flush=True)
        print(f"   preview layers { {k: round(v) for k,v in sums_p.items()} }", flush=True)
        print(f"   verify  layers { {k: round(v) for k,v in sums_v.items()} }", flush=True)
        print(f"   preview read {st1['gb_read']-st0['gb_read']:.2f}GB miss {st1['expert_misses']-st0['expert_misses']} "
              f"| verify read {st2['gb_read']-st1['gb_read']:.2f}GB miss {st2['expert_misses']-st1['expert_misses']}",
              flush=True)
        print("   prof preview", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in prof_p.items()}, flush=True)
        print("   prof verify ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rt.moe_prof.items()}, flush=True)
        pending = int(seq[-1])


if __name__ == "__main__":
    main()
