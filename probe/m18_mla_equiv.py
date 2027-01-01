"""M18 MLA-graph equivalence: long-prompt capacity growth, snapshot/restore,
and a multi-token (eager cat) step followed by single-token decode.

Run twice: default (MLA graph ON) vs LLADA3_NO_MLA_GRAPH=1, diff the output.
"""
import os
import sys

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402
from llada3_rocm.prefix_cache import snapshot_cache, restore_cache  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"


@torch.inference_mode()
def step(rt, ids, cache):
    h, cache = rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
    lg = rt.logits(h).float()[0, -1]
    return int(torch.argmax(lg)), float(lg.max()), cache


@torch.inference_mode()
def main():
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         resident_layers=True, packed_arena=True)
    print("mla_graphs", len(rt._mla_g), "on", rt.use_mla_layer_graph)
    # 200-token prompt -> first decode at L=200 must grow 128 -> 256
    base = [678, 7706, 300, 11406, 341, 264, 5248, 198, 323, 374]
    prompt = (base * 20)[:200]
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([prompt], dtype=torch.long), cache)
    nxt = int(torch.argmax(rt.logits(h).float()[0, -1]))
    toks = []
    for i in range(6):
        toks.append(nxt)
        nxt, lm, cache = step(rt, [nxt], cache)
        if i == 2:
            snap = snapshot_cache(cache)
            cache_b = restore_cache(snap)
            cache = cache_b
    print("TOKENS_A", toks, "MAX", round(lm, 3))
    caps = sorted({st["cap"] for st in rt._mla_g.values()}) if rt._mla_g else []
    print("CAPS_A", caps)

    # multi-token step (4 tokens at once -> official DynamicCache.update cat),
    # then single-token decode must copy the cache back into the static buffers
    ids4 = [toks[-1], 198, 33, 5402]
    h, cache = rt.forward_step(torch.tensor([ids4], dtype=torch.long), cache)
    nxt = int(torch.argmax(rt.logits(h).float()[0, -1]))
    toks_b = []
    for i in range(4):
        toks_b.append(nxt)
        nxt, lm2, cache = step(rt, [nxt], cache)
    print("TOKENS_B", toks_b, "MAX", round(lm2, 3))
    caps = sorted({st["cap"] for st in rt._mla_g.values()}) if rt._mla_g else []
    print("CAPS_B", caps)
    # snapshot after graph decode: layer shapes must equal seen length
    snap = snapshot_cache(cache)
    mla_lens = sorted(snap["layers"][i]["keys"].shape[-2] for i in (5, 11, 17, 23, 29, 35, 41))
    print("SNAP_SEEN", snap["seen"], "MLA_LENS", mla_lens)


if __name__ == "__main__":
    main()
