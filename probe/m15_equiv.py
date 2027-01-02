"""M15 equivalence probe: greedy 12-token decode + prefix-restore continuation.

Run twice (LLADA3_NO_KDA_GRAPH=1 vs default) and compare the printed token ids.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402
from llada3_rocm.prefix_cache import snapshot_cache, restore_cache  # noqa: E402

Q4 = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")
PROMPT = [678, 7706, 300, 11406, 341]  # "The capital of France is"


@torch.inference_mode()
def main():
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         resident_layers=True, packed_arena=True)
    print(f"kda_graphs={len(rt._kda_g)} capture={rt.kda_graph_seconds:.2f}s "
          f"enabled={rt.use_kda_layer_graph}", flush=True)
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([PROMPT]), cache)
    logits = rt.logits(h).float()[0, -1]
    toks = []
    for i in range(12):
        nxt = int(torch.argmax(logits))
        toks.append(nxt)
        h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
        logits = rt.logits(h).float()[0, -1]
        if i == 5:
            snap = snapshot_cache(cache)
            cache2 = restore_cache(snap)  # new tensors -> wrapper must rebind cleanly
            cache_swap = cache
            cache = cache2
    toks2 = []
    for i in range(6):
        nxt = int(torch.argmax(logits))
        toks2.append(nxt)
        h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
        logits = rt.logits(h).float()[0, -1]
    print("TOKENS1", toks)
    print("TOKENS2", toks2)
    print("LAST_LOGIT_MAX", round(float(logits.max()), 4),
          "ARGMAX", int(torch.argmax(logits)))


if __name__ == "__main__":
    main()
