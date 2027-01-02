"""M21.2 prefill equivalence probe.

Runs the 504-token prompt (`prompt512.txt`) through one full prefill, then
greedy-decodes 8 tokens from the cache.  Run twice:

  python probe/m21_prefill_equiv.py                     # default: grouped W4 GEMM (M21.2)
  LLADA3_NO_PREFILL_W4_GEMM=1 python probe/m21_prefill_equiv.py   # old unpack + F.linear

and compare TOK_IDS / LOGIT lines.  Also prints prefill wall time and the
first-32 top logit values (rounded) as a numeric fingerprint.
"""
import os
import sys
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.runtime_config import DEFAULT_Q4_DIR  # noqa: E402
from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402


@torch.inference_mode()
def main():
    prompt_file = os.environ.get("M21_PROMPT", r"C:/LLaDA3-ROCm/prompt512.txt")
    with open(prompt_file, "r", encoding="utf-8") as f:
        ids = [int(x) for x in f.read().split()]
    nb = 8
    if len(sys.argv) > 1:
        nb = int(sys.argv[1])
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=DEFAULT_Q4_DIR, per_layer_cache=208,
                         expert_cache=208 * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    print(f"rc: prefill_w4_gemm={rt.rc.prefill_w4_gemm} q4={DEFAULT_Q4_DIR} "
          f"prompt_tokens={len(ids)} use_w4={rt._prefill_w4_enabled(rt.arena)}", flush=True)
    with torch.inference_mode():
        cache = TrackedCache()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        h, cache = rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
        t1 = time.perf_counter()
        lg = rt.logits(h).float()[0, -1]
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        print(f"prefill_s {t1 - t0:.3f}  logits_s {t2 - t1:.3f}", flush=True)
        top = torch.topk(lg, 8)
        print("TOPVAL", [round(float(x), 3) for x in top.values])
        print("TOPIDX", [int(x) for x in top.indices])
        toks = []
        nxt = int(torch.argmax(lg))
        for _ in range(nb):
            toks.append(nxt)
            h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
            lg = rt.logits(h).float()[0, -1]
            nxt = int(torch.argmax(lg))
        print("TOK_IDS", toks, flush=True)
        print("LAST_LOGIT_MAX", round(float(lg.max()), 4), "ARGMAX", int(torch.argmax(lg)))


if __name__ == "__main__":
    main()
