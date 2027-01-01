"""M15 torch.profiler probe: kernel-level and CPU-op-level view of one AR decode step."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
PROMPT = [678, 7706, 300, 11406, 341]


@torch.inference_mode()
def main():
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         resident_layers=True, packed_arena=True)
    rt.prebuild_expert_graphs(sync=True)
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([PROMPT]), cache)
    logits = rt.logits(h).float()[0, -1]
    nxt = int(torch.argmax(logits))
    for _ in range(12):
        h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
        logits = rt.logits(h).float()[0, -1]
        nxt = int(torch.argmax(logits))
    torch.cuda.synchronize()
    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with profile(activities=acts) as prof:
        for _ in range(3):
            h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
            logits = rt.logits(h).float()[0, -1]
            nxt = int(torch.argmax(logits))
    torch.cuda.synchronize()
    ka = prof.key_averages()
    print("== sorted by CUDA time ==", flush=True)
    print(ka.table(sort_by="cuda_time_total", row_limit=40), flush=True)
    print("== sorted by CPU time ==", flush=True)
    print(ka.table(sort_by="cpu_time_total", row_limit=30), flush=True)


if __name__ == "__main__":
    main()
