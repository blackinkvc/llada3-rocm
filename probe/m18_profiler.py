"""M18: torch.profiler on one AR decode step (CPU + GPU op table)."""
import os
import sys

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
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
    nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
    for _ in range(12):
        h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
        nxt = int(torch.argmax(rt.logits(h).float()[0, -1]))

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
        lg = rt.logits(h).float()[0, -1]
        nxt = int(torch.argmax(lg))

    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=35))
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=35))


if __name__ == "__main__":
    main()
