"""Find which ops dominate host time inside the M21.2 prefill (profiler, shapes on)."""
import os
import sys
from collections import defaultdict

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from llada3_rocm.runtime_config import DEFAULT_Q4_DIR  # noqa: E402
from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402


@torch.inference_mode()
def main():
    with open(r"C:/LLaDA3-ROCm/prompt512.txt", "r", encoding="utf-8") as f:
        ids = [int(x) for x in f.read().split()]
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=DEFAULT_Q4_DIR, per_layer_cache=208,
                         expert_cache=208 * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    with torch.inference_mode():
        # warm up (fills caches/arena)
        for _ in range(2):
            c = TrackedCache()
            rt.forward_step(torch.tensor([ids], dtype=torch.long), c)
            torch.cuda.synchronize()
        c = TrackedCache()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=True) as prof:
            h, _ = rt.forward_step(torch.tensor([ids], dtype=torch.long), c)
            _ = rt.logits(h)[0, -1].float()
            torch.cuda.synchronize()
    agg = defaultdict(lambda: [0, 0.0, 0.0])  # count, cpu_us, dev_us
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CPU and ev.name in (
                "aten::copy_", "aten::mm", "aten::silu", "aten::mul", "aten::lift_fresh",
                "aten::to", "aten::_to_copy"):
            shape = ""
            try:
                if ev.input_shapes:
                    shape = str([tuple(s) for s in ev.input_shapes])[:90]
            except Exception:
                pass
            key = (ev.name, shape)
            a = agg[key]
            a[0] += 1
            a[1] += ev.self_cpu_time_total
            a[2] += getattr(ev, "self_device_time_total", 0.0) or 0.0
    print(f"{'op':<16}{'n':>6}{'cpu_ms':>9}{'dev_ms':>9}  shapes")
    for (name, shape), (n, cpu, dev) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:20]:
        print(f"{name:<16}{n:>6}{cpu/1000:>9.1f}{dev/1000:>9.1f}  {shape}")


if __name__ == "__main__":
    main()
