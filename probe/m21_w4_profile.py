"""M21.2 wall breakdown of the grouped-W4 prefill path (CUDA events around the
grouped GEMM batches + host timers around the surrounding bookkeeping)."""
import os
import sys
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.runtime_config import DEFAULT_Q4_DIR  # noqa: E402
from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402
from llada3_rocm import quant as _quant  # noqa: E402


@torch.inference_mode()
def main():
    with open(r"C:/LLaDA3-ROCm/prompt512.txt", "r", encoding="utf-8") as f:
        ids = [int(x) for x in f.read().split()]
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=DEFAULT_Q4_DIR, per_layer_cache=208,
                         expert_cache=208 * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    for _ in range(2):
        c = TrackedCache()
        rt.forward_step(torch.tensor([ids], dtype=torch.long), c)
        torch.cuda.synchronize()

    stats = dict(n_run=0, n_batch=0, n_experts=0, gpu_ms=0.0, host_run_ms=0.0,
                 tensor_ms=0.0, n_tensors=0, gemm_calls=0)
    orig_run = rt._prefill_w4_run
    orig_batch = rt._prefill_w4_batch

    def run_wrap(rec_u8, rec_f16, slots, starts, ends, max_r, xs, lim, out):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        r = orig_run(rec_u8, rec_f16, slots, starts, ends, max_r, xs, lim, out)
        e1.record()
        stats["host_run_ms"] += (time.perf_counter() - t0) * 1000
        stats.setdefault("_ev", []).append((e0, e1, int(slots.numel()), max_r))
        return r

    def batch_wrap(experts, slot_of, span, dev):
        t0 = time.perf_counter()
        r = orig_batch(experts, slot_of, span, dev)
        stats["tensor_ms"] += (time.perf_counter() - t0) * 1000
        stats["n_tensors"] += 1
        return r

    rt._prefill_w4_run = run_wrap
    rt._prefill_w4_batch = batch_wrap
    orig_gemm = _quant.gpu_w4_grouped_gemm

    def gemm_wrap(*a, **kw):
        stats["gemm_calls"] += 1
        return orig_gemm(*a, **kw)

    _quant.gpu_w4_grouped_gemm = gemm_wrap

    c = TrackedCache()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    h, _ = rt.forward_step(torch.tensor([ids], dtype=torch.long), c)
    _ = rt.logits(h)[0, -1].float()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) * 1000
    evs = stats.pop("_ev")
    gpu = 0.0
    for e0, e1, ne, mx in evs:
        gpu += e0.elapsed_time(e1)
        stats["n_batch"] += 1
        stats["n_experts"] += ne
    stats["gpu_ms"] = gpu
    stats["n_run"] = len(evs)
    print(f"wall_ms {wall:.0f}")
    for k, v in stats.items():
        print(f"  {k:<14} {v:.1f}" if isinstance(v, float) else f"  {k:<14} {v}")


if __name__ == "__main__":
    main()
