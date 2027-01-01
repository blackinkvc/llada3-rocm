"""M15 microbench: decode miss read latency vs split count / miss count (CPU only)."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import _Q4Reader  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
EB = 3317760
LAYER = 2


def main():
    path = os.path.join(Q4, f"layer_{LAYER:02d}.q4")
    reader = _Q4Reader(8)
    pinned = torch.empty(8 * EB, dtype=torch.uint8, pin_memory=True)
    rng = torch.Generator().manual_seed(0)
    experts = torch.randperm(512, generator=rng)[:8].tolist()
    for n in (1, 2, 3, 4, 8):
        for splits in (1, 2, 4, 8, 16):
            # warm page cache? layer q4 file is huge (1.7GB); reads are random experts,
            # do 6 reps and report median/mean
            ts = []
            for _ in range(6):
                step = -(-EB // splits)
                specs = []
                for j, e in enumerate(experts[:n]):
                    base, dst0 = e * EB, j * EB
                    for off in range(0, EB, step):
                        specs.append((base + off, dst0 + off, min(step, EB - off)))
                t0 = time.perf_counter()
                futs = reader.submit_ranges(path, specs, pinned)
                for f in futs:
                    f.result()
                ts.append(time.perf_counter() - t0)
            avg = sum(ts) / len(ts) * 1000
            print(f"n={n} splits={splits:2d} avg {avg:6.2f} ms  ({n*EB/1e6/(avg/1000)/1000:.2f} GB/s)", flush=True)


if __name__ == "__main__":
    main()
