# -*- coding: utf-8 -*-
"""M0 环境探针：ROCm / torch / 设备 / triton / fla / bf16 矩阵乘冒烟。

用法（用已有 ROCm venv 的 python 运行，只读检查、不安装任何东西）：
    "C:\\Users\\pamphile\\AI\\ComfyUI\\venv\\Scripts\\python.exe" probe\\m0_probe.py
输出 JSON，可直接重定向进 logs/m0_probe.json。
"""
from __future__ import annotations

import importlib.util
import json
import platform
import sys
import time


def main() -> None:
    info: dict = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
    }

    try:
        import torch

        def _timeit(fn, warmup=3, iters=10):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / iters

        info["torch"] = torch.__version__
        info["torch_hip"] = getattr(torch.version, "hip", None)
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            p = torch.cuda.get_device_properties(0)
            info["device"] = p.name
            info["gfx_arch"] = getattr(p, "gcnArchName", None)
            info["total_memory_GB"] = round(p.total_memory / 2**30, 2)
            info["multi_processor_count"] = int(p.multi_processor_count)
            try:
                free, total = torch.cuda.mem_get_info()
                info["mem_get_info_free_GB"] = round(free / 2**30, 2)
                info["mem_get_info_total_GB"] = round(total / 2**30, 2)
            except Exception as exc:  # noqa: BLE001
                info["mem_get_info_err"] = repr(exc)

            # bf16 / fp16 矩阵乘冒烟 + 吞吐（4096^2）
            for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
                try:
                    n = 4096
                    a = torch.randn(n, n, dtype=dt, device="cuda")
                    b = torch.randn(n, n, dtype=dt, device="cuda")
                    dt_s = _timeit(lambda: torch.matmul(a, b), warmup=2, iters=6)
                    tflops = 2 * n**3 / dt_s / 1e12
                    out = torch.matmul(a, b)
                    info[f"matmul_{dt_name}"] = {
                        "n": n,
                        "ms": round(dt_s * 1e3, 3),
                        "TFLOPS": round(tflops, 2),
                        "dtype": str(out.dtype),
                        "finite": bool(torch.isfinite(out).all()),
                    }
                    del a, b, out
                    torch.cuda.empty_cache()
                except Exception as exc:  # noqa: BLE001
                    info[f"matmul_{dt_name}_err"] = repr(exc)

            # 显存拷贝带宽（GB/s）
            try:
                x = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
                y = torch.empty_like(x)
                dt_s = _timeit(lambda: y.copy_(x), warmup=2, iters=6)
                info["copy_bandwidth_GBs"] = round(2 * x.numel() / dt_s / 1e9, 1)
                del x, y
                torch.cuda.empty_cache()
            except Exception as exc:  # noqa: BLE001
                info["copy_bandwidth_err"] = repr(exc)

            # 单 token 专家形状的 GEMM（M=1, K=2560, N=768）：每次要读 3.9MB 权重
            try:
                x = torch.randn(1, 2560, dtype=torch.bfloat16, device="cuda")
                w = torch.randn(768, 2560, dtype=torch.bfloat16, device="cuda")
                dt_s = _timeit(lambda: torch.nn.functional.linear(x, w), warmup=10, iters=200)
                info["gemm_M1_2560x768"] = {
                    "us": round(dt_s * 1e6, 1),
                    "implied_weight_GBs": round(w.numel() * 2 / dt_s / 1e9, 1),
                }
                # 一次 9 专家（重路由）的小批量循环延迟
                xs = torch.randn(9, 2560, dtype=torch.bfloat16, device="cuda")
                ws = torch.randn(9, 768, 2560, dtype=torch.bfloat16, device="cuda")
                dt_s = _timeit(
                    lambda: [torch.nn.functional.linear(xs[i : i + 1], ws[i]) for i in range(9)],
                    warmup=10,
                    iters=200,
                )
                info["gemm_9xM1_2560x768"] = {"us": round(dt_s * 1e6, 1)}
                del x, w, xs, ws
                torch.cuda.empty_cache()
            except Exception as exc:  # noqa: BLE001
                info["gemm_M1_err"] = repr(exc)

    except Exception as exc:  # noqa: BLE001
        info["torch_err"] = repr(exc)

    info["triton_installed"] = importlib.util.find_spec("triton") is not None
    info["fla_installed"] = importlib.util.find_spec("fla") is not None
    for mod in ("transformers", "safetensors", "einops", "huggingface_hub", "numpy"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "ok")
        except Exception as exc:  # noqa: BLE001
            info[f"{mod}_err"] = repr(exc)

    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
