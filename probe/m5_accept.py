"""M5 acceptance run: 504-token prompt prefill -> long decode, full 42 layers.

One command that reproduces the M5 DoD numbers:
  TTFT (<=60s), decode tok/s (>=2), GB/token (<=0.5, target 0.35),
  hit rate (>=60%), GPU peak (<=40GB), long-context continuity, and dumps
  generated tokens + a JSON report.

Usage:
    python probe/m5_accept.py --new 128 --out C:/LLaDA3-ROCm/m5_accept.json
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import (  # noqa: E402
    DEFAULT_META_DIR,
    StreamingLLaDA3,
    TrackedCache,
)


def _host_peak_gb():
    """Peak working set of this process (Windows), GB; 0.0 elsewhere."""
    try:
        import ctypes
        from ctypes import wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = k32.GetCurrentProcess()
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wt.BOOL
        if not k32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return 0.0
        return round(pmc.PeakWorkingSetSize / 1e9, 2)
    except Exception:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--arena", choices=["packed", "bf16"], default="packed")
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--prompt-file", default=r"C:/LLaDA3-ROCm/prompt512.txt")
    ap.add_argument("--q4", default=os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18"))
    ap.add_argument("--out", default=r"C:/LLaDA3-ROCm/m5_accept.json")
    ap.add_argument("--no-prebuild-graphs", dest="prebuild_graphs",
                    action="store_false", default=True,
                    help="capture per-layer expert graphs lazily inside step 1")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(DEFAULT_META_DIR, "tokenizer.json"))
    with open(args.prompt_file, "r", encoding="utf-8") as f:
        ids = [int(x) for x in f.read().split()]
    print(f"prompt: {len(ids)} tokens from {args.prompt_file}", flush=True)

    t0 = time.time()
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=args.q4,
                         per_layer_cache=args.per_layer,
                         expert_cache=args.per_layer * 40,
                         resident_layers=True, release_after_layer=False,
                         packed_arena=(args.arena == "packed"))
    init_s = time.time() - t0
    print(f"[init] {init_s:.1f}s  gpu_alloc={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    s = rt.stats
    cache = TrackedCache()
    torch.cuda.synchronize()
    t0 = time.time()
    h, cache = rt.forward_step(torch.tensor([ids], dtype=torch.long), cache)
    last = rt.logits(h)[0, -1].float()
    next_id = int(torch.argmax(last))
    torch.cuda.synchronize()
    ttft = time.time() - t0
    prefill = dict(seconds=round(ttft, 2), hits=s.expert_hits, misses=s.expert_misses,
                   expert_gb=round(s.expert_bytes / 1e9, 2),
                   gpu_alloc_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
                   gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    print(f"[prefill {len(ids)} tok] {ttft:.2f}s  hits={s.expert_hits} misses={s.expert_misses} "
          f"expert_gb={s.expert_bytes/1e9:.2f}  gpu_peak={prefill['gpu_peak_gb']}GB", flush=True)

    out_ids = list(ids) + [next_id]
    warm_s = 0.0
    if args.prebuild_graphs:
        torch.cuda.synchronize()
        tw = time.time()
        ncap = rt.prebuild_expert_graphs()
        warm_s = time.time() - tw
        print(f"[warm] prebuilt {ncap} expert graphs in {warm_s:.2f}s", flush=True)
    steps = []  # (ms, hits, misses, mb)
    torch.cuda.synchronize()
    for step in range(args.new - 1):
        cur = out_ids[-1]
        h0, m0, b0 = s.expert_hits, s.expert_misses, s.expert_bytes
        t0 = time.time()
        h, cache = rt.forward_step(torch.tensor([[cur]], dtype=torch.long), cache)
        lg = rt.logits(h)[0, -1].float()
        nxt = int(torch.argmax(lg))
        torch.cuda.synchronize()
        dt = time.time() - t0
        out_ids.append(nxt)
        steps.append(dict(ms=round(dt * 1000, 1), hits=s.expert_hits - h0,
                          misses=s.expert_misses - m0,
                          mb=round((s.expert_bytes - b0) / 1e6, 1)))
        if (step + 1) % 16 == 0 or step == 0 or step == args.new - 2:
            print(f"  step {step+1:3d} ctx={len(ids)+step+1:4d}: {dt*1000:6.1f} ms "
                  f"hit+{s.expert_hits-h0} miss+{s.expert_misses-m0} "
                  f"read {(s.expert_bytes-b0)/1e6:6.1f} MB", flush=True)

    ms = [x["ms"] for x in steps]
    n_steps = len(steps)
    avg_s = sum(ms) / 1000.0 / n_steps
    tail = ms[-50:] if n_steps >= 50 else ms
    tail_s = sum(tail) / 1000.0 / len(tail)
    dec_hits = sum(x["hits"] for x in steps)
    dec_miss = sum(x["misses"] for x in steps)
    dec_gb = sum(x["mb"] for x in steps) / 1000.0
    gb_per_tok = dec_gb / n_steps
    snap = s.snapshot()
    gen_text = tok.decode(out_ids[len(ids):])
    report = dict(
        config=dict(per_layer=args.per_layer, arena=args.arena, prompt_tokens=len(ids),
                    new_tokens=args.new, final_context=len(out_ids)),
        init_s=round(init_s, 1),
        graph_warm_s=round(warm_s, 2),
        prefill=prefill,
        decode=dict(steps=n_steps, avg_ms=round(sum(ms) / n_steps, 1),
                    median_ms=round(statistics.median(ms), 1), min_ms=min(ms), max_ms=max(ms),
                    tok_s=round(1.0 / avg_s, 2), tail50_ms=round(sum(tail) / len(tail), 1),
                    tail50_tok_s=round(1.0 / tail_s, 2),
                    hit_rate=round(dec_hits / max(1, dec_hits + dec_miss), 4),
                    hits=dec_hits, misses=dec_miss, gb=round(dec_gb, 2),
                    gb_per_token=round(gb_per_tok, 3),
                    steps_detail=steps),
        stats=dict(elapsed_s=snap["elapsed_s"], total_gb=round(snap["gb_read"], 2),
                   total_hit_rate=round(snap["hit_rate"], 4),
                   gpu_alloc_gb=snap["gpu_alloc_gb"], gpu_peak_gb=snap["gpu_peak_gb"],
                   host_peak_gb=_host_peak_gb()),
        gen_ids=out_ids[len(ids):],
        gen_text=gen_text,
    )
    checks = {
        "ttft<=60s": ttft <= 60.0,
        "decode>=2tok/s": 1.0 / avg_s >= 2.0,
        "gb_per_token<=0.5": gb_per_tok <= 0.5,
        "gb_per_token<=0.35(target)": gb_per_tok <= 0.35,
        "hit_rate>=0.60": dec_hits / max(1, dec_hits + dec_miss) >= 0.60,
        "gpu<=40GB": snap["gpu_peak_gb"] <= 40.0,
        "host<=16GB": _host_peak_gb() <= 16.0,
    }
    report["checks"] = checks
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    print(f"\n[gen] {len(out_ids)-len(ids)} tokens, final ctx {len(out_ids)}")
    print(f"[text] {gen_text[:300]!r}")
    print(f"[decode] avg {sum(ms)/n_steps:.1f} ms ({1.0/avg_s:.2f} tok/s) median {statistics.median(ms):.1f} "
          f"min {min(ms):.1f} max {max(ms):.1f}  | last50 {report['decode']['tail50_ms']} ms "
          f"({report['decode']['tail50_tok_s']} tok/s)")
    print(f"[decode] hit {report['decode']['hit_rate']*100:.1f}% ({dec_hits}/{dec_hits+dec_miss})  "
          f"{gb_per_tok:.3f} GB/token  gpu_peak {snap['gpu_peak_gb']}GB  "
          f"host_peak {report['stats']['host_peak_gb']}GB")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"[saved] {args.out}", flush=True)
    assert all(v for k, v in checks.items() if "target" not in k), "acceptance check failed"


if __name__ == "__main__":
    main()
