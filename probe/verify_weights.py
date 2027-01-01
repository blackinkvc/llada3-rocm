"""Weights integrity manifest + content checks for the M5 stack.

Modes
-----
build   Hash the q4 layer files (full SHA-256) and sample the E: BF16 shards
        (size + 1MB SHA-256 at head/mid/tail), write ``weights_manifest.json``.
check   Recompute and diff against the manifest (detects silent corruption /
        truncated re-downloads; exit code 1 on any mismatch).
content Compare ``--samples`` (layer, expert) records against the official BF16
        shards: unpacked q4 vs original weight relative error (checks the q4
        files were derived from these exact official weights, layout correct).

Usage:
    python probe/verify_weights.py build  --out C:/LLaDA3-ROCm/weights_manifest.json
    python probe/verify_weights.py check  --manifest C:/LLaDA3-ROCm/weights_manifest.json
    python probe/verify_weights.py content --samples 8
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

Q4_DIR = r"C:/LLaDA3-ROCm/q4"
SHARD_DIR = r"E:/LLaDA3-ROCm/weights/hf_bf16"
META_DIR = r"E:/LLaDA3-ROCm/weights/meta"
SAMPLE_BYTES = 1 << 20  # 1MB per sampled chunk


def _sha256_file(path, chunk=16 << 20):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def _sha256_range(path, offset, length):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(offset)
        left = length
        while left > 0:
            b = f.read(min(1 << 20, left))
            if not b:
                raise IOError(f"short read {path}@{offset}")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def _q4_files(q4_dir):
    name = os.path.join(q4_dir, "meta.json")
    sizes = {}
    for fn in sorted(os.listdir(q4_dir)):
        if fn.startswith("layer_") and fn.endswith(".q4"):
            p = os.path.join(q4_dir, fn)
            sizes[fn] = os.path.getsize(p)
    return name, sizes


def _shard_names(shard_dir):
    return sorted(f for f in os.listdir(shard_dir) if f.endswith(".safetensors"))


def _sample_offsets(size):
    if size <= 3 * SAMPLE_BYTES:
        return [0]
    return [0, (size - SAMPLE_BYTES) // 2, size - SAMPLE_BYTES]


def build(args):
    t0 = time.time()
    man = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "q4": {}, "bf16_shards": {}}
    meta_path, files = _q4_files(args.q4_dir)
    if not files:
        raise SystemExit(f"no q4 files under {args.q4_dir}")
    with open(meta_path, "rb") as f:
        man["q4_meta_sha256"] = hashlib.sha256(f.read()).hexdigest()
    total = 0
    for i, (fn, size) in enumerate(files.items()):
        p = os.path.join(args.q4_dir, fn)
        t = time.time()
        digest, n = _sha256_file(p)
        total += n
        man["q4"][fn] = {"size": size, "sha256": digest}
        print(f"[q4 {i+1:2d}/{len(files)}] {fn} {size/1e9:.2f}GB {time.time()-t:.1f}s", flush=True)
    print(f"q4 total {total/1e9:.1f}GB in {time.time()-t0:.1f}s", flush=True)

    for i, fn in enumerate(_shard_names(args.shard_dir)):
        p = os.path.join(args.shard_dir, fn)
        size = os.path.getsize(p)
        chunks = [{"off": off, "len": min(SAMPLE_BYTES, size - off),
                   "sha256": _sha256_range(p, off, min(SAMPLE_BYTES, size - off))}
                  for off in _sample_offsets(size)]
        man["bf16_shards"][fn] = {"size": size, "chunks": chunks}
        print(f"[shard {i+1}] {fn} {size/1e9:.2f}GB chunks={len(chunks)}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
    print(f"[saved] {args.out}  ({time.time()-t0:.0f}s)", flush=True)


def check(args):
    with open(args.manifest, "r", encoding="utf-8") as f:
        man = json.load(f)
    bad = 0
    meta_path, files = _q4_files(args.q4_dir)
    with open(meta_path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != man["q4_meta_sha256"]:
            print("[DIFF] q4/meta.json changed")
            bad += 1
    for fn, info in man["q4"].items():
        p = os.path.join(args.q4_dir, fn)
        if not os.path.exists(p):
            print(f"[MISSING] {fn}")
            bad += 1
            continue
        sz = os.path.getsize(p)
        if sz != info["size"]:
            print(f"[SIZE] {fn}: {sz} != {info['size']}")
            bad += 1
            continue
        if args.fast:
            continue  # size-only quick pass
        if _sha256_file(p)[0] != info["sha256"]:
            print(f"[HASH] {fn} content changed")
            bad += 1
    for fn, info in man["bf16_shards"].items():
        p = os.path.join(args.shard_dir, fn)
        if not os.path.exists(p):
            print(f"[MISSING] shard {fn}")
            bad += 1
            continue
        if os.path.getsize(p) != info["size"]:
            print(f"[SIZE] shard {fn}")
            bad += 1
            continue
        for c in info["chunks"]:
            if _sha256_range(p, c["off"], c["len"]) != c["sha256"]:
                print(f"[HASH] shard {fn} @{c['off']} changed")
                bad += 1
    print(f"[check] {'OK - all files match manifest' if bad == 0 else f'{bad} mismatches'}")
    raise SystemExit(0 if bad == 0 else 1)


def content(args):
    import torch
    from llada3_rocm.weights import ShardedWeights
    from llada3_rocm import quant as Q

    layout = Q.load_layout(args.q4_dir)
    sw = ShardedWeights(args.meta_dir, shard_dir=args.shard_dir)
    pairs = []
    g = torch.Generator().manual_seed(7)
    layers = list(range(2, 42))
    while len(pairs) < args.samples:
        L = layers[int(torch.randint(len(layers), (1,), generator=g))]
        e = int(torch.randint(512, (1,), generator=g))
        if (L, e) not in pairs:
            pairs.append((L, e))
    print(f"[content] sampling {len(pairs)} experts from official BF16 shards", flush=True)
    rows = []
    worst = 0.0
    for L, e in pairs:
        path = Q.q4_layer_path(args.q4_dir, L)
        rec = Q.read_expert_record(path, e, layout)
        dq = Q.dequant_expert_from_record(rec, layout, dtype=torch.float32)
        per = {}
        for m in layout["matrices"]:
            key = f"model.layers.{L}.mlp.experts.{e}.{m['name']}.weight"
            w = sw.tensor(key).float()
            d = dq[m["name"]]
            rel = float(d.sub(w).norm() / w.norm())
            rms = float(d.pow(2).mean().sqrt() / w.pow(2).mean().sqrt())
            per[m["name"]] = {"rel_l2": round(rel, 5), "rms_ratio": round(rms, 4)}
            worst = max(worst, rel)
        rows.append({"layer": L, "expert": e, **per})
        print(f"  L{L:02d} e{e:3d}: " + "  ".join(
            f"{k}: rel {v['rel_l2']:.4f} rms {v['rms_ratio']:.3f}" for k, v in per.items()), flush=True)
    print(f"[content] worst rel_l2 = {worst:.5f}  ({'OK' if worst < 0.25 else 'SUSPICIOUS'})")
    if args.content_out:
        with open(args.content_out, "w", encoding="utf-8") as f:
            json.dump({"samples": rows, "worst_rel_l2": worst}, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "check", "content"])
    ap.add_argument("--q4-dir", default=Q4_DIR)
    ap.add_argument("--shard-dir", default=SHARD_DIR)
    ap.add_argument("--meta-dir", default=META_DIR)
    ap.add_argument("--out", default=r"C:/LLaDA3-ROCm/weights_manifest.json")
    ap.add_argument("--manifest", default=r"C:/LLaDA3-ROCm/weights_manifest.json")
    ap.add_argument("--fast", action="store_true", help="check: sizes only, skip q4 re-hash")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--content-out", default=r"C:/LLaDA3-ROCm/q4_content_check.json")
    args = ap.parse_args()
    {"build": build, "check": check, "content": content}[args.mode](args)


if __name__ == "__main__":
    main()
