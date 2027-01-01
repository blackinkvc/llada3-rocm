"""Move Ollama models other than the kept family to an archive directory.

Keeps the manifests-v2 entries whose relative path contains ``--keep`` (and
every blob they reference) in place; moves all other manifests / v1 manifests
and all unreferenced blobs to ``--dst`` preserving relative paths.  Nothing is
deleted.  Run with Ollama stopped.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys


def digests_of(j: dict) -> list[str]:
    out = []
    for l in j.get("layers", []):
        if isinstance(l, dict) and l.get("digest"):
            out.append("sha256-" + l["digest"].split(":")[-1])
    c = j.get("config")
    if isinstance(c, dict) and c.get("digest"):
        out.append("sha256-" + c["digest"].split(":")[-1])
    return out


def move_file(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    size = os.path.getsize(src)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        os.remove(src)
        return
    shutil.copyfile(src, dst)
    if os.path.getsize(dst) != size:
        raise IOError(f"size mismatch after copy: {src}")
    os.remove(src)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollama-models", default=r"C:/Users/pamphile/.ollama/models")
    ap.add_argument("--keep", default="huihui-qwen3.5-35b-a3b-abliterated")
    ap.add_argument("--dst", default=r"E:/ollama-archive")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    root = args.ollama_models
    bdir = os.path.join(root, "blobs")
    blobs = {os.path.basename(p): os.path.getsize(p) for p in glob.glob(os.path.join(bdir, "*"))}
    keep_man, move_man, keep_blobs = [], [], set()
    for base in ("manifests-v2", "manifests"):
        for f in glob.glob(os.path.join(root, base, "**"), recursive=True):
            if not os.path.isfile(f):
                continue
            rel = os.path.relpath(f, root).replace("\\", "/")
            try:
                j = json.load(open(f, encoding="utf-8"))
                ds = [d for d in digests_of(j) if d in blobs]
            except Exception:
                ds = []
            if base == "manifests-v2" and args.keep in rel:
                keep_man.append((rel, ds))
                keep_blobs.update(ds)
            else:
                move_man.append((rel, ds))
    move_blobs = sorted(set(blobs) - keep_blobs)
    ks = sum(blobs[d] for d in keep_blobs)
    ms = sum(blobs[d] for d in move_blobs)
    print(f"keep: {len(keep_man)} manifests, {len(keep_blobs)} blobs, {ks/1e9:.2f} GB")
    for rel, _ in keep_man:
        print("   keep", rel)
    print(f"move: {len(move_man)} manifests, {len(move_blobs)} blobs, {ms/1e9:.2f} GB -> {args.dst}")
    if args.dry:
        return 0
    done = 0
    for rel, _ in move_man:
        src = os.path.join(root, rel.replace("/", os.sep))
        dst = os.path.join(args.dst, rel.replace("/", os.sep))
        if not os.path.exists(src):
            continue
        move_file(src, dst)
        done += 1
        if done % 5 == 0:
            print(f"   moved {done}/{len(move_man)} manifests", flush=True)
    done_b = 0
    for b in move_blobs:
        src = os.path.join(bdir, b)
        if not os.path.exists(src):
            continue
        move_file(src, os.path.join(args.dst, "blobs", b))
        done_b += 1
        print(f"   blob {done_b}/{len(move_blobs)}: {b[:30]} ({blobs[b]/1e9:.2f} GB)", flush=True)
    # verify
    missing = [d for d in keep_blobs if not os.path.exists(os.path.join(bdir, d))]
    if missing:
        print("ERROR missing kept blobs:", missing)
        return 1
    leftover = [b for b in blobs if os.path.exists(os.path.join(bdir, b))]
    print(f"DONE moved_manifests={done} moved_blobs={done_b} kept_blobs_in_place={len(keep_blobs)} "
          f"leftover_blobs={len(leftover)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
