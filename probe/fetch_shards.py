#!/usr/bin/env python
"""Download LLaDA3.0-Air-Preview safetensors shards from hf-mirror with parallel range requests.

Usage:
    python probe/fetch_shards.py --shards 1 2 3 --dest E:/LLaDA3-ROCm/weights/hf_bf16 --conns 8

- hf-mirror.com supports HTTP Range (206), so each shard is split into 64MB pieces
  fetched concurrently and written in place (os.pwrite).  Resumable: a `.part`
  file is kept until all bytes are present, then renamed to the final name.
- Skips shards whose final file already exists with the expected size.
"""
import argparse
import concurrent.futures as cf
import os
import sys
import threading
import time
import urllib.request

REPO = "inclusionAI/LLaDA3.0-Air-Preview"
REV = "main"
CHUNK = 64 * 1024 * 1024


def head_size(url, timeout=30):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.headers["Content-Length"])


def fetch_range(url, start, end, timeout=180):
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            return data
        except Exception as e:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))


def download_shard(name, dest_dir, endpoint, conns):
    url = f"{endpoint}/{REPO}/resolve/{REV}/{name}"
    final = os.path.join(dest_dir, name)
    part = final + ".part"
    size = head_size(url)
    if os.path.exists(final) and os.path.getsize(final) == size:
        print(f"[skip] {name} already complete ({size/1e9:.2f} GB)", flush=True)
        return
    print(f"[start] {name} {size/1e9:.2f} GB, {conns} conns", flush=True)
    fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o666)
    if os.fstat(fd).st_size != size:
        os.ftruncate(fd, size)
    done = 0
    lock = threading.Lock()
    t0 = time.time()
    ranges = [(s, min(s + CHUNK - 1, size - 1)) for s in range(0, size, CHUNK)]

    def work(rng):
        nonlocal done
        s, e = rng
        data = fetch_range(url, s, e)
        os.pwrite(fd, data, s)
        with lock:
            done += len(data)
            el = time.time() - t0
            if done % (512 * 1024 * 1024) < CHUNK:
                print(f"  {name}: {done/1e9:.2f}/{size/1e9:.2f} GB  {done/1e6/el:.1f} MB/s", flush=True)

    with cf.ThreadPoolExecutor(max_workers=conns) as ex:
        list(ex.map(work, ranges))
    os.close(fd)
    if os.path.getsize(part) != size:
        raise SystemExit(f"size mismatch for {part}")
    os.replace(part, final)
    el = time.time() - t0
    print(f"[done] {name} {size/1e9:.2f} GB in {el/60:.1f} min ({size/1e6/el:.1f} MB/s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, nargs="+", required=True)
    ap.add_argument("--dest", default=r"E:/LLaDA3-ROCm/weights/hf_bf16")
    ap.add_argument("--endpoint", default="https://hf-mirror.com")
    ap.add_argument("--conns", type=int, default=8)
    ap.add_argument("--total", type=int, default=24)
    args = ap.parse_args()
    os.makedirs(args.dest, exist_ok=True)
    for i in args.shards:
        name = f"model-{i:05d}-of-{args.total:05d}.safetensors"
        download_shard(name, args.dest, args.endpoint, args.conns)


if __name__ == "__main__":
    main()
