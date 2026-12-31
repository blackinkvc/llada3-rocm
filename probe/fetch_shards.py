#!/usr/bin/env python
"""Download LLaDA3.0-Air-Preview safetensors shards from hf-mirror with parallel range requests.

Usage:
    python probe/fetch_shards.py --shards 1 2 3 --dest E:/LLaDA3-ROCm/weights/hf_bf16 --conns 8

- hf-mirror.com supports HTTP Range (206), so each shard is split into 64MB pieces
  fetched concurrently and written in place.  Resumable: finished chunk indices are
  recorded in `<part>.done`, a `.part` file is kept until all bytes are present,
  then renamed to the final name.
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
LOG_EVERY = 512 * 1024 * 1024


def head_size(url, timeout=30):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.headers["Content-Length"])


def fetch_range(url, start, end, timeout=45, depth=0):
    """Fetch bytes [start, end]; on repeated failures/timeouts split the range in halves."""
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            return data
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.0 + attempt)
    if end - start > 4 * 1024 * 1024 and depth < 3:
        mid = (start + end) // 2
        print(f"  split range {start}-{end} at {mid} after: {last}", flush=True)
        return (fetch_range(url, start, mid, timeout, depth + 1)
                + fetch_range(url, mid + 1, end, timeout, depth + 1))
    raise last


def download_shard(name, dest_dir, endpoint, conns):
    url = f"{endpoint}/{REPO}/resolve/{REV}/{name}"
    final = os.path.join(dest_dir, name)
    part = final + ".part"
    done_file = part + ".done"
    size = head_size(url)
    if os.path.exists(final) and os.path.getsize(final) == size:
        print(f"[skip] {name} already complete ({size/1e9:.2f} GB)", flush=True)
        return
    ranges = [(s, min(s + CHUNK - 1, size - 1)) for s in range(0, size, CHUNK)]
    done_idx = set()
    if os.path.exists(done_file):
        with open(done_file, "r", encoding="utf-8") as f:
            done_idx = {int(x) for x in f.read().split() if x.strip()}
        print(f"[resume] {name}: {len(done_idx)}/{len(ranges)} chunks already done", flush=True)
    print(f"[start] {name} {size/1e9:.2f} GB, {conns} conns, {len(ranges)} chunks", flush=True)

    fh = open(part, "r+b" if os.path.exists(part) else "w+b", buffering=0)
    fh.truncate(size)
    lock = threading.Lock()
    state = {"done": sum(min(CHUNK, size - (i * CHUNK)) for i in done_idx), "next_log": LOG_EVERY}
    t0 = time.time()

    def work(item):
        idx, (s, e) = item
        data = fetch_range(url, s, e)
        with lock:
            fh.seek(s)
            fh.write(data)
            done_idx.add(idx)
            with open(done_file, "w", encoding="utf-8") as df:
                df.write(" ".join(str(i) for i in sorted(done_idx)))
            state["done"] += len(data)
            if state["done"] >= state["next_log"]:
                el = max(time.time() - t0, 1e-6)
                print(f"  {name}: {state['done']/1e9:.2f}/{size/1e9:.2f} GB  {state['done']/1e6/el:.1f} MB/s", flush=True)
                state["next_log"] += LOG_EVERY

    todo = [(i, r) for i, r in enumerate(ranges) if i not in done_idx]
    with cf.ThreadPoolExecutor(max_workers=conns) as ex:
        list(ex.map(work, todo))
    fh.close()
    if os.path.getsize(part) != size:
        raise SystemExit(f"size mismatch for {part}")
    os.replace(part, final)
    try:
        os.remove(done_file)
    except OSError:
        pass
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
