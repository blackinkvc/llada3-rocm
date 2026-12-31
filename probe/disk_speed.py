# -*- coding: utf-8 -*-
"""磁盘读/写/随机读测速（Windows，FILE_FLAG_NO_BUFFERING 绕过 page cache，不依赖 torch）。

用法：
    python probe\\disk_speed.py --path E:\\LLaDA3-ROCm\\logs --size-mb 1024
    python probe\\disk_speed.py --path C:\\Users\\pamphile\\AppData\\Local\\Temp --size-mb 1024

测三件事（全部绕开系统缓存）：
  1) 顺序写
  2) 顺序读（32MB 块）
  3) 专家块随机读：3.25MB（4096 对齐）为块，随机位置读 64 次（模拟按专家读盘）
非 Windows 或 CreateFile 失败时自动退回普通 buffered IO（结果仅供参考）。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import sys
import time

IS_WIN = sys.platform == "win32"

if IS_WIN:
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _GENERIC_READ = 0x80000000
    _GENERIC_WRITE = 0x40000000
    _CREATE_ALWAYS = 2
    _OPEN_EXISTING = 3
    _NO_BUFFERING = 0x20000000
    _SEQUENTIAL_SCAN = 0x08000000
    _FILE_ATTRIBUTE_NORMAL = 0x80
    _INVALID = wintypes.HANDLE(-1).value
    _MEM_COMMIT, _MEM_RESERVE, _MEM_RELEASE, _PAGE_READWRITE = 0x1000, 0x2000, 0x8000, 0x04

    _k32.CreateFileW.restype = wintypes.HANDLE
    _k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                 wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    _k32.ReadFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                              ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    _k32.WriteFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                               ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    _k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong,
                                      ctypes.POINTER(ctypes.c_longlong), wintypes.DWORD]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.VirtualAlloc.restype = ctypes.c_void_p
    _k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    _k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]

    def _open(path: str, write: bool):
        access = (_GENERIC_WRITE | _GENERIC_READ) if write else _GENERIC_READ
        disp = _CREATE_ALWAYS if write else _OPEN_EXISTING
        flags = _NO_BUFFERING | _SEQUENTIAL_SCAN | _FILE_ATTRIBUTE_NORMAL
        h = _k32.CreateFileW(path, access, 0, None, disp, flags, None)
        if h in (None, _INVALID):
            raise OSError(ctypes.get_last_error(), "CreateFileW failed", path)
        return h

    def _buf(nbytes: int):
        ptr = _k32.VirtualAlloc(None, nbytes, _MEM_COMMIT | _MEM_RESERVE, _PAGE_READWRITE)
        if not ptr:
            raise MemoryError("VirtualAlloc failed")
        ctypes.memset(ptr, 0x5A, nbytes)
        return ptr

    def _write_all(h, ptr, nbytes: int):
        done = wintypes.DWORD(0)
        rem = nbytes
        off = 0
        while rem > 0:
            if not _k32.WriteFile(h, ctypes.c_void_p(ptr + off), rem, ctypes.byref(done), None):
                raise OSError(ctypes.get_last_error(), "WriteFile failed")
            if done.value == 0:
                raise OSError("WriteFile wrote 0")
            off += done.value
            rem -= done.value

    def _read_all(h, ptr, nbytes: int):
        done = wintypes.DWORD(0)
        rem = nbytes
        off = 0
        while rem > 0:
            if not _k32.ReadFile(h, ctypes.c_void_p(ptr + off), rem, ctypes.byref(done), None):
                raise OSError(ctypes.get_last_error(), "ReadFile failed")
            if done.value == 0:
                raise OSError("ReadFile hit EOF")
            off += done.value
            rem -= done.value

    def _seek(h, offset: int):
        newpos = ctypes.c_longlong(0)
        _k32.SetFilePointerEx(h, ctypes.c_longlong(offset), ctypes.byref(newpos), 0)


def bench_unbuffered(fp: str, size_mb: int) -> dict:
    chunk = 32 * 1024 * 1024  # 4096 对齐
    size = size_mb * 1024 * 1024
    res: dict = {"method": "FILE_FLAG_NO_BUFFERING", "size_mb": size_mb}
    ptr = _buf(chunk)

    # 1) sequential write
    h = _open(fp, write=True)
    try:
        t0 = time.perf_counter()
        left = size
        while left > 0:
            n = min(chunk, left)
            _write_all(h, ptr, n)
            left -= n
        dt = time.perf_counter() - t0
    finally:
        _k32.CloseHandle(h)
    res["seq_write_MBs"] = round(size / 2**20 / dt, 1)

    # 2) sequential read
    h = _open(fp, write=False)
    try:
        t0 = time.perf_counter()
        left = size
        while left > 0:
            n = min(chunk, left)
            _read_all(h, ptr, n)
            left -= n
        dt = time.perf_counter() - t0
    finally:
        _k32.CloseHandle(h)
    res["seq_read_MBs"] = round(size / 2**20 / dt, 1)

    # 3) random expert-sized reads (3.25MB = 832*4096)
    expsz = 832 * 4096  # 3,407,872 B ≈ 3.25MB
    n = 64
    rng = random.Random(0)
    max_off = ((size - expsz) // 4096) * 4096
    h = _open(fp, write=False)
    try:
        t0 = time.perf_counter()
        for _ in range(n):
            off = rng.randrange(0, max_off // 4096) * 4096
            _seek(h, off)
            _read_all(h, ptr, expsz)
        dt = time.perf_counter() - t0
    finally:
        _k32.CloseHandle(h)
    res["rand_expert_reads"] = n
    res["rand_expert_block_MB"] = round(expsz / 2**20, 2)
    res["rand_expert_total_s"] = round(dt, 3)
    res["rand_expert_MBs"] = round(n * expsz / 2**20 / dt, 1)
    res["rand_expert_per_read_ms"] = round(dt / n * 1e3, 2)
    _k32.VirtualFree(ptr, 0, _MEM_RELEASE)
    return res


def bench_buffered(fp: str, size_mb: int) -> dict:
    chunk = 32 * 1024 * 1024
    size = size_mb * 1024 * 1024
    block = b"\x5a" * chunk
    res: dict = {"method": "buffered (page cache on)", "size_mb": size_mb}
    t0 = time.perf_counter()
    with open(fp, "wb", buffering=0) as f:
        left = size
        while left > 0:
            n = min(chunk, left)
            f.write(block[:n])
            left -= n
        f.flush()
        os.fsync(f.fileno())
    res["seq_write_MBs"] = round(size / 2**20 / (time.perf_counter() - t0), 1)
    t0 = time.perf_counter()
    with open(fp, "rb", buffering=0) as f:
        left = size
        while left > 0:
            b = f.read(min(chunk, left))
            if not b:
                break
            left -= len(b)
    res["seq_read_MBs"] = round(size / 2**20 / (time.perf_counter() - t0), 1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--size-mb", type=int, default=1024)
    args = ap.parse_args()
    os.makedirs(args.path, exist_ok=True)
    fp = os.path.join(args.path, "_disk_speed_test.bin")
    try:
        if IS_WIN:
            try:
                res = bench_unbuffered(fp, args.size_mb)
            except Exception as exc:  # noqa: BLE001
                res = bench_buffered(fp, args.size_mb)
                res["unbuffered_err"] = repr(exc)
        else:
            res = bench_buffered(fp, args.size_mb)
        res["path"] = args.path
    finally:
        try:
            os.remove(fp)
        except OSError:
            pass
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
