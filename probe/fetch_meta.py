# -*- coding: utf-8 -*-
"""下载 LLaDA3.0-Air-Preview 的元数据 / 代码小文件（不下载权重分片）到 weights/meta。

用法：
    "C:\\Users\\pamphile\\AI\\ComfyUI\\venv\\Scripts\\python.exe" probe\\fetch_meta.py
    ... probe\\fetch_meta.py --dest E:\\LLaDA3-ROCm\\weights\\meta
"""
from __future__ import annotations

import argparse
import os

REPO_ID = "inclusionAI/LLaDA3.0-Air-Preview"

FILES = [
    "config.json",
    "configuration_llada3_moe_vl.py",
    "modeling_llada3_moe_vl.py",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processing_llada3_moe_vl.py",
    "image_processing_llada3_moe_vl.py",
    "llada3_moe_vl_utils.py",
    "llada3_moe_vl_utils_video.py",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "LICENSE",
    "NOTICE.md",
    "README.md",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=r"E:\LLaDA3-ROCm\weights\meta")
    ap.add_argument("--repo", default=REPO_ID)
    args = ap.parse_args()
    os.makedirs(args.dest, exist_ok=True)

    from huggingface_hub import hf_hub_download

    ok, fail = [], []
    for name in FILES:
        try:
            p = hf_hub_download(
                repo_id=args.repo,
                filename=name,
                local_dir=args.dest,
                force_download=False,
            )
            size = os.path.getsize(p)
            ok.append((name, size))
            print(f"[OK]   {name:44s} {size/1e6:8.2f} MB")
        except Exception as exc:  # noqa: BLE001
            fail.append((name, repr(exc)))
            print(f"[FAIL] {name}: {exc!r}")
    print(f"\n{len(ok)}/{len(FILES)} ok, {len(fail)} failed")
    if fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
