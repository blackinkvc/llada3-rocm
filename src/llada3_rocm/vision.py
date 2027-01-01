"""M13: LLaDA3-Air vision tower (27-layer ViT + spatial merger + linear_proj).

Implements the multimodal front-end described by the checkpoint's
``vision_config`` (``qwen3_moe_vit`` family):

    pixel_values [P, C*2*16*16]
      -> patch_embed (linear == conv3d kernel) -> + fast bilinear pos_embed
      -> 27 x (LayerNorm -> 16-head SDPA w/ 2D vision RoPE -> LayerNorm -> GELU MLP)
      -> merger LayerNorm over 2x2-merged 4608-dim tokens (disable_merger_proj)
      -> linear_proj: 4608 -> 2560 GELU 2560 -> 2560

Also hosts the text-side glue used by the server:

* :func:`smart_resize` / :func:`preprocess_image`  - identical geometry /
  normalisation to ``image_processing_llada3_moe_vl.py`` (patch 16, temporal
  patch 2, spatial merge 2, CLIP mean/std).
* :func:`expand_image_placeholders` - expand each
  ``<|vision_start|><|image_pad|><|vision_end|>`` to ``prod(grid_thw)//4``
  image tokens plus a trailing newline (same as the official processor).
* :func:`compute_mrope_positions` - 3-D M-RoPE position ids (T, H, W) with the
  body-diagonal image layout used by ``LLaDA3MoeVLModel.get_rope_index``.

Weights live in ``model.visual.*`` / ``linear_proj.*`` of the BF16 shards
(all in ``model-00001-of-00024.safetensors``; ~0.86 GB bf16) and are loaded
lazily on the first image request.
"""
from __future__ import annotations

import base64
import binascii
import io
import math
import os
import time
import urllib.request
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # package import
    from .weights import ShardedWeights
except ImportError:  # pragma: no cover
    from llada3_rocm.weights import ShardedWeights


# --------------------------------------------------------------------------
# special tokens / processor defaults (config.json + preprocessor_config.json)
# --------------------------------------------------------------------------
IMAGE_TOKEN_ID = 157157
VISION_START_TOKEN_ID = 157158
VISION_END_TOKEN_ID = 157159
VIDEO_TOKEN_ID = 156909

IMAGE_TOKEN = "<|image_pad|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"

PATCH_SIZE = 16
TEMPORAL_PATCH_SIZE = 2
MERGE_SIZE = 2
MIN_PIXELS = 4096
MAX_PIXELS = 4194304
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)

DEFAULT_META_DIR = r"C:/LLaDA3-ROCm/weights/meta"
DEFAULT_SHARD_DIR = r"C:/LLaDA3-ROCm/weights/nonexpert"


# --------------------------------------------------------------------------
# image preprocessing (mirrors image_processing_llada3_moe_vl.py)
# --------------------------------------------------------------------------
def smart_resize(height: int, width: int, factor: int = PATCH_SIZE * MERGE_SIZE,
                 min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS) -> Tuple[int, int]:
    """Resize so both sides are multiples of ``factor`` and area within bounds."""
    if max(height, width) / max(1, min(height, width)) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got "
            f"{max(height, width) / max(1, min(height, width)):.1f}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def preprocess_image(image, max_pixels: int = MAX_PIXELS, min_pixels: int = MIN_PIXELS,
                     patch_size: int = PATCH_SIZE,
                     temporal_patch_size: int = TEMPORAL_PATCH_SIZE,
                     merge_size: int = MERGE_SIZE):
    """PIL image -> ``(pixel_values float32 [P, C*T*P*P], (grid_t, grid_h, grid_w))``.

    Follows the official ``LLaDA3MoeVLImageProcessor``: bicubic resize with
    ``smart_resize`` (factor = patch*merge = 32), scale 1/255, CLIP normalize,
    duplicate frame to ``temporal_patch_size``, then patchify in the
    ``(t, gh, gw, mh, mw, c, th, ph, pw)`` order the patch embed expects.
    """
    from PIL import Image

    if not isinstance(image, Image.Image):
        raise TypeError(f"expected PIL.Image, got {type(image)!r}")
    rgb = image.convert("RGB")
    width, height = rgb.size
    rh, rw = smart_resize(height, width, factor=patch_size * merge_size,
                          min_pixels=min_pixels, max_pixels=max_pixels)
    if (rh, rw) != (height, width):
        rgb = rgb.resize((rw, rh), Image.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGE_MEAN, dtype=np.float32)
    std = np.asarray(IMAGE_STD, dtype=np.float32)
    arr = (arr - mean) / std
    # HWC -> CHW, then tile temporal frames (single image -> grid_t = 1)
    chw = np.transpose(arr, (2, 0, 1))
    frames = np.repeat(chw[None], temporal_patch_size, axis=0)  # [T, C, H, W]
    grid_t = 1
    grid_h, grid_w = rh // patch_size, rw // patch_size
    patches = frames.reshape(
        grid_t, temporal_patch_size, 3,
        grid_h // merge_size, merge_size, patch_size,
        grid_w // merge_size, merge_size, patch_size,
    )
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flat = patches.reshape(grid_t * grid_h * grid_w,
                           3 * temporal_patch_size * patch_size * patch_size)
    return torch.from_numpy(np.ascontiguousarray(flat)), (grid_t, grid_h, grid_w)


def image_token_count(grid_thw: Sequence[int]) -> int:
    """Number of LLM image tokens produced by one image grid (T*H*W / merge^2)."""
    t, h, w = (int(x) for x in grid_thw)
    return t * h * w // (MERGE_SIZE * MERGE_SIZE)


# --------------------------------------------------------------------------
# prompt helper: expand placeholders to the right number of <|image_pad|>
# --------------------------------------------------------------------------
def expand_image_placeholders(prompt_text: str, grids: Sequence[Sequence[int]]) -> str:
    """Expand each image placeholder to ``T*H*W/4`` image tokens + newline.

    Mirrors ``LLaDA3MoeVLProcessor._expand_image_tokens``: the wrapped form
    ``<|vision_start|><|image_pad|><|vision_end|>`` is replaced by
    ``<|vision_start|>`` + image_pad*N + ``<|vision_end|>\n``.
    """
    wrapped = VISION_START + IMAGE_TOKEN + VISION_END
    out = prompt_text
    for grid in grids:
        n = image_token_count(grid)
        replacement = VISION_START + IMAGE_TOKEN * n + VISION_END + "\n"
        if wrapped in out:
            out = out.replace(wrapped, replacement, 1)
        else:
            out = out.replace(IMAGE_TOKEN, VISION_START + IMAGE_TOKEN * n + VISION_END + "\n", 1)
    return out


# --------------------------------------------------------------------------
# M-RoPE position ids (single sequence, images only; port of get_rope_index)
# --------------------------------------------------------------------------
def compute_mrope_positions(tokens: Sequence[int],
                            image_grid_thw: Sequence[Sequence[int]],
                            spatial_merge_size: int = MERGE_SIZE):
    """Return ``(positions int64 [3, T], next_text_pos int)``.

    ``positions[0/1/2]`` are the temporal / height / width coordinates for
    every prompt token.  Image tokens use the body-diagonal layout
    (``t + 2*t_idx``, ``h + t_idx - (H-1)//2``, ``w + t_idx - (W-1)//2``);
    all three channels of text tokens share the scalar running position.
    ``next_text_pos`` is the position of the first generated text token.
    """
    tokens = [int(t) for t in tokens]
    n = len(tokens)
    grids = [[int(v) for v in g] for g in image_grid_thw]
    # number of images present in the prompt (vision_start followed by image_pad)
    image_nums = 0
    for i in range(n - 1):
        if tokens[i] == VISION_START_TOKEN_ID and tokens[i + 1] == IMAGE_TOKEN_ID:
            image_nums += 1
    if image_nums != len(grids):
        raise ValueError(
            f"image placeholder mismatch: prompt has {image_nums} image(s) but "
            f"{len(grids)} image grid(s) were supplied"
        )
    chunks: List[torch.Tensor] = []

    def _last_max() -> int:
        return int(chunks[-1][0].max().item()) if chunks else -1

    def _append_text(length: int, st_idx: int) -> None:
        if length <= 0:
            return
        ar = torch.arange(length, dtype=torch.int64)
        chunks.append((ar + st_idx).view(1, -1).expand(3, -1).clone())

    st = 0
    img_i = 0
    for _ in range(image_nums):
        # locate the first image_pad at/after st (ed = index of first image token)
        try:
            ed = tokens.index(IMAGE_TOKEN_ID, st)
        except ValueError as exc:  # pragma: no cover - guarded by count check
            raise ValueError("image placeholder token missing in prompt") from exc
        t, h, w = grids[img_i]
        img_i += 1
        llm_t = t
        llm_h = h // spatial_merge_size
        llm_w = w // spatial_merge_size
        text_len = ed - st
        st_idx = _last_max() + 1
        _append_text(text_len, st_idx)
        t_index = (
            torch.arange(llm_t, dtype=torch.float32).view(-1, 1)
            .expand(-1, llm_h * llm_w).flatten() * 2.0 + text_len + st_idx
        )
        h_index = (
            torch.arange(llm_h, dtype=torch.float32).view(1, -1, 1)
            .expand(llm_t, -1, llm_w).flatten() - (llm_h - 1) // 2 + t_index
        )
        w_index = (
            torch.arange(llm_w, dtype=torch.float32).view(1, 1, -1)
            .expand(llm_t, llm_h, -1).flatten() - (llm_w - 1) // 2 + t_index
        )
        chunks.append(torch.stack([t_index, h_index, w_index]).to(torch.int64))
        st = ed + llm_t * llm_h * llm_w
    if st < n:
        _append_text(n - st, _last_max() + 1)
    if not chunks:
        pos = torch.arange(n, dtype=torch.int64).view(1, -1).expand(3, -1).clone()
    else:
        pos = torch.cat(chunks, dim=1)
    if pos.shape[1] != n:
        raise ValueError(f"M-RoPE built {pos.shape[1]} positions for {n} tokens")
    next_pos = int(pos[0].max().item()) + 1
    return pos, next_pos


# --------------------------------------------------------------------------
# image decoding helpers (for OpenAI image_url payloads)
# --------------------------------------------------------------------------
def load_image_from_source(src: str, timeout: float = 30.0, max_bytes: int = 64 * 1024 * 1024):
    """Decode a data URL / http(s) URL / local path into a PIL image."""
    from PIL import Image

    if not isinstance(src, str) or not src.strip():
        raise ValueError("image source must be a non-empty string")
    src = src.strip()
    if src.startswith("data:"):
        try:
            head, b64 = src.split(",", 1)
        except ValueError as exc:
            raise ValueError("malformed data URL for image") from exc
        if ";base64" not in head:
            raise ValueError("only base64 data URLs are supported for images")
        try:
            raw = base64.b64decode(b64, validate=False)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"invalid base64 image payload: {exc}") from exc
    elif src.startswith("http://") or src.startswith("https://"):
        req = urllib.request.Request(src, headers={"User-Agent": "llada3-rocm/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError(f"image download exceeds {max_bytes} bytes")
    else:
        path = src[7:] if src.startswith("file://") else src
        if not os.path.isfile(path):
            raise ValueError("image source is not a data URL / http URL / existing file")
        if os.path.getsize(path) > max_bytes:
            raise ValueError(f"image file exceeds {max_bytes} bytes")
        with open(path, "rb") as fh:
            raw = fh.read()
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"could not decode image: {exc}") from exc
    return img.convert("RGB")


# --------------------------------------------------------------------------
# vision tower
# --------------------------------------------------------------------------
def _load_vision_config(meta_dir: str) -> dict:
    import json

    with open(os.path.join(meta_dir, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    return dict(cfg["vision_config"])


class _VisionBlock(nn.Module):
    def __init__(self, hidden: int, n_heads: int, inter: int):
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.norm1 = nn.LayerNorm(hidden, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden, eps=1e-6)
        self.qkv = nn.Linear(hidden, hidden * 3, bias=True)
        self.proj = nn.Linear(hidden, hidden, bias=True)
        self.fc1 = nn.Linear(hidden, inter, bias=True)
        self.fc2 = nn.Linear(inter, hidden, bias=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                lengths: Sequence[int]) -> torch.Tensor:
        # x: [S, D]
        s = x.shape[0]
        h = self.norm1(x)
        qkv = self.qkv(h)
        d = self.hidden
        q, k, v = qkv.split([d, d, d], dim=-1)
        heads = self.n_heads
        hd = self.head_dim
        q = q.reshape(s, heads, hd).float()
        k = k.reshape(s, heads, hd).float()
        v = v.reshape(s, heads, hd).float()
        # 2-D vision RoPE in fp32 (cos/sin are [S, hd] after repeat)
        cf, sf = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
        q = q * cf + torch.cat((-q[..., hd // 2:], q[..., : hd // 2]), dim=-1) * sf
        k = k * cf + torch.cat((-k[..., hd // 2:], k[..., : hd // 2]), dim=-1) * sf
        # full (non-causal) attention within each image; explicit fp32
        # matmul+softmax (ROCm SDPA rejects small bf16/fp32 vision shapes).
        outs = []
        scale = hd ** -0.5
        start = 0
        for length in lengths:
            end = start + int(length)
            qs = q[start:end].transpose(0, 1).unsqueeze(0)  # [1,H,L,D]
            ks = k[start:end].transpose(0, 1).unsqueeze(0)
            vs = v[start:end].transpose(0, 1).unsqueeze(0)
            scores = torch.matmul(qs, ks.transpose(-1, -2)) * scale
            probs = torch.softmax(scores, dim=-1)
            o = torch.matmul(probs, vs)  # [1,H,L,D]
            outs.append(o.squeeze(0).transpose(0, 1))
            start = end
        attn = torch.cat(outs, dim=0).reshape(s, d).to(x.dtype)
        x = x + self.proj(attn)
        h2 = self.norm2(x)
        mlp = self.fc2(F.gelu(self.fc1(h2), approximate="tanh"))
        return x + mlp


class VisionTower(nn.Module):
    """27-layer ViT + merger LayerNorm + 2-layer MLP projector, bf16 on device."""

    @staticmethod
    def _text_hidden(meta_dir: str) -> int:
        import json

        with open(os.path.join(meta_dir, "config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
        return int(cfg["text_config"]["hidden_size"])

    def __init__(self, meta_dir: str = DEFAULT_META_DIR, shard_dir: Optional[str] = None,
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 load_weights: bool = True):
        super().__init__()
        self.meta_dir = meta_dir
        cfg = _load_vision_config(meta_dir)
        self.config = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        hidden = int(cfg["hidden_size"])
        n_heads = int(cfg["num_heads"])
        inter = int(cfg["intermediate_size"])
        depth = int(cfg["depth"])
        patch = int(cfg["patch_size"])
        tps = int(cfg["temporal_patch_size"])
        merge = int(cfg["spatial_merge_size"])
        n_pos = int(cfg["num_position_embeddings"])
        in_ch = int(cfg["in_channels"])
        self.hidden = hidden
        self.num_heads = n_heads
        self.head_dim = hidden // n_heads
        self.depth = depth
        self.patch_size = patch
        self.temporal_patch_size = tps
        self.merge_size = merge
        self.num_grid_per_side = int(round(n_pos ** 0.5))
        self.patch_dim = in_ch * tps * patch * patch

        self.patch = nn.Linear(self.patch_dim, hidden, bias=True)
        self.pos_embed = nn.Embedding(n_pos, hidden)
        self.blocks = nn.ModuleList([_VisionBlock(hidden, n_heads, inter) for _ in range(depth)])
        self.merger_norm = nn.LayerNorm(hidden, eps=1e-6)  # per-patch norm before 2x2 concat
        self.vision_out_dim = hidden * merge * merge  # 4608 (disable_merger_proj=True)
        self.text_hidden = self._text_hidden(meta_dir)
        self.fc1 = nn.Linear(self.vision_out_dim, self.text_hidden, bias=True)
        self.fc2 = nn.Linear(self.text_hidden, self.text_hidden, bias=True)
        self.rotary_dim = (hidden // n_heads) // 2  # 36
        self.to(device=self.device, dtype=self.dtype)
        if load_weights:
            self.load_weights(shard_dir or DEFAULT_SHARD_DIR)

    # -- weights -----------------------------------------------------------
    @torch.no_grad()
    def load_weights(self, shard_dir: str) -> float:
        t0 = time.time()
        _idx_dir = shard_dir if os.path.exists(
            os.path.join(shard_dir, "model.safetensors.index.json")) else self.meta_dir
        sw = ShardedWeights(_idx_dir, shard_dir=shard_dir)

        def get(key: str) -> torch.Tensor:
            t = sw.tensor(key)
            return t.to(device=self.device, dtype=self.dtype)

        proj_w = get("model.visual.patch_embed.proj.weight")  # [1152,3,2,16,16]
        self.patch.weight.copy_(proj_w.reshape(self.hidden, -1))
        self.patch.bias.copy_(get("model.visual.patch_embed.proj.bias"))
        self.pos_embed.weight.copy_(get("model.visual.pos_embed.weight"))
        for i, blk in enumerate(self.blocks):
            p = f"model.visual.blocks.{i}."
            blk.norm1.weight.copy_(get(p + "norm1.weight"))
            blk.norm1.bias.copy_(get(p + "norm1.bias"))
            blk.norm2.weight.copy_(get(p + "norm2.weight"))
            blk.norm2.bias.copy_(get(p + "norm2.bias"))
            blk.qkv.weight.copy_(get(p + "attn.qkv.weight"))
            blk.qkv.bias.copy_(get(p + "attn.qkv.bias"))
            blk.proj.weight.copy_(get(p + "attn.proj.weight"))
            blk.proj.bias.copy_(get(p + "attn.proj.bias"))
            blk.fc1.weight.copy_(get(p + "mlp.linear_fc1.weight"))
            blk.fc1.bias.copy_(get(p + "mlp.linear_fc1.bias"))
            blk.fc2.weight.copy_(get(p + "mlp.linear_fc2.weight"))
            blk.fc2.bias.copy_(get(p + "mlp.linear_fc2.bias"))
        self.merger_norm.weight.copy_(get("model.visual.merger.norm.weight"))
        self.merger_norm.bias.copy_(get("model.visual.merger.norm.bias"))
        self.fc1.weight.copy_(get("linear_proj.0.weight"))
        self.fc1.bias.copy_(get("linear_proj.0.bias"))
        self.fc2.weight.copy_(get("linear_proj.2.weight"))
        self.fc2.bias.copy_(get("linear_proj.2.bias"))
        sw.close()
        for p in self.parameters():
            p.requires_grad_(False)
        self.load_seconds = time.time() - t0
        return self.load_seconds

    # -- geometry helpers --------------------------------------------------
    def _grid_list(self, grid_thw) -> List[Tuple[int, int, int]]:
        if torch.is_tensor(grid_thw):
            grid_thw = grid_thw.tolist()
        if isinstance(grid_thw, (list, tuple)) and grid_thw and isinstance(grid_thw[0], int):
            grid_thw = [grid_thw]
        return [(int(t), int(h), int(w)) for t, h, w in grid_thw]

    def _fast_pos_embed(self, grids: List[Tuple[int, int, int]]) -> torch.Tensor:
        n_side = self.num_grid_per_side
        m = self.merge_size
        w_emb = self.pos_embed.weight
        outputs = []
        for t, h, w in grids:
            h_idxs = torch.linspace(0, n_side - 1, h, dtype=torch.float32, device=w_emb.device)
            w_idxs = torch.linspace(0, n_side - 1, w, dtype=torch.float32, device=w_emb.device)
            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=n_side - 1)
            w_ceil = torch.clamp(w_floor + 1, max=n_side - 1)
            dh = h_idxs - h_floor
            dw = w_idxs - w_floor
            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")
            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01
            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            indices = (h_grid * n_side + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.to(dtype=w_emb.dtype)
            embeds = self.pos_embed(indices) * weights
            combined = embeds.sum(dim=0)
            combined = combined.reshape(h // m, m, w // m, m, self.hidden)
            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, self.hidden)
            outputs.append(combined.expand(t, -1, -1).reshape(-1, self.hidden))
        return torch.cat(outputs, dim=0)

    def _rot_pos_emb(self, grids: List[Tuple[int, int, int]], device) -> Tuple[torch.Tensor, torch.Tensor]:
        m = self.merge_size
        pos_ids = []
        for t, h, w in grids:
            hpos = np.broadcast_to(np.arange(h).reshape(h, 1), (h, w))
            hdiv, wdiv = h // m, w // m
            hpos = hpos.reshape(hdiv, m, wdiv, m).transpose(0, 2, 1, 3).flatten()
            wpos = np.broadcast_to(np.arange(w).reshape(1, w), (h, w))
            wpos = wpos.reshape(hdiv, m, wdiv, m).transpose(0, 2, 1, 3).flatten()
            base = torch.from_numpy(np.stack([hpos, wpos], axis=-1))
            pos_ids.append(base if t == 1 else base.repeat(t, 1))
        pos = torch.cat(pos_ids, dim=0).to(device=device)
        max_grid = max(max(h, w) for _, h, w in grids)
        rd = self.rotary_dim
        inv_freq = 1.0 / (10000.0 ** (
            torch.arange(0, rd, 2, dtype=torch.float32, device=device) / rd))
        tt = torch.arange(max_grid, dtype=torch.float32, device=device)
        freqs = torch.einsum("i,j->ij", tt, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        return cos[pos].flatten(1), sin[pos].flatten(1)

    # -- forward -----------------------------------------------------------
    @torch.inference_mode()
    def forward_features(self, pixel_values: torch.Tensor, grid_thw) -> torch.Tensor:
        """pixel_values [P, 1536] -> merger features [N_tokens, 4608] (bf16)."""
        grids = self._grid_list(grid_thw)
        x = pixel_values.to(device=self.device, dtype=self.dtype)
        if x.shape[0] != sum(t * h * w for t, h, w in grids):
            raise ValueError(
                f"pixel_values has {x.shape[0]} patches but grid_thw expects "
                f"{sum(t * h * w for t, h, w in grids)}"
            )
        x = F.linear(x, self.patch.weight, self.patch.bias)
        x = x + self._fast_pos_embed(grids).to(dtype=x.dtype)
        cos, sin = self._rot_pos_emb(grids, x.device)
        if cos.shape[-1] * 2 == self.head_dim:
            cos = torch.cat([cos, cos], dim=-1)
            sin = torch.cat([sin, sin], dim=-1)
        lengths = [t * h * w for t, h, w in grids]
        for blk in self.blocks:
            x = blk(x, cos, sin, lengths)
        # merger: LayerNorm per patch token (hidden=1152), then concat each
        # 2x2 spatial-merge group into a 4608-dim token.
        x = self.merger_norm(x)
        d = self.hidden * self.merge_size * self.merge_size
        x = x.reshape(-1, d)
        return x

    @torch.inference_mode()
    def forward(self, pixel_values: torch.Tensor, grid_thw) -> torch.Tensor:
        """pixel_values [P, 1536] -> projected embeddings [N_tokens, 2560] (bf16)."""
        x = self.forward_features(pixel_values, grid_thw)
        x = self.fc2(F.gelu(self.fc1(x)))  # linear_proj: GELU is exact (not tanh)
        return x


def build_vision_tower(meta_dir: str = DEFAULT_META_DIR, shard_dir: Optional[str] = None,
                       device: str = "cuda") -> VisionTower:
    return VisionTower(meta_dir=meta_dir, shard_dir=shard_dir, device=device,
                       load_weights=True)
