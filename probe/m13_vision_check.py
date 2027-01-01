"""M13: verify VisionTower against the official HF vision encoder.

Runs both our streaming-package implementation and the official
``LLaDA3MoeVisionModel`` (+ ``linear_proj``) on the same preprocessed image
and reports max abs / mean abs diff.  Also exercises preprocessing shapes.
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from PIL import Image

from llada3_rocm import vision as V
from llada3_rocm.stream_model import import_official, load_text_config
from llada3_rocm.weights import ShardedWeights

META = V.DEFAULT_META_DIR
SHARD = V.DEFAULT_SHARD_DIR


def make_test_image(size=(64, 64)):
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 255 * (xx / max(1, w - 1))
    g = 255 * (yy / max(1, h - 1))
    b = np.where((xx - w / 2) ** 2 + (yy - h / 2) ** 2 < (min(w, h) / 4) ** 2, 255, 30)
    arr = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def build_reference(torch_dtype=torch.bfloat16):
    M = import_official(META)
    vl_cfg = M.LLaDA3MoeVLConfig.from_pretrained(META)
    vcfg = vl_cfg.vision_config
    # official attention calls _llada3_moe_vl_flash_attn_varlen_func on CUDA;
    # patch in the same explicit fp32 matmul+softmax attention (ROCm SDPA fails
    # for these small vision shapes)
    def sdpa_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k=None, max_seqlen_q=None,
                    max_seqlen_k=None, softmax_scale=None, causal=False, **kw):
        if cu_seqlens_k is None:
            cu_seqlens_k = cu_seqlens_q
        lens = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).tolist()
        scale = (q.shape[-1] ** -0.5) if softmax_scale is None else softmax_scale
        outs = []
        for qq, kk, vv in zip(torch.split(q, lens, 0), torch.split(k, lens, 0),
                              torch.split(v, lens, 0)):
            qs = qq.float().transpose(0, 1).unsqueeze(0)
            ks = kk.float().transpose(0, 1).unsqueeze(0)
            vs = vv.float().transpose(0, 1).unsqueeze(0)
            p = torch.softmax(torch.matmul(qs, ks.transpose(-1, -2)) * scale, dim=-1)
            outs.append(torch.matmul(p, vs).squeeze(0).transpose(0, 1).to(q.dtype))
        return torch.cat(outs, 0)

    M._llada3_moe_vl_flash_attn_varlen_func = sdpa_varlen
    with torch.device("cuda"):
        model = M.LLaDA3MoeVisionModel(vcfg)
    model = model.to(dtype=torch_dtype)
    model.eval()
    sw = ShardedWeights(META, shard_dir=SHARD)
    sd = {}
    for k in model.state_dict().keys():
        if k == "rotary_pos_emb.inv_freq":
            continue
        sd[k] = sw.tensor("model.visual." + k).to("cuda", dtype=torch_dtype)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("ref load missing:", missing, "unexpected:", unexpected)
    proj = torch.nn.Sequential(
        torch.nn.Linear(4608, 2560, bias=True), torch.nn.GELU(),
        torch.nn.Linear(2560, 2560, bias=True)).to("cuda", dtype=torch_dtype)
    with torch.no_grad():
        proj[0].weight.copy_(sw.tensor("linear_proj.0.weight").to("cuda", dtype=torch_dtype))
        proj[0].bias.copy_(sw.tensor("linear_proj.0.bias").to("cuda", dtype=torch_dtype))
        proj[2].weight.copy_(sw.tensor("linear_proj.2.weight").to("cuda", dtype=torch_dtype))
        proj[2].bias.copy_(sw.tensor("linear_proj.2.bias").to("cuda", dtype=torch_dtype))
    sw.close()
    return model, proj


def main():
    torch.manual_seed(0)
    imgs = [make_test_image((64, 64)), make_test_image((96, 64))]
    xs, grids = [], []
    for im in imgs:
        pv, g = V.preprocess_image(im, max_pixels=1_000_000)
        print("preprocess", im.size, "->", tuple(pv.shape), g, "tokens", V.image_token_count(g))
        xs.append(pv)
        grids.append(g)
    pixel = torch.cat(xs, dim=0)
    grid_t = torch.tensor(grids, dtype=torch.long)
    print("total patches", pixel.shape, "grid", grid_t.tolist())

    t0 = time.time()
    ours = V.VisionTower(meta_dir=META, shard_dir=SHARD, device="cuda",
                         dtype=torch.bfloat16, load_weights=True)
    print(f"VisionTower loaded in {time.time()-t0:.2f}s "
          f"(mem {torch.cuda.memory_allocated()/1e9:.2f}GB)")
    with torch.inference_mode():
        t0 = time.time()
        feat_ours = ours.forward_features(pixel, grid_t)
        torch.cuda.synchronize()
        t_feat = time.time() - t0
        t0 = time.time()
        out_ours = ours(pixel, grid_t)
        torch.cuda.synchronize()
        t_proj = time.time() - t0
    print(f"ours features {tuple(feat_ours.shape)} in {t_feat:.2f}s, "
          f"projected {tuple(out_ours.shape)} in {t_proj:.2f}s")

    ref, proj = build_reference(torch.bfloat16)
    with torch.inference_mode():
        feat_ref = ref(pixel.to("cuda", dtype=torch.bfloat16), grid_thw=grid_t.to("cuda"))
        out_ref = proj(feat_ref)
    print("ref features", tuple(feat_ref.shape), "projected", tuple(out_ref.shape))

    for name, a, b in [("features", feat_ours.float(), feat_ref.float()),
                       ("projected", out_ours.float(), out_ref.float())]:
        diff = (a - b).abs()
        cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        rel = (diff.norm() / b.norm().clamp_min(1e-9)).item()
        print(f"[{name}] max_abs={diff.max().item():.5f} mean_abs={diff.mean().item():.6f} "
              f"rel_l2={rel:.6f} cos={cos:.6f} ref_absmax={b.abs().max().item():.3f}")


if __name__ == "__main__":
    main()
