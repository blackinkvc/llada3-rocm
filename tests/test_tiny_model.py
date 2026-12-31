"""M1: tiny LLaDA3-VL model on the official HF modeling file + real fla (Triton) kernels on gfx1151.

Checks (bf16, ROCm GPU):
1. forward logits: shape (1, T, vocab), finite;
2. KV/state cache: prefill 6 tokens then decode 2 tokens == full prefill (bf16 rounding only, top-1 identical);
3. long context T=200 (> 64 => chunk_kda path) == 196-token prefill + 4 incremental recurrent steps
   (top-1 identical; maxerr a few 1e-2 at bf16).

Run:  C:\\Users\\pamphile\\AI\\ComfyUI\\venv\\Scripts\\python.exe tests\\test_tiny_model.py
"""
import copy
import importlib
import json
import os
import sys
import time
import types

import torch

META = os.environ.get("LLADA3_META", r"E:\LLaDA3-ROCm\weights\meta")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_modeling():
    pkg = types.ModuleType("llada3_meta")
    pkg.__path__ = [META]
    sys.modules["llada3_meta"] = pkg
    cfg_mod = importlib.import_module("llada3_meta.configuration_llada3_moe_vl")
    mod = importlib.import_module("llada3_meta.modeling_llada3_moe_vl")
    return cfg_mod, mod


def tiny_config(cfg_mod, raw):
    tc = copy.deepcopy(raw["text_config"])
    tc.update(dict(
        num_hidden_layers=6, hidden_size=256, intermediate_size=384,
        num_attention_heads=4, num_key_value_heads=4, head_dim=64,
        kv_lora_rank=64, qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=32,
        moe_intermediate_size=64, moe_shared_expert_intermediate_size=64,
        num_experts=8, num_experts_per_tok=2, n_group=4, topk_group=2,
        vocab_size=1024, max_position_embeddings=512, layer_group_size=6,
        first_k_dense_replace=2, num_nextn_predict_layers=0,
        expert_swiglu_limit_list=[0, 0, 4, 0, 0, 0],
        share_expert_swiglu_limit_list=[0, 0, 5, 0, 0, 0],
        pad_token_id=1021, eos_token_id=1022, mask_token_id=1023,
        llada3_config=dict(raw["text_config"].get("llada3_config", {}), mask_token_id=1023, valid_vocab_size=1020),
    ))
    vc = copy.deepcopy(raw["vision_config"])
    vc.update(dict(depth=1, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=128,
                   num_position_embeddings=16, deepstack_visual_indexes=[]))
    full = copy.deepcopy(raw)
    full["text_config"], full["vision_config"] = tc, vc
    full.pop("soldiff_config", None)
    full.pop("correction_head_config", None)
    return cfg_mod.LLaDA3MoeVLConfig(**full)


def main():
    torch.manual_seed(0)
    cfg_mod, mod = load_modeling()
    raw = json.load(open(os.path.join(META, "config.json"), encoding="utf-8"))
    conf = tiny_config(cfg_mod, raw)
    model = mod.LLaDA3MoeVLModelLM(conf).to(DEV, torch.bfloat16).eval()
    nparam = sum(p.numel() for p in model.parameters())
    assert DEV == "cuda", "Triton kernels need the ROCm GPU"
    print(f"[tiny] layers={conf.text_config.num_hidden_layers} experts={conf.text_config.num_experts} params={nparam/1e6:.2f}M device={DEV}")

    ids = torch.randint(0, 1024, (1, 8), device=DEV)
    with torch.no_grad():
        # 1) plain forward
        out = model(input_ids=ids, use_cache=False, logits_to_keep=0)
        assert tuple(out.logits.shape) == (1, 8, 1024), out.logits.shape
        assert torch.isfinite(out.logits).all()
        full = out.logits

        # 2) cache decode vs full prefill
        o1 = model(input_ids=ids[:, :6], use_cache=True, logits_to_keep=1)
        pre_err = (o1.logits[:, -1].float() - full[:, 5].float()).abs().max().item()
        assert pre_err < 0.08, pre_err  # prefill last-token logits: 6-token vs 8-token forward, bf16 rounding only
        past = o1.past_key_values
        steps = []
        for i in range(6, 8):
            oi = model(input_ids=ids[:, i:i + 1], past_key_values=past, use_cache=True, logits_to_keep=1)
            past = oi.past_key_values
            steps.append(oi.logits[:, -1:].float())
        dec = torch.cat(steps, dim=1)
        ref = full[:, 6:8].float()
        err = (dec - ref).abs().max().item()
        top1 = (dec.argmax(-1) == ref.argmax(-1)).tolist()
        assert all(all(x) for x in top1), f"top1 mismatch {top1}"
        assert err < 0.08, err
        print(f"[tiny] decode-step vs prefill: prefill_err={pre_err:.4f} decode_maxerr={err:.4f} "
              f"(scale {ref.abs().max().item():.2f}) top1={top1}")

        # 3) long context: chunk path (T=200 > 64) vs incremental recurrent
        long_ids = torch.randint(0, 1024, (1, 200), device=DEV)
        t0 = time.time()
        lo = model(input_ids=long_ids, use_cache=False, logits_to_keep=0).logits
        torch.cuda.synchronize()
        t_long = time.time() - t0
        o = model(input_ids=long_ids[:, :196], use_cache=True, logits_to_keep=1)
        past = o.past_key_values
        outs = [o.logits[:, -1:].float()]
        for i in range(196, 200):
            oi = model(input_ids=long_ids[:, i:i + 1], past_key_values=past, use_cache=True, logits_to_keep=1)
            past = oi.past_key_values
            outs.append(oi.logits[:, -1:].float())
        d2 = torch.cat(outs, dim=1)
        r2 = lo[:, 195:200].float()
        err2 = (d2 - r2).abs().max().item()
        match2 = (d2.argmax(-1) == r2.argmax(-1)).float().mean().item()
        assert match2 == 1.0, match2
        assert err2 < 0.1, err2
        t0 = time.time()
        model(input_ids=long_ids, use_cache=False, logits_to_keep=0)
        torch.cuda.synchronize()
        print(f"[tiny] long T=200 chunk path: {t_long:.2f}s (cold) / {time.time()-t0:.3f}s (warm); "
              f"vs incremental maxerr={err2:.4f} top1match={match2:.2f}")
    print("test_tiny_model: OK")


if __name__ == "__main__":
    main()
