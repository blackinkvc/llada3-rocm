import sys, types, importlib, json, copy, time, torch
meta = r"E:/LLaDA3-ROCm/weights/meta"
pkg = types.ModuleType("llada3_meta"); pkg.__path__ = [meta]; sys.modules["llada3_meta"] = pkg
cfg_mod = importlib.import_module("llada3_meta.configuration_llada3_moe_vl")
mod = importlib.import_module("llada3_meta.modeling_llada3_moe_vl")
raw = json.load(open(meta + r"\config.json"))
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
full = copy.deepcopy(raw); full["text_config"] = tc; full["vision_config"] = vc
for k in ("soldiff_config", "correction_head_config"):
    full.pop(k, None)
conf = cfg_mod.LLaDA3MoeVLConfig(**full)
print("text layers:", conf.text_config.num_hidden_layers, "experts:", conf.text_config.num_experts)
torch.manual_seed(0)
t0 = time.time()
model = mod.LLaDA3MoeVLModelLM(conf).to("cuda", torch.bfloat16)
print("built in %.1fs, params %.1fM" % (time.time()-t0, sum(p.numel() for p in model.parameters())/1e6))
# check attn impl
print("attn_implementation:", getattr(conf, "_attn_implementation", None), "| text:", getattr(conf.text_config, "_attn_implementation", None))
ids = torch.randint(0, 1024, (1, 8), device="cuda")
model.eval()
with torch.no_grad():
    out = model(input_ids=ids, use_cache=False, logits_to_keep=0)
print("fwd logits:", tuple(out.logits.shape), out.logits.dtype, "finite:", torch.isfinite(out.logits).all().item())
top = out.logits[0, -1].float().topk(3)
print("last top3:", top.indices.tolist(), [round(x,3) for x in top.values.tolist()])

# ---- cache decode check ----
from transformers.cache_utils import DynamicCache
with torch.no_grad():
    full = model(input_ids=ids, use_cache=False, logits_to_keep=0).logits
    o1 = model(input_ids=ids[:, :6], use_cache=True, logits_to_keep=0)
    print("past type:", type(o1.past_key_values).__name__, "len:", len(o1.past_key_values))
    past = o1.past_key_values
    l_step = []
    for i in range(6, 8):
        oi = model(input_ids=ids[:, i:i+1], past_key_values=past, use_cache=True, logits_to_keep=0)
        past = oi.past_key_values
        l_step.append(oi.logits[:, -1].float())
    ls = torch.stack(l_step, dim=1)
    err = (ls - full[:, 6:].float()).abs().max().item()
    print("decode-step vs full logits maxerr:", err, "| scale:", full[:, 6:].float().abs().max().item())
    # top1 match
    print("top1 match:", (ls.argmax(-1) == full[:, 6:].float().argmax(-1)).tolist())

# ---- long context: chunk path (T>64) vs recurrent incremental ----
with torch.no_grad():
    long_ids = torch.randint(0, 1024, (1, 200), device="cuda")
    t0 = time.time(); lo = model(input_ids=long_ids, use_cache=False, logits_to_keep=0).logits; torch.cuda.synchronize(); t_long = time.time()-t0
    o = model(input_ids=long_ids[:, :196], use_cache=True, logits_to_keep=1)
    print("o.logits", tuple(o.logits.shape))
    past = o.past_key_values
    outs = [o.logits[:, -1:].float()]
    for i in range(196, 200):
        oi = model(input_ids=long_ids[:, i:i+1], past_key_values=past, use_cache=True, logits_to_keep=1)
        past = oi.past_key_values
        outs.append(oi.logits[:, -1:].float())
    dec = torch.cat(outs, dim=1)  # positions 195..199
    ref = lo[:, 195:200].float()
    print("lo", tuple(lo.shape), "dec", tuple(dec.shape), "ref", tuple(ref.shape))
    err = (dec - ref).abs().max().item()
    print(f"long T=200 chunk-path fwd {t_long:.2f}s | chunk vs incremental maxerr={err:.4g} scale={ref.abs().max().item():.3f} top1match={(dec.argmax(-1)==ref.argmax(-1)).float().mean().item()}")
    t0=time.time(); lo2 = model(input_ids=long_ids, use_cache=False, logits_to_keep=0).logits; torch.cuda.synchronize(); print(f"second run {time.time()-t0:.3f}s")
