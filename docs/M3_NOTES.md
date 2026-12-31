# M3 进展笔记：真实权重 router-first 流式 AR

> 状态：M3a 完成（shard 1 → 层 0–2 与 eager 参考逐位一致）。M3b（层 3–4）待 shard 2 完成；
> M3c（层 5 的首个 MLA 层）待 shard 3；全量 42 层 + 路线 C 参考 logits 仍为 M3 硬门槛。

## 1. 运行时设计（`src/llada3_rocm/stream_model.py`）

- **模型树 = 官方 HF 实现**：`weights/meta/modeling_llada3_moe_vl.py` 里的 `LLaDA3MoeModel`
  在 `meta` 设备上实例化（零显存 / 零内存，模块名、forward 代码与原版完全一致）。
  config 取 `LLaDA3MoeVLConfig.from_pretrained(meta_dir).text_config`，
  `_attn_implementation="eager"`（MLA 本来就只走 `eager_attention_forward`，
  且 eager 才会生成 4D additive causal mask）。
- **逐层流式**：给每个 decoder layer 挂 forward pre/post hook：
  - pre：`_load_layer(i)` 从分片读入该层全部**非专家**张量
    （attention / 两个 norm / MoE 的 `gate` + `shared_experts`，或 dense 层的 `mlp`），
    `load_state_dict(..., assign=True)` 替换 meta 参数；
  - post：`_release_layer(i)` 把该层参数打回 `meta`（`to_meta`）并丢弃该层专家。
  - 张量名由 `module.named_parameters()` 反推 → checkpoint 里 AR 不用的
    `*_conv1d_right` 等不会被读，也不会报错。
- **router-first MoE**：把每个 `LLaDA3MoeSparseMoeBlock.forward` 换成流式版本：
  1. `gate(hidden)`（fp32 路由 + expert_bias + 8 选 4 组 + norm + ×2.5）→ top-8；
  2. `torch.unique(topk_idx)` → 只对命中的专家 `experts[e].load_state_dict(assign)`
     读 3 个张量（gate/up/down，每个 3.93MB，3 个 11.8MB）；
  3. **先 ensure 完本批所有专家，再 `moe_infer`，算完才 `pool.trim()` 做 LRU 淘汰**；
  4. 共享专家照常加。
  - 踩坑：一开始在 ensure 里边 ensure 边淘汰，prefill（N token 最多 8N 个不同专家）
    配上小 capacity 会在 `moe_infer` 用到前把专家打回 meta → 生成错词。
    单测 capacity=16 + 5-token prefill 抓到了这个问题。
- **TrackedCache(DynamicCache)**：`get_seq_length()` 显式返回已喂入 token 数。
  官方 `LLaDA3MoeModel.forward` 问的是 `get_seq_length(layer_idx=5)`（首个 MLA 层）；
  分片没下全、把 `layers` 截断到 3 层时没有 layer 5，会拿到 0 → mask 形状错。
- **greedy 解码**：prefill T≤64 → KDA 走 `fused_recurrent_kda`；decode 1 token 同路径。
- **分片缺失保护**：`_read` 会检查 `shard_dir/<shard>` 是否存在，没下到的分片给出明确报错。

## 2. 验证（shard 1：层 0–2，含层 2 的 512 个专家）

`probe/m3_stream_real.py` / `tests/test_stream_real.py`：

| 项 | 结果 |
|---|---|
| 流式 vs 参考（参考 = 官方 forward 原样，层 0–2 全部张量含 512 专家 materialised 到 GPU，8.31GB） | logits **max abs diff = 0**，7/7 位置 top-1 一致，生成 token 完全相同 |
| 测试（capacity=16 触发 LRU 淘汰） | 通过（修掉 mid-forward 淘汰 bug 后） |
| prefill+2 decode 耗时（流式，权重在 OS cache） | 2.94s（另冷编译一次 ~40s） |
| 3 层统计 | reads 315，总读 3.92GB（含初始化 emb+lm_head 1.61GB）；每 forward 层权重 ~581MB + 专家 8×11.8MB/token |
| 参考模型耗时 | 0.05s（全 resident，仅作对照，不作性能目标） |

注：只跑 3 层时生成文本当然是乱码（模型没跑完），对拍的是**同一子集**的 logits 是否逐位一致。

## 3. 环境事实

- ComfyUI venv：transformers **5.22.1**（官方 modeling 按 4.56.2 写；实测导入/前向可用，
  仅 `rope_scaling` / `AttentionMaskConverter` deprecation warning）。
- venv 里原本没有 pytest → `pip install pytest`（9.2.0）。
- 官方 modeling 文件用相对导入（`from .configuration_llada3_moe_vl import ...`），
  必须通过 package stub 导入：`sys.modules["llada3_official"].__path__ = [meta_dir]`。

## 4. 下一步

1. shard 2 下载完 → 层 0–4 对拍（新增一个 KDA MoE 层，结构同层 2）。
2. shard 3（含**层 5 = 首个 Gated MLA**）→ 补 MLA 路径验证：
   键形状（`q_proj/kv_a_proj_with_mqa/kv_b_proj/dense/g_proj` 等）、
   RoPE `rope_interleave`、KV cache `DynamicCache.update(layer_idx=5)`、
   KDA 层 0–4 的 `TrackedCache` 与 MLA KV 并存。
3. 全量 24 分片（232.6GiB）下载完 → 42 层全量 AR：预计 BF16 约 4.24GB/token
   （E: 0.91GB/s → ~5s/token）；随后 M4（W4 量化放 C: NVMe）。
4. 路线 C 参考 logits：租云机跑 SGLang fork 导 50 prompt top-k 到 `bench/ref_logits/`（M3 硬门槛）。
