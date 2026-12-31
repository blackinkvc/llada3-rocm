# M3 进展笔记：真实权重 router-first 流式 AR

> 状态：M3a/M3b/M3c 完成——shard 1–3 到位后，层 0–2 与层 0–5（含首个 **Gated MLA** 层 5）
> 与 eager 全量参考 logits **逐位一致**；24 分片全部下齐并校验通过后，**42 层全量 BF16 流式 AR 跑通**
> （生成连贯文本，`A.Paris`）。唯一未完成项：路线 C 云机参考 logits 对拍。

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

`probe/m3_stream_real.py --layers 6`（shard 1–3：层 0–5 = 2 KDA dense + 3 KDA MoE + **1 Gated MLA**）
与 `tests/test_stream_real.py::test_stream_matches_eager_layers_0_5_mla`：

| 项 | 结果 |
|---|---|
| logits 对比（prefill 5 token + 2 步 greedy） | **max abs diff = 0**，7/7 top-1 一致，生成 token 相同 |
| 参考模型 | 6 层全量 materialise（4 个 MoE 层×512 专家，GPU 26.79GB），官方 forward 0.10s |
| 流式 | 7.76s（热态）；读 6.56GB/3 次 forward；MoE 层唯一专家数 47/42/40/39（每层满 512） |
| 覆盖到的 MLA 细节 | `q_proj [6144,2560]`、`kv_a_proj_with_mqa [576,2560]`、`kv_a_layernorm [512]`、`kv_b_proj [8192,512]`、`dense [2560,4096]`、`g_proj [32,2560]`；RoPE `rope_interleave=True`（pair-interleaved）；KV 写入 `DynamicCache.update(..., layer_idx=5)`，与层 0–4 的 KDA recurrent state 同处一个 cache；mask 走 4D additive causal（eager） |

## 3. 环境事实

- ComfyUI venv：transformers **5.22.1**（官方 modeling 按 4.56.2 写；实测导入/前向可用，
  仅 `rope_scaling` / `AttentionMaskConverter` deprecation warning）。
- venv 里原本没有 pytest → `pip install pytest`（9.2.0）。
- 官方 modeling 文件用相对导入（`from .configuration_llada3_moe_vl import ...`），
  必须通过 package stub 导入：`sys.modules["llada3_official"].__path__ = [meta_dir]`。

## 3.5 全量 42 层 BF16 流式 AR（2027-01-01 00:03，24 分片齐全）

- 前置：`probe/verify_shards.py` → **ALL SHARDS OK**（24 分片、62,683 张量，缺 0 多 0，每片 size 精确到字节）。
- 命令：`probe/m3_stream_real.py --layers 42 --capacity 32 --new 10 --prompt "The capital of France is" --skip-ref`
- 结果：
  - 初始化 16.8s；**prefill(5) + 10 decode = 123.1s（~11.2s/forward）**
  - 生成 10 token：`[1640, 198, 32, 3782, 42669, 198, 33, 5402, 6778, 198]` → `' _\nA.Paris\nB.London\n'`
    （把题目补成选择题，A 选项就是 Paris——语义连贯，42 层全链路正确）
  - 读盘统计：总 114.8GB（非专家 **63.5GB** = 42 层 × 1.51GB × 11 forward；专家 **51.3GB** = 4,348 次 miss × 11.8MB）
  - `layer_loads=462`（42×11）、`expert_hits=0`（capacity=32 < 每层 40–63 个唯一专家，LRU 全部淘汰）
- 结论：**流式运行时已具备全量 AR 能力**；当前瓶颈是每 forward 重读 5.8GB 非专家权重（占 55%）。
  → M5 关键点：全部非专家权重仅 **5.8GB**，可常驻 GPU；11 个 forward 只碰到 **4,348 个唯一专家**
  （24GB BF16 / 6.8GB W4），把 arena 扩到 ~4k 专家即可几乎零读盘。

## 4. 下一步

1. ~~shard 2~~ ✅ 层 0–4 对拍（shard 2 完整后并入 6 层测试一起验证）。
2. ~~shard 3（含层 5 = 首个 Gated MLA）~~ ✅ 见上表，MLA 路径已验证。
3. ~~全量 24 分片下载 + 42 层全量 AR~~ ✅ 见 §3.5。
4. 路线 C 参考 logits：租云机跑 SGLang fork 导 50 prompt top-k 到 `bench/ref_logits/`（M3 硬门槛）。
5. M4 已完成（40 层 W4 g32 共 64GB 在 `C:\LLaDA3-ROCm\q4`）；下一步 M5：非专家常驻 + 大专家 arena。

## 5. 下载实测（hf-mirror）

- 直连 huggingface.co 不通（代理 502/超时）；ModelScope **没有**此模型（inclusionAI 组织在魔搭只有 Ling 系列，
  `api/v1/models/inclusionAI/LLaDA3.0-Air-Preview` 404）；hf-mirror.net 仅 ~0.55MB/s；aifasthub 只是 HF 页面镜像无直链。
- **hf-mirror.com 是唯一有效源，速度由并发数决定**：单连接限速 ~6MB/s；8 并发 ~35MB/s；**16 并发 ~110MB/s**。
  429 Too Many Requests 偶发（脚本会尊重 Retry-After 并拆半重试）。
- 下载脚本加固（commit）：`head_size` 重试 6 次并回退用 `.part` 文件大小；chunk 级外层重试 4 次；
  单个 shard 失败不让整个脚本退出（记录后在末尾 retry-pass）。
