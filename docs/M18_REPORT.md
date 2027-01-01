# M18：AR decode 性能优化（二）— KDA 之外的瓶颈

> 日期：2027-01-01
> 环境：Windows + ROCm（Radeon 8060S / gfx1151，64GB 统一内存，GPU 池 ~47GB），Python `C:\Users\pamphile\AI\ComfyUI\venv`
> 相关文件：`src/llada3_rocm/stream_model.py`、`src/llada3_rocm/quant.py`、`probe/m18_*.py`、
> `probe/m5_accept.py`、`probe/m15_equiv.py`

## 1. 做了什么

M15 把 35 层 KDA 单 token decode 捕获成 CUDA Graph 后，剩余时间主要在 KDA 之外。
先做 host 侧分段剖析定位（`probe/m18_host_profile.py`），再逐项压缩：

| 项 | 默认 | 环境变量（关闭） | 结论 |
|---|---|---|---|
| W4 GEMV kernel 配置 `block_k=64, num_warps=1`（原 256:4） | **开** | `LLADA3_GEMV_CFG=256:4` | 采纳，expert_graph −3ms/步 |
| MLA 7 层整层 decode CUDA Graph | **开** | `LLADA3_NO_MLA_GRAPH=1` | 采纳，attn_mla 7.79→~5.5-6.0ms |
| RMSNorm 单 Triton kernel 快路径（92 次/步） | **开** | `LLADA3_NO_RMSNORM_FAST=1` | 保留（端到端 A/B 有利） |
| lm_head int8 行级量化 GEMV（仅 M=1 decode） | **开** | `LLADA3_NO_LMHEAD_W8=1` | 采纳，3.67→1.87ms/步 |
| gate / shared 辅助图（M18a） | 关 | `LLADA3_MLP_AUX_GRAPH=1` | 否决，见 §5 |
| g_idx pinned staging（M18a） | 关 | `LLADA3_GIDX_PIN=1` | 否决，见 §5 |
| expert graph tail 融合（M18a） | 关 | `LLADA3_EXPERT_TAIL_FUSE=1` | 否决，见 §5 |

### 1.1 W4 GEMV 调参（`probe/m18_gemv_tune.py`）

`gpu_w4_gemv` 新增 `num_warps` 参数（原固定 4）。8 专家微基准：

| 配置 | gate (768×2560) | up | down (2560×768) |
|---|---|---|---|
| 256:4（默认） | 116 µs | 119 µs | 143 µs |
| **64:1** | **55.9 µs** | 114.7 µs | 105.7 µs |

大模型单步 A/B（`m15_profile`）：expert_graph 25.2ms → 64:1 **21.5–22.3ms**（128:1 22.8，64:2 24.8）
→ 默认 `LLADA3_GEMV_CFG=64:1`。精度：`LAST_LOGIT_MAX` 24.125→24.25（token 序列不变）。

### 1.2 MLA 7 层整层 CUDA Graph（`_mla_*` 系列方法）

- 每层静态 KV 缓冲 `K (1,H,cap,qk)` / `V (1,H,cap,vd)` bf16，cap 起始 128，不够时 `_grow_mla_graph` 翻倍并重捕获；
  `pos` 为 1 元素 long device 张量，图内 `index_copy_(2, pos, key)` 写入新 token。
- 注意力在全 cap 上计算，用预计算的 additive mask（bf16 0 / `finfo(bf16).min`，按 cap 缓存、按 L 刷新）覆盖未写行。
- RoPE 的 cos/sin 静态缓冲 `(1,1,64)` bf16；输出静态 `out`；cache 层的 `keys/values` 保持为
  `K[:, :, :L+1]` 视图（`DynamicLayer` 的 keys/values/is_initialized/dtype/device），`snapshot_cache` 看到正确 shape。
- 外部 tensor（prefill 结果 / 恢复快照 / 多 token cat）按 `data_ptr` 判断后 `copy_` 进静态缓冲；
  不满足条件（非单 token、非 bf16、grad 开启、output_attentions、非 head_wise gate 等）回退原 forward。
- 实测：捕获 7 张 ~0.43s，显存 +~0.02GB，attn_mla GPU 7.79 → **5.5–6.0 ms**。

### 1.3 lm_head int8 GEMV（`probe/m18_lmhead_w8.py`）

- `quantize_w8_rowwise(weight, chunk=8192)`：`@torch.no_grad()` + detach + 分块，避免 autograd 保留中间量
  （首版泄漏 3.6GB GPU + 4.6GB host，已修）。int8 权重占 0.402GB。
- `gpu_w8_gemv`：Triton 内核，grid 按行切 `BLOCK_N=8`，`BLOCK_K=512`，`num_warps=4`，按行 scale 输出 bf16；
  仅 `logits()` 中 `[1,1,2560]` bf16 走 W8 路径，其余 shape 回退 `lm_head`。
- 质量：10 步真实 decode hidden 上对 bf16 lm_head：top1 10/10、top5 5/5、meanabs 0.011、KL ~1e-4。
- 速度：bf16 3.584 ms → **1.867 ms**（3.67→1.87 ms/步）。

### 1.4 RMSNorm 快路径

`LLaDA3MoeRMSNorm.forward` 替换为单 Triton kernel `gpu_rmsnorm`（fp32 归约/rsqrt → bf16 → 乘 weight），
在 `patch_moe` / 图捕获之前安装（`_install_rmsnorm_fastpath`）。host 分段剖析中差异在噪声内，
但端到端 all-on A/B 包含它（见 §3）。

## 2. 剖析基线（`probe/m18_host_profile.py`，6 步均值，miss 50.7/步）

| host 段 | ms/步 | GPU event（`m15_profile`） | ms/步 |
|---|---|---|---|
| step_wall | 163.8（6.10 tok/s） | total_gpu | 166.4 |
| gate | 9.16 | attn_kda | 42.0 |
| **sync (`topk_idx.cpu`)** | **40.33** | attn_mla | 7.79 |
| submit | 1.65 | expert_graph | 23.65 |
| **load（miss 等待）** | **51.86** | gate | 3.13 |
| g_idx / g_flat | 8.94 / 0.19 | shared | 4.03 |
| replay / shared | 4.11 / 7.31 | moe_rest | 109.5 |
| mlp_host / attn_host | 127.67 / 23.90 | miss_host | 52.2 |
| lm_head / cast / argmax | 0.08 / 0.02 / 4.21 | | |

关键认识：① 每层 `topk_idx.cpu()` 的同步 ~1ms/层（40ms/步）是 gate kernels + 排队 GPU 工作的真实等待；
② load 52ms 是盘读等待；③ 空闲队列下小图 replay 很便宜（gate 0.078ms、shared 0.050ms、eager 0.152/0.102），
但背靠背 40 层 × gate 图 = 15.3ms/tour，**小算子单独成图更慢** → 每层一张图才划算。

## 3. 端到端

| 场景 | M15c（M15 基线） | M18 all-off | **M18 all-on（默认）** |
|---|---|---|---|
| 200 token（`m5_resident --per-layer 208 --new 200`） | 6.43 tok/s | 6.38–6.39 | **6.70–6.74 tok/s**（148.4–149.3 ms/步） |
| 504+128（`m5_accept --new 128`） | 7.71 tok/s（129.8ms） | 7.65 tok/s（130.7ms） | **8.33 tok/s**（120.1ms，last50 **8.56 tok/s**） |

504+128 验收（`probe/_m18_accept_ON.json`）：init 22.2s、gpu_alloc 38.10GB、prefill **13.13s**、
avg 120.1 / median 114.4 / min 92.5 / max 390.5 ms、hit **93.3%**、**0.071 GB/token**、
gpu_peak **38.62GB**、host_peak **14.56GB** → 7 项 DoD **全部 PASS**。

## 4. 等价性

- `probe/m15_equiv.py`（默认全开）：`TOKENS1 [13, 198, 32, 3782, 42669, 198, 33, 5402, 6778, 198, 34, 5187]`、
  `TOKENS2 [264, 5248, 198, 35, 3516, 354]` 与 M15 完全一致；`LAST_LOGIT_MAX 24.25`（64:1 GEMV 所致，原 24.125）、`ARGMAX 2211`。
- `probe/m18_mla_equiv.py`（200-token 提示 → 6 步 decode → snapshot/restore 换 cache → 4-token 多 token 步 → 4 步 decode）：
  MLA 图 ON/OFF token 序列一致（MAX 19.5 vs 21.0）。`m18_mla_diff`：prefill logits 完全一致（0.0），
  后续 decode 步 logits maxabs 1.66 / meanabs 0.245（bf16 归约顺序差），argmax 相同。
- 504+128 真实对话提示下 ON/OFF 首 token 翻转：OFF 468 `' The'` vs ON 13997 `' Paris'`，
  OFF top5 margin 仅 0.188（13.188 vs 13.0）——小边界上的 logit 顺序差，不是 bug；故该场景只比速度/指标，不比文本。
- 回归：`pytest -q tests` **73 passed**。

## 5. 被否决的方向（代码保留为 opt-in，默认关）

- **gate / shared 辅助图（M18a）**：单层 idle replay 快（0.078/0.050 vs eager 0.152/0.102），但 40 层连续 tour 15.3ms，
  整步 183.8ms（5.44 tok/s）比基线 163.8ms 更慢（gate 41.7ms、shared 21.1ms、replay 14.5ms）。
- **g_idx pinned + non_blocking**：g_idx 8.94→1.19ms，但整步 171.05ms vs 基线 164.96–165.35ms；
  pinned H2D 后续 replay 从 3.80ms 涨到 14.36ms。
- **expert graph tail 融合**（加权求和 + shared + add 进图）：host mlp 124.97→119.53ms，但 GPU expert span 34.51ms
  vs 分段 25.47+4.21+~2ms，整步 169.4 vs 172.0ms（早先轮 166.8 vs 158.9–162.5 更慢）→ 无稳定收益。
- 原则记录：小算子单独成图在排队 GPU 队列下反而放大发射成本；`copy_`（pageable H2D）在 replay 内会同步 stream。

## 6. 剩余瓶颈（120ms/步 @ 504+128）

| 项 | 量级 | 说明 / 下一步 |
|---|---|---|
| KDA attn（35 层图内） | ~42 ms | 每层 ~1.18ms，图内 7 GEMV + 3 conv + recurrent |
| sync（`topk_idx.cpu`） | ~40 ms | 真实等待（gate kernels + 排在后面的 GPU 工作）；需先减少 GPU 队列深度或合并 gate 计算 |
| load（miss 等待） | ~52 ms（短 prompt 50 miss/步） | 盘读等待；与计算重叠已有 M15b 尝试（略慢） |
| expert_graph | ~21.5 ms | `64:1` 配置后 |
| lm_head / argmax | ~1.9 / ~4.2 ms | 可考虑 argmax 与 W8 融合 |
| MLP host 其余 | ~8 ms | Python 调度，分散 |
