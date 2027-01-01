# M5 进展笔记：常驻非专家 + 每层配额专家 arena + W4 g32 单步

> 状态：M5a 完成并实测 42 层 200 token 连续生成；M5b（expert-major prefill）与
> M5c（decode 批量 pinned 读）完成后：**512-token prefill 16.7–17.4s，稳态 decode 2.58 tok/s**。
> 线路：`C:\LLaDA3-ROCm\q4`（40 层 W4，64GB），BF16 分片只在 init 时读一次非专家（5.63GB）。

## 1. 设计（`src/llada3_rocm/stream_model.py`）

- **非专家常驻**（`resident_layers=True`）：init 时把 42 层 attention / norm / router gate /
  shared_experts / dense mlp 全部 materialise 到 GPU（5.63GB）+ embed + lm_head（1.61GB）
  = **7.34GB**，此后不再有 per-forward 层权重加载（M3 时每 forward 重读 5.8GB，占当时读量 55%）。
  router gate 权重在常驻模式下转存 fp32（官方 `gate.forward` 每层每次 `weight.type(float32)` 会拷贝 5MB×40/步）。
- **逐层配额 LRU 专家 arena**（`ExpertLRU(per_layer_capacity=64)`）：40 个 MoE 层各 64 槽，
  slot 是 BF16 反量化后的专家（11.8MB）；`ensure` 命中即 `move_to_end`，`trim(layer_idx)` 在
  `moe_infer` 之后按层淘汰最久未用；无 per-layer 时退化为全局 LRU（M3 行为）。
  64 槽/层 → 40×64×11.8MB = 30.2GB，实测 `gpu_alloc 34.4GB`（200 token 后 37.8GB，峰 37.85GB）。
- **q4 专家极速加载**（miss 路径）：一次 3.32MB 读 + **一次** H2D 整条记录拷贝 → GPU 上按字节切片直接
  反量化。反量化用 **Triton 融合内核** `gpu_unpack_g32`（`quant.py`，gfx1151 可用）：
  单矩阵 768×2560 = **0.06ms**（torch 元素级 unpack 0.15–0.5ms，CPU unpack 5.7ms）。
  单次 miss 端到端 ~2.7ms（读 0.9 + H2D 0.4 + unpack 0.2 + assign/开销）。
- **Decode 快路径 MoE**（`_stream_moe_forward`，n_tok==1）：
  - 每层一次 `topk_idx.cpu().numpy()`（本来就需要的同步），用它同时做路由加载与分组；
  - 8 个专家共享同一个 token → 直接 `F.linear(flat, w)` 内联官方 `LLaDA3MoeMLP.forward`
    （跳过 8×40=320 次 nn.Module.__call__ 与每专家的 gather 索引张量 H2D）；
  - 加权求和顺序与官方 `moe_infer` 一致（k 序 sum），数值位一致。
  - prefill（n_tok>1）仍走分组 gather 路径。
- **E: 盘 IO 重试**：`weights.SafetensorsFile.read_bytes` 对 OSError 重开文件重试 6 次
  （T7 Shield 在持续大流量下会偶发掉盘 / WinError 1117 / Errno 22）。

## 2. 实测（42 层全量，prompt "The capital of France is"，W4 g32 专家）

| 配置 | 结果 |
|---|---|
| `--per-layer 56 --new 12`（初始版，CPU 反量化） | 1.81 s/tok，hit 55%，GPU 31.7GB |
| 去 sync + GPU unpack + 快路径（`--per-layer 64 --new 16`） | 0.67 s/tok（min 396ms），hit 61% |
| **`--per-layer 64 --new 80`** | **平均 574ms/tok（1.74 tok/s）；末 20 步 486ms（2.06 tok/s），min 330ms** |
| **`--per-layer 64 --new 200`**（连续 200 token，不崩） | 平均 606ms（1.65 tok/s），末 50 步 586ms（1.71），min 274ms |
| `--per-layer 72 --new 60` | 41.5GB（超 40GB 预算）收益不明显 → 不用 |

200 token 统计：**hit 71.6%**（46,388 hit / 18,446 miss），专家读盘 61.2GB → **0.31 GB/token**
（目标 ≤0.35 / 门槛 ≤0.5 ✓）；`gpu_alloc 37.8GB`；`layer_loads=42`（仅 init）。
生成文本（W4 专家量化后仍连贯）：

```
.\nA.Paris\nB.London\nC.Berlin\nD.Madrid\nA\nThe problem is asking for the identification of
the capital of France from a list of options.\nThis is a straightforward factual question
that requires basic geographical knowledge. The correct answer is Paris.\n
```

- prefill 5 token：7.8–9s（冷启动 1,154 次专家 miss）；单 token decode 稳态 ~0.5s。
- 与 BF16 流式版（M3c）对比：`A.Paris\nB.London` 一致，W4 仅首 token（`' _'` vs `'.'`）不同，
  语义完全一致（无参考 logits 门槛下的定性验证）。
- 单测：`tests/test_m5_resident.py` 3 项通过——resident vs streaming（同 q4 权重）logits 位一致；
  quota=4 强制逐层淘汰仍位一致；Triton unpack 与 torch 参考 bit-exact。
- 回归：`tests/test_stream_real.py`（3 层 / 6 层逐位一致）与 `tests/test_quant.py` 全部通过。

## 3. 与 M5 验收对照

| 项 | 门槛 | 实测 |
|---|---|---|
| GPU 侧内存 | ≤40GB | 34.4GB（200 token 末 37.8GB） ✓ |
| 速度 | ≥2 tok/s | **2.58 tok/s**（M5c，200 token 平均 387.4ms，min 255.6ms） ✓ |
| 均盘读 | ≤0.50GB/token（目标 0.35） | **0.31 GB/token** ✓ |
| 命中率 | ≥60% | **71.6%** ✓ |
| 连续 200 token | 不崩 | ✓（rc=0，输出与 M5a 完全一致） |
| 512-token prompt TTFT | ≤60s | **16.7–17.4s**（M5b，504-token prompt） ✓ |

## 4. 下一步（原始假设；第 1/2 项已在 §5/§6 完成）

1. **512-token prefill / TTFT**：现在 prefill 会把该层 512 个 token 触达的专家全部 materialise
   （单层峰值 ~6GB），且 `n_tok>1` 走逐专家 Python gather 循环。优化方向：prefill 专用
   **expert-major** 路径（按专家顺序顺序读 1.7GB/层 + 算术批量），预计 TTFT 可压到 ≤30s。
2. **稳定 ≥2 tok/s**：剩余开销 ~ 稳态 560ms = 注意力/主干 ~80ms + gate ~30 + 专家计算 ~65
   + miss 加载 ~150–250ms（~60–90 miss/步，已接近「新专家首次出现」下限）+ 同步/调度开销。
   - 或走 **W4 packed arena**（3.3MB/slot，同样 30GB 可放 9,000 槽 = 225/层）：命中率↑ 但每个命中
     都要反量化（320×0.2ms=64ms），净收益一般；
   - 或继续抠 gate/topk（~30ms）与注意力（fla 内核 ~80ms）。
3. **E: 盘风险**：T7 在持续 IO 下已多次瞬断（23:06/23:11/00:0x/12:30+），已给 `weights.py` 加读重试、
   下载日志迁移到 C:；BF16 分片内容无校验和，长期依赖前建议换线/换口或做抽样内容校验。

## 5. M5b：expert-major prefill（TTFT 57.6s → 16.7–17.4s，504-token prompt）

- **新路径** `_prefill_moe_layer`（n_tok>1 且 q4 专家）：`_Q4Reader` 8 线程把
  **8 次 `readinto` 直写 pinned 缓冲**（单线程 3.32MB 仅 1.9GB/s，8 线程 ~15GB/s），
  按 32 专家一块双缓冲，整块 pinned→GPU H2D（~50–75GB/s，pageable 仅 10GB/s），
  GPU 上 Triton 反量化；未缓存的专家解到 scratch 直接算，层末只保留 token 数最高的
  `per_layer_capacity` 个专家进 LRU（`commit_prefill`）。
- **归约顺序**：按 `(token,k)` 回填后对 k 求和（还原官方 `moe_infer: new_x[idxs] = outs`），
  必须带**逆置换** `out_pairs[order_gpu] = out_sorted`（少了它 5 token 小测过、504 token maxdiff 12）。
- 实测：504-token prefill **16.7–17.4s**（MoE 14.8s、10,791 miss、attention/rest 1.9s），
  baseline（处处 stream）57.6s（MoE 45.4s）→ **2.3–3.3×**；同轮同实例 A/B 新 17.35s vs 旧 40.44s。
  与旧路径 42 层 logits **maxdiff 0.0**（逐位一致，N=5/40/504 全过）。
- `weights.read_bytes` 重试修复：`open()` 失败也在重试循环内捕获 OSError（E: 瞬断时不再直接抛
  FileNotFoundError），重试 6 次、间隔 0.3+0.5·attempt。

## 6. M5c：decode 批量 miss 加载（稳态 566ms/步 → 387ms/步，1.77 → 2.58 tok/s）

- 剖析（`probe/m5_step_profile.py`，24 步预热后 4 步）：稳态 **566ms/步 = miss 加载 349ms（62%）
  + attention/其它 217ms**；每步 115–148 miss × ~3.0ms（单线程读 1.8 + pageable H2D 1.0–1.4
  + unpack 0.15/矩阵）。命中率 71.6% 不变，所以关键是压低单个 miss 成本。
- 方案（decode n_tok==1，`rt.decode_batched_load=True`）：
  1. gate 后按 `is_loaded` 把本层 k 个专家切成 hit / miss；
  2. hit 先启动 GPU 计算，同时 miss 的 3.3MB 记录按 `_dec_splits=2` 段由 8 线程池**并行 pinned 读**
     （`_Q4Reader.submit_ranges`）；~3 miss → 6 个 1.66MB 任务一波读完 ≈ 0.9ms；
  3. 一条 `staging[:n*eb].copy_(pinned, non_blocking=True)` 整块 H2D → GPU 按切片 Triton unpack →
     `load_state_dict(assign=True)`；随后算 miss 专家；
  4. 统计/LRU 走 `pool.register_miss`（与 `ensure` 相同的配额记账），层末照常 `trim(li)`。
- 实测（`--per-layer 64 --new 200`）：**平均 387.4ms/token = 2.58 tok/s**（min 255.6ms，max 890.1ms），
  200 token 输出文本、hit/miss 计数（46,384/18,450，hit 71.5%）与 M5a **完全相同**；
  `gpu_alloc 37.9GB`。`probe/m5c_verify.py`：13 步逐步 logits **maxdiff 0.0**。
- 单测新增 `test_batched_decode_load_is_bit_identical`（逐 4 步 decode，开关对比位一致）。
- 剩余：387ms = miss（~100/步 × ~1.2ms）+ attention/其它 ~217ms；再提速需压 attention/gate
  调度（~40 次/步同步 + 2000+ 小 kernel）或 W4 packed arena（同显存 4× 槽位）。

## 7. M5d：验收闭环（长上下文 + 正确性证据 + 权重校验，2027-01-01）

- **验收脚本** `probe/m5_accept.py`（504-token prompt → 128 token，一条命令产出 DoD 全部指标 + JSON）：
  TTFT **16.05s**、decode **312.6ms = 3.20 tok/s**（末 50 步 3.31）、hit **69.0%**、**0.329 GB/token**、
  GPU 峰值 **38.1GB**、主机峰值 **9.22GB**、最终上下文 632 token 连续生成不崩（输出连贯）。
  报告：`docs/M5_REPORT.md`；日志 `C:/LLaDA3-ROCm/m5_accept.{log,json}`。
- **正确性证据** `probe/m5_vs_bf16.py`：W4 常驻 vs 官方 BF16 流式（42 层，teacher forcing 同序列 12 位置）：
  top-1 一致 **11/12（92%）**，仅 pos0 不同（`.` vs ` _`），KL 均值 **0.0227**，logits 最大差 1.3–3.0；
  BF16 流式 12 token 读 124.2GB / 142.4s（对照 W4 0.31GB/token）。
- **权重校验** `probe/verify_weights.py`：
  - `content`：8 个随机 (layer, expert) q4 反量化 vs 官方 BF16 相对 L2 误差 0.0971–0.0977（符合 W4 g32 预期）；
  - `build`/`check`：`C:/LLaDA3-ROCm/weights_manifest.json` = 40 个 q4 文件全量 SHA-256（67.9GB，65s）
    + 24 个 BF16 分片大小与头/中/尾 3×1MB 块哈希；`check --fast` 通过。E: 盘内容变化可被发现。

## 8. M5e：packed W4 专家 arena（3.20 → 3.84 tok/s；同显存 3.55× 槽位）

- **动机**：bf16 专家槽 11.8MB/个，同显存 30GB 只能放 ~2,500 槽（~64/层）；packed 记录
  **3.32MB/个**（`layer_XX.q4` 每专家 3,317,760B：三矩阵 packed nibble + fp16 scales/32），
  208 槽/层 × 40 层仅 **27.6GB**（+7.34GB 常驻 = 34.95GB alloc，峰值 35.48GB）。
- **实现** `PackedExpertArena`（`stream_model.py`）：GPU uint8 槽位张量
  `slots[40, 208, eb]` + 每层 `OrderedDict{expert: slot}` LRU + `_free` 空闲表；
  - 命中：记录留在槽位内，`gpu_unpack_g32` 反量化到共享 3 矩阵 bf16 scratch
    （`_prefill_scratch`，gate/up/down）→ 内联 MLP；不写回专家参数；
  - miss：8 线程 pinned 并行读（decode `_dec_splits=2`，层内 8 miss 一次读）→ 直接拷进
    新分配的槽位（`alloc` 先取空闲，再按 LRU 淘汰、保留本层本次 desired 集合）→ 反量化计算；
  - prefill：`_prefill_moe_layer` 的 desired（最常用 top-capacity）走 `commit_prefill`；
    从 staging 异步拷入槽位后解到 scratch（staging 下一 chunk 才覆写）。
- **实测**：42 层 packed vs bf16 arena **逐位一致**（maxdiff 0.0，hit/miss 计数相同）；
  504+128 验收：avg **260.5ms = 3.84 tok/s**（末 50 步 3.99），hit **92.1%**，**0.084 GB/token**，
  GPU 峰值 35.48GB；200-token 短 prompt：257.8ms = **3.88 tok/s**，hit 85.25%，0.23GB/步。
- 日志：`C:/LLaDA3-ROCm/m5e_accept_208.{log,json}`、`m5e_200.log`、`m5e_verify42.log`；
  提交 `628d5cf`。

## 9. M5f：torch 版 CUDA Graph（短 prompt 3.84 → 4.58 tok/s）

- **剖析**（`probe/m5f_trace.py`、`probe/m5f_micro.py`、`probe/m5f_phase.py`，cuda-event 逐层统计）：
  稳态 205–265ms/步 ≈ MoE 逐层 span 合计 ~144ms（40 层 × ~3.5ms，其中大量是 kernel 启动空隙，
  单专家 unpack+MLP 微基准仅 228µs × 320 = 73ms）+ attention/norm/residual ~41–49ms
  + 层外（embed/lm_head/输入）~13.5ms + 每层 topk 同步。
- **实现**：每个 MoE 层首次 decode 时用 `torch.cuda.CUDAGraph` 捕获「8 专家整块计算」：
  `index_select(slot_view, idx) → _g_stg` → 3× `gpu_unpack_g32` → F.linear(silu(gate)·up) →
  down → `_g_y[k,1,2560]`；固定缓冲 `_g_idx[k]`、`_g_flat[1,2560]`、`_g_y`、`_g_stg`；
  捕获前在 side stream 预热 2 次；每步仅 2 次小 H2D（`_g_idx`、`_g_flat`）+ `graph.replay()`。
  graph 按 `lim` 共享（仅 None / 4 两套）。与 eager 逐位一致，token/logits maxdiff 0.0。
- **实测**：200-token 短 prompt **218.5ms = 4.58 tok/s**（min 162.3ms）；单次 replay ~1.3ms
  （40 次/步 ≈ 52ms，原语合计 ~32×0.65ms）。
- 日志：`C:/LLaDA3-ROCm/m5f_trace.log`、`m5f_micro.log`、`m5f_200.log`。

## 10. M5g：融合 W4 反量化 GEMV + 每层 graph（4.58 → 5.79 tok/s / 短 prompt 5.43）

- **融合 GEMV**（`quant.py`：`_w4_gemv_kernel` Triton，grid `(ne, ROWS)`，block_k=256）：
  直接从槽位 packed 记录读 nibble + scale（**不再解到 bf16 scratch，也不再 staging gather**），
  权重转 bf16 后与 x 相乘、fp32 累加、输出 bf16。gate/up 共用 x（`shared_x=True`），
  down 用 act[k,768]；`gpu_w4_gemv(...)` 封装。
- **每层一张 graph**（`slot_view(layer_idx)` 不同）：捕获 3 个 GEMV + silu/clamp(lim)/mul/copy；
  另有 `prebuild_expert_graphs()` 在 init/prefill 后一次性捕获 40 张图（**0.46–0.48s**），
  把「首步懒捕获」的 4.7s 一次性尖峰（含 Triton JIT）移出 decode 计时。
- **实测（42 层全量）**：
  - 504+128 验收（`m5g_accept_208.{log,json}`）：TTFT **13.47s**，decode avg
    **172.6ms = 5.79 tok/s**（median 162.4，min 130.1，max 376.0；末 50 步 176.9ms = 5.65），
    hit **92.7%**（37,652/40,640），**0.078 GB/token**，GPU 峰值 **35.48GB**，主机峰值 5.07GB；
    DoD 7 项全 PASS（含 target 0.35 GB/tok）。
  - 短 prompt 200-token（`m5g_200b.log`）：**184.3ms = 5.43 tok/s**（min 131.9，max 324.6）。
- **正确性**（`probe/m5g_verify.py`，全 42 层 5 prompt + 5 decode）：
  - eager packed vs torch-graph（M5f）：**逐位一致**，maxdiff 0.0；
  - eager vs fused-graph（M5g 默认）：6 个位置 token 完全相同 `[13,198,32,3782,42669,198]`；
    logits maxdiff 0.984（max|logit| 19.62，bf16 间距 0.125 ≈ 8 ulp 累积），71% 元素非零；
    相对分布的 **KL 均值 4.2e-4、最大 1.7e-3**（远小于 W4 vs BF16 的 0.023）。
    差异来源：fp32 累加顺序不同导致每层 ~1 bf16 ulp 舍入差，经 42 层残差放大。
  - 3 层切片：fused vs eager maxdiff 0.03125（1 ulp）。
- **测试更新**（8 passed）：3 个缓存/量化策略测试显式 `use_fused_gemv=False; use_expert_graph=False`
  做逐位断言；新增 `test_fused_gemv_path_matches_within_ulp` 校验默认路径（token 一致、3 层切片
  diff ≤ 0.0625、确实捕获了 graph）。
- **剩余开销 / 下一步**：172.6ms/步仍含：host 等在途 pinned miss 读（每条 future 同步）、
  gate/topk 与小 kernel 的 Python 调度、attention/KDA（35 层 KDA + 7 层 MLA）~40–50ms、
  lm_head/采样前处理 ~13ms。可继续：把 gate/topk 纳入 graph 或融合、miss 读预取与计算重叠、
  以及计划中的 **M6 Self-Spec 投机解码**（目标 tpf ≥ 2.0）。

## 11. M6 Self-Spec（后续阶段，详见 `docs/M6_REPORT.md`）

- 在 M5g 之上新增 `selfspec.py`：BD 双向预览（KDA 块内双向 conv + 正/反扫描；MLA 块内双向）+ 因果验证
  （逐位置 KDA 状态/conv 快照 + MLA 块内 KV）+ 贪心/采样拒绝采样 + `commit_verify`。
- `stream_model.py` 新增加速路径 `_spec_moe_layer`（仅 `_spec_pass=True` 的投机 pass）：路由后立即异步读
  miss，命中对先用 3 次 `gpu_w4_gemv` 计算与盘读重叠；`_prefill_moe_layer` 加 `prune` 参数（`_capped_moe`
  用 `prune=False` 避免清空共享 arena）。普通 prefill/AR 仍走 M5 位一致路径。
- 42 层实测（width 8，warm）：**5.83 tok/s**、tpf **2.12**、mean_a 3.25、hit 93.3%、峰值 36.39GB；
  贪心输出与 AR **48/48 token 一致**；回归 `tests/test_m6_selfspec.py` + `tests/test_m5_resident.py` +
  `tests/test_quant.py` = 16 passed。

## 12. M7 OpenAI 兼容接口（详见 `docs/M7_REPORT.md`）

- 新增 `src/llada3_rocm/server.py`（纯标准库 `ThreadingHTTPServer`）：`ChatEngine`（chat_template jinja 渲染 → tokenize →
  AR 或 M6 贪心 self-spec token 流 → `reasoning_content`/`content` 增量、stop 截断、top_k/top_p/temperature 采样）+
  HTTP 层（`/v1/models`、`/health`、`/v1/status`、`/v1/chat/completions` 普通 / SSE chunked 流式、`stream_options.include_usage`）。
- 入口 `probe/m7_serve.py`；测试 `tests/test_m7_server.py`（13 项，假引擎覆盖 HTTP 契约）。
- 42 层实测：启动 ~20s；贪心 "capital of France"→`Paris`（冷 6.3s / 暖 1.33s，流式=非流式）；thinking 正确拆分；
  stop 截断正常；self-spec 暖态 3.9 tok/s / tpf 2.5（同题 AR 3.6）。回归 29 passed。
- 注意：少样本近并列（top-2 logits 在 bf16 下相等）时 self-spec 贪心可能与 AR 分叉（数值噪声）；默认引擎 AR。

## 13. M8 多轮前缀状态缓存（详见 `docs/M8_REPORT.md`）

- 新增 `src/llada3_rocm/prefix_cache.py`：`snapshot_cache` / `restore_cache` 深拷贝 `TrackedCache`
  （KDA 递推状态 `[1,32,128,128]` fp32 + 3 个短卷积状态 + MLA KV），`PrefixCache` 按 token id 前缀做 LRU
  （`max_entries=4, min_prefix=32, max_bytes=1.2GB`）；恢复时须给 `DynamicLayer` 设 `is_initialized=True`，
  否则官方 `update()` 的 lazy-init 会清空 MLA KV。
- `server.py`：`ChatEngine.prefix_cache`；AR 与 self-spec 两条 token 流都支持 `cache=restored, start=reused`；
  AR prefill 后、self-spec prefill `prompt[:-1]` 后各存一份快照，请求结束再存最终状态；`usage` 加
  `prompt_tokens_details.cached_tokens`，`/v1/status` 加 `prefix_cache`；CLI `--no-prefix-cache /
  --prefix-entries / --prefix-min / --prefix-max-mb`。
- 42 层实测（`probe/m8_prefix_bench.py`，greedy，max_new=32）：turn1 prompt 88 / cached 68，TTFT 4.337→**1.443s**；
  turn2 prompt 137 / cached 114，TTFT 4.521→**1.578s**；4 条快照（T=88/114/137/168）共 380MB。
  HTTP 流式冒烟：turn2 `cached_tokens=39`，`/v1/status.prefix_cache` 正常。
- `tests/test_m8_prefix_cache.py` 6 项（快照隔离、LRU/预算、6 层 KDA+MLA 恢复等价、AR/self-spec 多轮命中）；
  回归 M8+M7+M6+M5+quant = 35 passed。命中前缀缓存时 bf16 舍入与冷跑不同，近并列 token 可能分叉（同 M7 §2.1）。
