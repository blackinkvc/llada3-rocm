# 后续优化路线（M20+）：详细工作计划 v2

> 日期：2027-01-02 初版；2027-01-02 晚 展开为详细版（v2，含缺口检查）
> 基线：M19，504+128 **9.27 tok/s**（avg 107.9 ms/step，median 104.8，last50 8.97），`pytest -q tests` 75 passed，
> `m15_equiv` TOKENS1/TOKENS2/ARGMAX 2211 与 M15/M18 一致；新 q4 = `w4g32_asym` 66GB + 非专家 bf16（KDA 投影 int8）。
> 关联：[PLAN.md](PLAN.md)、[M19_REPORT.md](M19_REPORT.md)、[COMMUNITY_REFS.md](COMMUNITY_REFS.md)

## 0. 前提、约束与度量口径

- **硬件固定**：Ryzen AI Max+ 395 / Radeon 8060S（gfx1151，ROCm/HIP Graph），64GB LPDDR5X 统一内存，
  GPU 池 ~47GB（实测可用 ~45GB），C: NVMe。
- **只做推理期改造**：不预训练/不全参微调（router 重训 MoRA 类仅列为备选，不做）。
- **质量门禁（任何改动必须过）**：
  1. `pytest -q tests` 全绿；
  2. `probe/m15_equiv.py`：固定输入 token 序列不漂移（或记录预期变化）；
  3. 固定 token 流 A/B（`probe/m19_fixed_ab.py`，`--ids logs/_m19_ref_ids.json`）：同一批 token 重放，比 ms/tok/s/hit；
  4. `probe/m5_accept.py --new 128` 的 7 项 DoD（init/prefill/hit/GB per token/peak/…）；
  5. 动到权重/路由/精度的改动：另跑 M20.3 质量基线（M17 18 题 + 小样本扩展集）。
- **度量口径（M20.1 固化）**：固定 token 流、预热 12 步、取 ≥3 次运行的 **median**（本机单次波动可达 ±8%，
  M19 两次固定流 8.65 vs 9.71 tok/s 就是教训）；报告同时给 median/avg/min/max 与 GPU 时钟/温度记录。
- **社区借鉴**统一登记在 [COMMUNITY_REFS.md](COMMUNITY_REFS.md)（当前未复制第三方代码）。

## 1. 现状与瓶颈（M19 实测）

| 项 | 量级 | 说明 |
|---|---|---|
| wall / 步 | 107.9 ms（9.27 tok/s） | 504+128 验收 |
| host `moe_rest`（40 层 MoE 的 Python 调度 + 每层 `topk_idx.cpu()` 同步） | ~100 ms | 最大项；其中逐层同步（M18 测 ~40ms）与 miss 等待（~50ms）是硬阻塞 |
| `attn_kda`（35 层图内） | ~30 ms | KDA W8 之后；图内 6 个 W8 GEMV + conv + recurrent |
| `expert_graph` | ~21.5 ms | `64:1` W4 GEMV 配置；24 个 ≤768×2560 矩阵 ×40 层 |
| `attn_mla` | ~6 ms | 7 层整层图 |
| 盘读 miss 等待 | ~25–52 ms（与计算部分重叠） | hit 92.1%，约 25 miss/步，0.087 GB/token |
| `lm_head` / `argmax` | ~1.9 / ~4.2 ms | argmax 仍走 host |
| prefill（TTFT） | **11.37 s**（504 token） | 未在近两轮优化，端到端体感很大 |
| 显存 | alloc ~36.7GB / peak 37.2GB / 池 ~47GB | arena 208 槽×40 层×3.41MB≈28.4GB + 非专家 ~3.4GB + KV/图/工作区 ~4.9GB |
| 权重 | `q4/` 66GB（asym W4 g32）+ 非专家 bf16 | 全 512 专家/层 W4 = 69.8GB + 非专家 8.3GB ≈ 78GB，**装不下 47GB 池** |

**结论**：单靠「提高命中率/全驻留」只能消盘读等待（估 11–13 tok/s）；要上 15+ 必须同时把逐层同步+Python 调度
压成整步/整层图；再往上是 kernel 融合与多 token 解码；TTFT、并发吞吐、质量评测是当前计划里的空白。

## 2. 本次检查发现的缺口（v1 → v2 补入）

| # | 缺口 | 为什么重要 | 补到哪 |
|---|---|---|---|
| G1 | **没有 M19 之后的细分剖析**：`moe_rest ~100ms` 还是 M15/M18 口径（KDA W8、asym 后未重测） | 决定先做图还是先做 I/O；避免拿旧比例分配精力 | M20.1 |
| G2 | **没有基准规范**（重复次数/median/环境噪声） | 单次波动 ±8%，会误判收益 | M20.2 |
| G3 | **asym 量化没有质量评测**：只看了文本 sanity，没跑 M17 18 题；sym vs asym 没有 A/B | +2.8% 体积是否值 1.94dB 未验证；M23 剪枝也需要可信评测底座 | M20.3 |
| G4 | **TTFT/prefill 11.37s 不在任何里程碑** | 用户体感 = TTFT + N/tok/s；长 prompt/多轮必踩 | M21（prefill/TTFT 专节） |
| G5 | **非专家权重占用没列入压缩项**（dense L0–1、40 个 shared expert 仍是 bf16） | 池子每省 1GB = 多 ~7 个 arena 槽/层；是 arena 扩容与全驻留的前置 | M22.1 |
| G6 | **整步图 vs 逐层图没分清**：现在 KDA 35 张 + MLA 7 张 + expert 40 张 = 82 次 replay ≈ 8–12ms host 纯发射，即使「每层 MoE 整图」也还在 | 真正目标是**单 token 整步一张图**；需要把 layer body 重构为可内联（嵌套 replay 不能进 capture） | M23 |
| G7 | **全驻留/图化路径的可行性前提没写清**：208 槽下「一层 8 个专家全命中」概率 0.92⁸≈51%，40 层全中≈0 → 纯「全命中才走图」的 fast path 不成立 | 必须靠「prompt 自适应驻留」（M22.2）把单 prompt 内 hit 推到 ~100%，或让图内 miss 专家置零权重后整步回退重算 | M23.1 |
| G8 | **磁盘 I/O 层优化缺失**：页缓存污染（O_DIRECT?）、worker 数、异步读与图重叠、NVMe 读延迟尾部（max 366.7ms） | 即使 hit 99%，尾部延迟仍决定 p99 | M24 |
| G9 | **多 token 的另一种官方路径没评估**：模型是 AR+块扩散（BD）联合训练，我们只跑 AR；官方 Self-Spec 是「BD 草稿 + AR 验证」 | M25 self-spec 是唯一上 30+ 的路；应先确认原生 BD 前向质量/速度再谈接图 | M25 |
| G10 | **并发/批处理（server 维度）完全没写**：2–4 路并发时专家并集被多个请求摊薄、权重读一次多 token 用 | 对「服务吞吐」可能比单请求快 1.5–2×；且与图化正交 | M26 |
| G11 | **长上下文成本没评估**：7 层 MLA 的 KV 随上下文线性增长（256K 上下文），KV 显存/带宽未测；KDA 是常数 | M17 是短题；真实长文档会变慢 | M27 |
| G12 | **启动时间 22–25s、Triton JIT 缓存、配置项散落为几十个 env var** | 影响迭代速度与可复现性 | M20.5 |
| G13 | **显存/内存与磁盘卫生**：`q4_sym_m18` 64GB 为默认权重在用；旧 `q4/`（asym 66GB，Gate A 后非默认）待回收；C 盘 ~121GB 余量 | 磁盘紧张时影响后续重灌/备份 | M20.6 |
| G14 | **发布与可复现**：git tag 基线、HF 上传脚本、第三方许可检查 | 交付物要求 | M28 |

## 3. 目标阶梯（v2）

| 阶段 | 目标 tok/s | 主要手段 | 预期收益来源 |
|---|---|---|---|
| M20 基线/测量 | — | 时间线剖析、基准规范、质量基线、路由统计画像 | 决策依据 |
| M21 前置优化 | 9.3 → 10–11 | prefill/TTFT 优化（独立收益）+ 快速低风险项（argmax 融合留 M25） | TTFT 11.4s → ~7s；decode 小幅 |
| M22 驻留与显存 | 10–11 | prompt 自适应驻留、固定+弹性分区、arena 208→256、非专家减重 | hit 92→96–98%，miss 等待 ↓ |
| M23 整步/整层图 | **13–15** | layer body 重构 → 单 token 整步 HIP Graph（1 次 replay）+ miss 回退 | 消掉 ~40ms 逐层同步 + ~60ms Python 调度 |
| M24 I/O 流水 | 13–16 | 异步读与图重叠、O_DIRECT 测试、worker 调参 | miss 尾延迟压缩 |
| M25（可选）剪枝 | （空间换全驻留） | REAP 式 512→256 + 全驻留（再解锁纯图内路径） | 去盘读 + 显存稳定；质量风险 |
| M26 kernel 融合 / 并发 | 18–25（单流）；并发 ×1.5–2 吞吐 | KDA 融合 kernel、M=8 GEMM、argmax 融进 lm_head W8、2–4 路 batch | GPU 计算 60→~40ms |
| M27 self-spec（多 token） | 30–50 | M6 草案接图 + 全驻留 + 专家集膨胀控制；calibrate 原生 BD 路径 | 多 token/forward；60 不作硬承诺 |

> 说明：M21 的 TTFT 优化不改变 decode 数字，单列因为它是体感大头；M23 是关键里程碑，M22/M24 是为它铺路。

## 4. 详细任务分解（WBS）

> **模型加载口径**：`整模型 37GB` = GPU alloc ~36.7GB（peak ~37.2GB）+ host ~11.4GB；同一时间只能有一个进程驻留整模型（跑之前先停 18080 服务）。
> 标 `—` 的任务不占显存/不加载模型，可在服务运行时做；标 `微基准` 的只需合成张量（<0.5GB）。

### M20 基线与测量（1–2 天，低风险，先做）

| ID | 任务 | 落点 | 验收 | 需载入模型 |
|---|---|---|---|---|
| M20.1 | **统一 timeline 剖析**：`probe/m20_timeline.py`——逐层打印 host 段（attn 前/后、gate launch、topk sync、submit、wait、arena copy、replay、shared、mlp 尾）与 GPU event，40 层对齐输出 CSV/JSON；重测 M19 现状（含 KDA W8、asym、MLA 图、expert 图） | 复用 `m18_host_profile.py` 的 hook 位置（`_stream_moe_forward`、`_run_expert_graph`、`_spec_moe_layer`） | `m20_timeline.json`：40 层分项 ms + 一步总账，和 wall 闭合（误差 <3ms）；给出「同步/等待/发射/Python」四类汇总 | 整模型 37GB |
| M20.2 | **基准规范脚本**：`probe/m20_bench.py --ids <ref> --repeats 3` 跑固定流 3 次取 median，打印方差（不依赖单次数字） | 包装 `m19_fixed_ab.py` | 输出 `{median, min, max, tok/s, hit}`；把「单次结果不算数」写入流程 | 整模型 37GB |
| M20.3 | **质量基线**：新 q4(asym) + W8 跑 M17 18 题（`_eval/` 现有题集），并做 **sym(q4_sym_m18) vs asym 的 A/B**；再扩 20–30 题（MMLU 子集/代码/数学各 5–10 题）存成 `tests/eval` 可重复跑 | `_eval/` 脚本 + `docs/M20_QUALITY.md` | 两版量化得分对比表；**决策门**：asym 若在 18 题上无得分提升且无 perplexity 优势，则考虑回退 sym（省 2GB、少加载一条 zp 路径） | 整模型 37GB |
| M20.4 | **路由统计与专家画像**：`probe/m20_router_stats.py`——在 gate 挂统计钩子，跑校准集（M17 18 题 + 2 篇长文 + 中英/代码/数学样例，合计 ≥128 条、≤1024 token/条）；产出：每层专家频次、`coverage@K`（K=170/208/256/320）、专家×领域表、超高频「超级专家」Top-20、**每个 prompt 的 prefill 专家并集大小分布** | 只读 gate 权重（0.1GB），重申不写权重 | JSON + 摘要表；关键数字：`coverage@208/256`、prefill 并集 ≤208 的 prompt 占比（M22.2/M23.1 的决策依据） | 整模型 37GB |
| M20.5 | **启动/配置整理**：统计 init 22–25s 的构成（权重读盘/量化/图捕获/Triton JIT）；把散落的 env 开关收敛成 `RuntimeConfig` 表（保持 env 兼容） | `stream_model.py`、`docs/KEYS.md` | init 分项表；若 JIT 缓存可持久化再省几秒 | 整模型 37GB（测 init） |
| M20.6 | **清理**（Gate A 已回退 sym）：`q4_sym_m18`（64GB）保留为默认权重；清理对象改为 `C:/LLaDA3-ROCm/q4`（asym 66GB，暂留待确认后回收）；git tag `m19-baseline` 已打（`1bcaaf7`） | — | 磁盘回收；tag 可复现 | —（磁盘/git） |

### M21 prefill / TTFT（1–2 天，与 M22 并行可做）

| ID | 任务 | 落点 | 验收 | 需载入模型 |
|---|---|---|---|---|
| M21.1 | **prefill 时间线**：拆 11.37s：读盘（专家 major 读了多少 GB）、expert MLP（M=504 GEMV 还是 GEMM？）、KDA/MLA prefill、embedding/lm_head | `probe/m21_prefill_profile.py` | 分项表，找最大头 | 整模型 37GB |
| M21.2 | **prefill expert 计算**：`_prefill_moe_layer` 现在每专家逐 token 走 `gpu_w4_gemv`？改为按专家聚合后的小 GEMM / bf16 dequant + `F.linear`，并按 expert-major 只读一遍盘 | `stream_model.py::_prefill_moe_layer` | prefill 秒数下降；`m15_equiv` prefill logits 一致（或记录差异） | 整模型 37GB |
| M21.3 | **prefill 并行读**：一次 prefill 需要的专家数（每层 top-8×504 并集，通常几百个）→ 合并批量提交、按层流水（读到第 L 层专家时 GPU 在算第 L-1 层） | `_prefill_moe_layer`、`ThreadedReader` | 读盘等待与计算重叠率提升；prefill 目标 11.4s → **6–8s** | 整模型 37GB |
| M21.4 | **多轮前缀缓存联动**：multi-turn 已走 prefix cache，检查 prefill 增量路径是否复用（避免全量重算）与命中率统计 | `prefix_cache.py`、`server.py` | 二轮请求 TTFT 数字 | 整模型 37GB（server） |

### M22 驻留、显存与自适应路由（2–3 天）

| ID | 任务 | 落点 | 验收 | 需载入模型 |
|---|---|---|---|---|
| M22.1 | **非专家减重**：dense L0–1（2 层 MLP）与 40 个 shared expert 从 bf16 → int8 行级（复用 `quantize_w8_rowwise` + W8 GEMM/GEMV）；先量出它们实际占用 | `stream_model.py::_install_*`、`quant.py` | 释放 ≥1GB（约 +7 槽/层）；`m15_equiv` token 一致 | 整模型 37GB（init 量化） |
| M22.2 | **prompt 自适应驻留**：prefill 结束后按该 prompt 的专家频次（而非纯 LRU 时间序）填满各层槽；miss 时只在「弹性槽」内 LRU 淘汰，「固定集」不顶出 | `arena.commit_prefill`、`_stream_moe_forward` 的 LRU 逻辑 | `m20_bench` 固定流 A/B：hit ↑、ms ↓；token 逐位一致 | 整模型 37GB |
| M22.3 | **arena 扩容 208 → 256 槽**（+6.5GB）：需 peak alloc ≤ 44GB（留 ~3GB 余量）；压测 `m5_accept` 全流程 peak | `arena` 初始化、`probe/m5_accept.py --arena 256` | 7 项 DoD 中 peak 仍 PASS；hit 与 GB/token 对比 208 槽 | 整模型 ~43–44GB（+6.5GB） |
| M22.4 | **（评估）288 槽**：若 M22.1 省出空间且 peak ≤ 44GB 再试；否则记录上限 | 同上 | 同上 | 整模型 ~43–44GB |

### M23 单 token 整步 HIP Graph（核心，4–6 天）

| ID | 任务 | 说明 | 验收 | 需载入模型 |
|---|---|---|---|---|
| M23.0 | **设计定稿**（写入 `docs/M23_DESIGN.md`） | 目标：一步 decode = **1 次 graph replay**。需要把 39 个 MoE layer body、35 个 KDA body、7 个 MLA body、embedding、最终 norm、lm_head W8 全部内联进同一张图（嵌套 replay 不能进 capture）；所有状态（KDA conv/recurrent state、MLA KV 静态缓冲、位置、mask、残差）必须是静态 buffer，图外只做：H2D input_id、pos 更新、replay、D2H logits/argmax 或 GPU argmax | 设计评审：列出全部动态点（位置、mask、cache 长度增长、grow 路径）及处理方式 | —（设计文档/读代码） |
| M23.1 | **miss 处理策略**（二选一/组合）：(a) prompt 自适应驻留使单步 8×40 全命中概率→接近 1；(b) **图内零权重占位**：GPU 侧 per-layer slot 表 `expert→slot`，未驻留专家指向哑槽、权重置 0，图照算；图末尾 D2H 一个 miss 标志（或直接看 argmax 同步顺带），若有 miss → 该步整步走现有 eager 慢路径重算并替换输出 | (b) 是通用兜底，(a) 决定快路径占比 | 命中率 vs 回退率统计（目标回退 <5% 步数）；回退时 token 必须与慢路径完全一致 | 整模型 37GB |
| M23.2 | **layer body 重构**：把 KDA/MLA/expert/shared/norm 的 decode 计算抽成 `body(x_static, state_static)` 纯函数（现有 `_capture_kda_graph` / `_capture_mla_graph` / `_build_expert_graph` 的 `body()` 可复用/合并）；eager 路径改为调用同一 body | `stream_model.py` 新增 `decode_step_body`；保持旧 per-layer 图开关可回退 | 重构后未捕获时 eager 与旧实现 bit 级一致（`m15_equiv` + `m18_mla_equiv`） | 整模型 37GB |
| M23.3 | **静态 KV/位置管理**：MLA 图已有 grow 机制；整步图需支持「上下文增长 → 重捕获」或固定 cap（如 4096）内不重捕获；KDA state 固定 | 复用 `_grow_mla_graph` 思路 | 128→2048 token 全程正确；grow 后重捕获耗时记录 | 整模型 37GB |
| M23.4 | **捕获与回退**：`torch.cuda.graph` 捕获整步（注意 M19 教训：捕获期不能有 grad-相关回退/不能有同步/不能有动态 host 分支）；失败时自动回落 per-layer 路径 | `stream_model.py` | 捕获成功日志；replay 到输出与 eager 差 ≤1ulp（`test_*_within_ulp` 风格） | 整模型 37GB |
| M23.5 | **基准与调优**：fixed-token A/B；观察 GPU 队列饱和后 kernel 时间是否从「host 受限」变回「计算受限」→ 决定下一步是 kernel（M26）还是 I/O（M24） | `m20_bench.py` | **目标 13–15 tok/s**；m20_timeline 中 host 项（sync/replay/调度）应降至个位数 ms | 整模型 37GB |

### M24 I/O 流水（1–2 天，与 M23 配合）

| ID | 任务 | 说明 | 验收 | 需载入模型 |
|---|---|---|---|---|
| M24.1 | **读盘特性测量**：`probe/m24_io_bench.py`——3.41MB 记录随机读延迟分布（p50/p95/p99）、并发 worker 数（4/8/16）、page cache 命中/污染、O_DIRECT（Windows: `FILE_FLAG_NO_BUFFERING`）效果 | 现有 `probe/m15_read_bench.py` 扩展 | 延迟分布表；选定最优读取方式 | —（只读 q4 文件，~0） |
| M24.2 | **异步读与图重叠**：陷入 miss 时尽早提交（gate 之后立刻），让读盘与图内 GPU 计算并行；双缓冲 staging 避免等 copy | `_decode_submit_misses`、pinned 缓冲 | miss 步 wall 下降；p99 改善 | 整模型 37GB |
| M24.3 | **尾部延迟**：定位 max 366.7ms 的来源（盘抖动/GC/热降频/OS 调度）；必要的线程优先级/GC 关闭（`gc.freeze()`） | `m20_timeline` 每步 max 记录 | p99 记录与缓解 | 整模型 37GB |

### M25（可选）REAP 式剪枝 512→256（2–3 天 + 评测）

| ID | 任务 | 说明 | 验收 | 需载入模型 |
|---|---|---|---|---|
| M25.1 | **贡献度打分**：按 `S_j = mean_t[g_j(t)·‖f_j(t)‖₂]`（M20.4 已收集频次/门控；需在 prefill 对选中 token 取专家输出范数）给每层 512 专家打分 | 借鉴 R4/R5 | 每层排序 + 估计覆盖损失 | 整模型 37GB |
| M25.2 | **决策门**：M20.4 的 `coverage@256 ≥95%` 且 M17 18 题掉分 ≤1 题（且扩展集掉分可接受）才推进；否则停在此处只做驻留 | — | 书面决策记录 | —（看 M20.4 数字） |
| M25.3 | **裁剪实现**：gate 行裁剪 + 专家编号重映射 + `tools/requant_q4.py` 只写 256 专家 → 新 `q4_pruned/`（专家 34.9GB + 非专家 ≈ 43GB → **全驻留**）；`expert_swiglu_limit`/模型 config 同步 | `tools/` 新脚本 | 能 init/跑通；全 256 驻留时 hit=100%、miss=0 | 逐层 BF16 分片（GB 级，不常驻） |
| M25.4 | **质量评测**：M17 18 题 + 扩展集 vs M19 基线；记录 `m15_equiv` 差异（token 预期变化） | `_eval/` | 掉分报告；不达标就保留原 512 专家 | 整模型 ~43–44GB（全驻留） |

### M26 kernel 融合、GEMM 与并发（3–4 天）

| ID | 任务 | 预期收益 | 验收 | 需载入模型 |
|---|---|---|---|---|
| M26.1 | **KDA 投影合并**：每层 6 个 W8 GEMV 合成 1 个多输出 kernel（一次读 x，按行段写 6 个输出），减少 kernel 发射 | attn_kda 30ms → ~18–22ms | 基准 + 误差界；端到端 A/B | 微基准：合成张量；端到端：整模型 37GB |
| M26.2 | **专家 GEMV 融合**：8 个专家打包成 group-batched kernel（`ne` 固定 8，行索引一次载入），或 `gate/up` 两次 GEMV 合 1 次（同时算 SiLU）；`down` 尾融合直接加权归约 | expert_graph 21.5 → ~15ms | 同上 | 微基准：合成张量；端到端：整模型 37GB |
| M26.3 | **argmax 融进 lm_head W8**：`gpu_w8_gemv` 输出后接 argmax（GPU 上做，D2H 只拷 1 个 id + logit）| 省 ~4ms/步 + 少一次大张量传输 | 与 host argmax 一致；采样温度 0 时等价 | 微基准：合成张量；端到端：整模型 37GB |
| M26.4 | **M=8 GEMM 路径**：为 self-spec 准备：width 8 时专家用 `gpu_w4_gemm`（M 维并行），一次权重读服务 8 行 | 为 M27 铺路 | 基准：M=8 相对 8×GEMV 吞吐 ≥2× | 微基准：合成张量；端到端：整模型 37GB |
| M26.5 | **并发请求（批处理）**：server 支持 2–4 个同时 decode（batch 维 M=2..4）：权重读一次摊多请求、专家并集；先做静态 batch（同批走一步），再评估 | 总吞吐 ×1.5–2；单请求延迟略升 | `m26_batch_bench.py`：aggregate tok/s；token 正确性 | 整模型 ~38–39GB（batch 2–4） |
| M26.6 | **长上下文成本**（M27 前哨）：测 4K/16K/64K 上下文下 MLA KV 显存与带宽、是否需 KV int8；KDA 常数性验证 | 决定是否需要 KV 量化 | 曲线表 | 整模型 37GB+K（长上下文 KV） |

### M27 self-spec（多 token）与原生 BD 路径评估（5–8 天，最后）

| ID | 任务 | 说明 | 验收 | 需载入模型 |
|---|---|---|---|---|
| M27.1 | **原生 BD 前向评估**：模型是 AR+BD 联合训练；先做「BD 模式单次前向出块」最小实现（参考 M6 的双向 KDA 块内扫描 + 双向 MLA 块内注意力），测质量（18 题）与 tpf | 决定走 BD 草稿+AR 验证（官方 Self-Spec）还是 M6 现有 draft | tpf、接受率、质量数字 | 整模型 37GB |
| M27.2 | **M6 草案接图**：草稿与验证两遍都进 HIP Graph（复用 M23 的 body）；草稿/验证共享静态缓冲 | 参考 R8/R9（草稿专家集膨胀控制） | 端到端 tok/s；贪心与 AR 48/48 一致回归 | 整模型 37GB |
| M27.3 | **专家并集膨胀控制**：width 8 下每层 top-8 并集 ~20–40 专家 → 超过 arena 槽会 miss 暴增；用置信扩张截断/只对常驻专家草稿（cache-only drafting） | 参考 R8/R9 | 草稿接受率 vs miss 率权衡表 | 整模型 37GB |
| M27.4 | **采样支持**：拒绝采样与温度/top-p 兼容；流式输出无 U+FFFD（沿用 `stable_decode`） | `server.py` | 分布一致性测试；端到端 30–50 tok/s 目标 | 整模型 37GB |

### M28 发布与文档（贯穿，收尾 1 天）

- 每个 Mxx 做 `docs/Mxx_REPORT.md`（做了什么/数字/否决/等价性/测试计数），更新 `PLAN.md` 里程碑与 `README.md` 状态表。
- git：每阶段 commit + `tools/gh_push.py --branch dev --remote-branch dev`；里程碑打 tag。
- **HuggingFace**（建议 M23 稳定后发布第一版）：权重（`w4g32_asym` 自定义格式，需配 `tools/requant_q4.py` + 格式说明 + 推理代码仓库链接；或另导出 GGUF），
  model card 附架构/量化方法/速度/质量对比表/局限/非官方声明/MIT 许可与上游链接；`base_model` 关联 `inclusionAI/LLaDA3.0-Air-Preview`。
- 第三方许可复查：`COMMUNITY_REFS.md` 状态更新，任何借用代码须带版权头。

## 5. 关键决策点（Gate）汇总

| Gate | 时间 | 决策 | 不通过时 |
|---|---|---|---|
| G-A：asym 量化值不值 | M20.3 | 18 题 + 扩展集上 asym vs sym 是否有可测质量收益 | 回退 sym（省 2GB、少一条路径），再评估 g16/混合精度 |
| G-B：剪枝做不做 | M20.4 + M25.1 | coverage@256 ≥95% 且 M17 掉分 ≤1 题 | **M20.4 实测 coverage@256=89.8%（@208=84.8 / @320=94.6）<95% → Gate B 不通过**：不做剪枝，只做 M22 大驻留 + M23 图 + (b) 零权重占位 |
| G-C：整步图是否可行 | M23.3/M23.4 | 捕获成功率、grow 重捕获代价、回退率 <5% | 退回「每层 MoE 整图 + per-layer 图并存」，收益约打 8 折（13 左右目标仍可争） |
| G-D：self-spec 质量 | M27.1 | BD 草稿接受率、质量不掉 | 不上 self-spec，主攻 M26 kernel 把单 token 做到 20–25 |

## 6. 明确不做 / 风险

- 不做预训练/RL/全参微调；router 重训（MoRA 类）仅备选。
- 不把 60 tok/s 作硬指标（单 token 物理上限 ~15–25；60 依赖多 token 且高接受率）。
- 风险：47GB 显存池上限（arena 扩容/全驻留必须逐项压测 peak）；ROCm Triton 编译调优耗时；
  整步图对静态 buffer 的假设在上下文动态增长时可能触发频繁重捕获；剪枝存在「超级专家」掉分风险；
  社区代码许可；C 盘空间（~121GB 剩余，M20.6 回收 64GB）。
