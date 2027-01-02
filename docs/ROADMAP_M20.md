# 后续优化路线（M20+）：从 9.27 tok/s 出发

> 日期：2027-01-02（M19 收尾时整理）
> 基线：M19，504+128 **9.27 tok/s**（avg 107.9 ms/step，last50 8.97），`pytest -q tests` 75 passed，
> `m15_equiv` TOKENS1/TOKENS2/ARGMAX 2211 与 M15/M18 一致。
> 关联：[PLAN.md](PLAN.md)、[M19_REPORT.md](M19_REPORT.md)、[COMMUNITY_REFS.md](COMMUNITY_REFS.md)

## 0. 前提与约束

- **硬件固定**：Ryzen AI Max+ 395 / Radeon 8060S（gfx1151，ROCm），64GB LPDDR5X 统一内存，GPU 池 ~47GB，C: NVMe。
- **只做推理期改造**，不做预训练/全参微调（router bias 学习之类需要训练算力的路线仅作备选）。
- **质量门禁**：任何改动必须过 `pytest -q tests`、`probe/m15_equiv.py`（固定 token 不漂移）、
  固定 token 流 A/B（`probe/m19_fixed_ab.py`）、`probe/m5_accept.py --new 128` 的 7 项 DoD；
  涉及剪枝/路由策略的改动另加 M17 18 题评测（`_eval/`）做质量回归。
- 社区思路借鉴统一记录在 [COMMUNITY_REFS.md](COMMUNITY_REFS.md)，代码中如吸收第三方实现需保留原许可并在文件头注明。

## 1. 现状与瓶颈（M19 实测）

| 项 | 量级 | 说明 |
|---|---|---|
| wall / 步 | 107.9 ms（9.27 tok/s） | 504+128 验收 |
| host `moe_rest`（Python 调度 + 每层 `topk_idx.cpu()` 同步） | ~103 ms | 最大项；40 层逐层同步是结构原因 |
| `attn_kda`（35 层图内） | ~30 ms | KDA W8 之后；图内小 GEMV + conv + recurrent |
| `expert_graph` | ~21.5 ms | `64:1` GEMV 配置；24 个 ≤768×2560 矩阵 ×40 层 |
| `attn_mla` | ~6 ms | 7 层整层图 |
| 盘读 miss 等待 | ~25–52 ms（与计算部分重叠） | hit 92.1%，约 25 miss/步，0.087 GB/token |
| 显存 | gpu_alloc 36.66GB / peak 37.18GB / 池 ~47GB | arena 208 槽×40 层×3.41MB ≈ 28.4GB + 非专家等 ~8.3GB |
| 权重 | `q4/` 66GB（asym W4 g32）+ 非专家 bf16（KDA W8 后 ~3.4GB） | 总权重大于 GPU 池，全量 W4 常驻=~78GB 装不下 |

**结论**：单靠「提高命中率/全驻留」只能消盘读等待（估 11–13 tok/s）；要上 15+ 必须同时压缩 host 调度（每层整图），
再往上是 kernel 融合与多 token 解码。

## 2. 目标阶梯

| 阶段 | 目标 tok/s | 主要手段 | 预期 |
|---|---|---|---|
| M20 | 测量 | 路由统计与专家画像探针 | — |
| M21 | 10–11 | prompt 自适应驻留集 + arena 208→~256 槽 | 去掉部分盘读等待 |
| M22 | 13–15 | 全驻留前置改造 + **每层 MoE 整图（HIP Graph）** | 消掉 ~40ms 同步 / 大量 Python 调度 |
| M23 | （可选） | REAP 式校准剪枝 512→256，腾出空间做全驻留 | 去盘读 + 显存稳定；有质量风险 |
| M24 | 18–25 | KDA 融合 kernel、M=8 GEMM、argmax 融进 lm_head | 压低 GPU 计算时间 |
| M25 | 30–50 | self-spec（M6 草案）接图 + 全驻留，控制专家集膨胀 | 多 token/forward；60 需极高接受率 |

## 3. 各阶段任务定义

### M20 路由统计与专家画像（低难度，先做）
- **做什么**：在 35 KDA/7 MLA 层的 MoE gate 上挂统计钩子，对校准文本（M17 18 题 + 1–2 篇长文 + 中英/代码/数学样例，
  合计 ≥128 条、每条 ≤1024 token）统计每层：各专家被选频次、路由概率和、top-8 选择被某集合覆盖的比例；
  产出 `expert × task-type` 亲和表与「top-K 槽覆盖率」曲线（K=170/208/256/320）。
- **借鉴**：REAP 的校准样本组织方式（真实对话模板渲染、按真实路由统计）；MoE-Infinity 的「单 prompt 内偏斜」观察。
- **验收**：`probe/m20_router_stats.py` 输出 JSON + 摘要表；不修改模型权重；记录 coverage@K 数字。

### M21 驻留策略：prompt 自适应驻留集
- **做什么**：
  1. prefill 结束后按**该 prompt 自己的路由频次**填充常驻槽（替代纯 LRU 初始化），miss 仍按 LRU 在弹性槽内替换；
  2. 尝试「固定任务集 160–180 槽 + 弹性槽」分区（prefill 频次高的进固定集，不被顶出）；
  3. 评估 arena 从 208 扩到 ~256 槽（+6.5GB，gpu_alloc 约 43GB，留 ~4GB 给 KV/工作区，需压测峰值）。
- **借鉴**：fMoE 的「专家地图 / 匹配 + 按激活概率与频率驱逐」；MoE-Infinity 的请求级缓存；不采用其语义嵌入检索的复杂度，
  先用「本 prompt 的 prefill 频次」这一零成本信号；相邻 token 预测式预取按社区负结果不做（Qwen paging 笔记：0% 命中且污染缓存）。
- **验收**：`m19_fixed_ab` 同 token 流 A/B 对比 hit/miss 与 ms；质量不变（token 逐位一致）。

### M22 每层 MoE 整图（HIP Graph）— 关键一步
- **做什么**：把每层 `gate → topk(留在 GPU) → 8 专家 GEMV → shared → 加权合并` 捕获为一张图；
  前提是路由不能回 CPU（无 `topk_idx.cpu()`）且不依赖 host 决定读盘；因此需要「所需专家已在常驻槽」或把未命中路径做成图外回退。
  权衡两条路线：
  - (a) 大常驻/剪枝全驻留 → 纯图内执行；
  - (b) 常驻+少量 miss：图内只算常驻专家、未命中专家图外补算后修正（复杂，需验证等价性）。
- **验收**：eager vs graph logits ≤1 ulp（沿用 `test_fused_gemv_path_matches_within_ulp` 风格）；固定 token 流 A/B；
  预期墙钟 13–15 tok/s。
- **注意**：`torch.cuda.graph` 在 ROCm 下捕获时不能有同步和动态 host 分支；捕获期间 grad 状态与内存池按 M18/M19 经验处理。

### M23（可选，质量风险）校准剪枝 512→256
- **做什么**：按 REAP 分数 `S_j = mean_t[ g_j(t) * ||f_j(t)||_2 ]` 或只做「路由概率×频次」的轻量打分，每层保留 top-256，
  裁 gate 行并重映射专家编号；写回 q4 格式只保留一半专家（专家 34.9GB + 其他 ~8.5GB ≈ 43.4GB，可全驻留）。
- **决策门**：M20 的 coverage@256 ≥95% 且 M17 18 题掉分 ≤1 题才推进；否则只做 M21/M22 的「大驻留+弹性」，不剪枝。
- **风险**：存在少量「超级专家」与能力纠缠，50% 剪枝可能明显掉分；不做 router 重训（MoRA 类）作为非目标。
- **验收**：M17 18 题 + 至少一组更广的小样本评测（如 MMLU/CEval 抽样）+ `m15_equiv` 对比记录（预期 token 与 M19 不同，记录差异）。

### M24 kernel / 算子优化
- KDA 6 个投影合并（单 kernel 多头投影，减少小 kernel 数）；
- 8 专家 GEMV 的批量/融合（同一 token 的 8 个专家可打包成组批 kernel；M=8 时直接 GEMM 供 self-spec 用）；
- argmax 融进 lm_head W8 kernel；RMSNorm/残差等小算子合并。
- **验收**：基准脚本 + logits 误差界；端到端 A/B。

### M25 self-spec（多 token）接图
- 以 M6 草案（KDA 双向块内扫描、MLA 双向块内注意力、状态回滚、拒绝采样，贪心与 AR 48/48 一致）为基础；
- 需要解决：草稿宽度下每层专家并集膨胀（参考 DraftExpert 的 expansion-aware 截断 / CCAMoE 的 cache-only drafting 思路），
  以及草稿/验证两遍都图捕获；
- **验收**：tpf、接受率、端到端 tok/s、输出分布一致性（拒绝采样）；04 目标 30–50 tok/s，60 不作硬承诺。

## 4. 质量 / 发布计划

- 每阶段在 `docs/Mxx_REPORT.md` 留档（做了什么、数字、否决策略、等价性、测试计数），README 状态表与 `PLAN.md` 里程碑同步。
- **GitHub**：代码、脚本、探针、文档全部在本仓库（`blackinkvc/llada3-rocm`）；社区借鉴清单在 `docs/COMMUNITY_REFS.md`，
  若引入第三方代码（而非仅思路）须带原 LICENSE/版权头并在该文件更新状态。
- **HuggingFace 发布（待定，建议在 M22 稳定后）**：
  - 可行性：上游模型卡为 **MIT**，允许再分发与衍生，需保留版权与许可声明、注明非官方；
  - 建议发布内容：`llada3-air-asym-w4g32-gfx1151` 之类的量化权重（自有 `w4g32_asym` 格式，需同时公开 `tools/requant_q4.py`、
    格式说明与推理代码链接；或另导出一份标准 GGUF/其它通用格式以便社区直接用）；
  - 单文件 ≤ 50GB、仓库建议 ≤ 300GB（66GB 分 40 个 layer 文件可行，需要 `hf` 账号与 LFS）；model card 含架构、量化方法、
    显存/速度、质量对比（与 BF16/官方）、局限与“非官方”声明；同时可把 `M19_REPORT` 与路线图链接过去；
  - 更长期：若 M25 的 self-spec 与 kernel 优化值得，可把运行时代码与说明整理成独立发布（GitHub release + HF model card 互链）。

## 5. 明确不做 / 风险

- 不做预训练/RL/全参微调；router 重训（MoRA 类）仅列为备选不做。
- 不把 60 tok/s 作为硬指标（单 token 物理上限 ~15–25；60 依赖多 token 且高接受率）。
- 风险：`q4_sym_m18` 64GB 备份占用（确认新格式稳定后删除）；C: 空间（~121GB 剩余）；
  显存池 47GB 上限，arena 扩容或全驻留时峰值需逐项压测；ROCm Triton 编译/调优时间成本。
