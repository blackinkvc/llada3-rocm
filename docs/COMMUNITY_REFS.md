# 社区工作与借鉴标注

> 用途：记录后续优化可能借鉴的社区/论文工作，**区分「只读调研」「计划借鉴」「已采用」**，并标注出处与许可注意事项。
> 截至 2027-01-02：本仓库**尚未复制任何第三方代码**；以下均为调研记录，后续若采用思路或代码请在此更新状态并在相关代码文件头注明。
> 关联：[ROADMAP_M20.md](ROADMAP_M20.md)

| ID | 工作 | 一句话 | 可能借鉴点 | 状态 | 链接 |
|---|---|---|---|---|---|
| R1 | MoE-Infinity | 个人设备上的稀疏感知专家缓存 + 预取 | 「单个 prompt 内专家重用偏斜、跨请求趋均匀」的观察 → 支持 prompt 级驻留提示；专家缓存指标 | 调研（M21 参考） | https://www.papercache.org/deepnotes-temp/papers/llm/engineering/moe/2024-01-MoE-Infinity-Sparsity-Aware-Expert-Cache |
| R2 | fMoE | 细粒度专家卸载：专家地图 + 匹配 + 引导预取 | 按门控概率/频率驱逐（`PRI=1/(p·freq)`）、按历史门控轨迹预测预取；我们先用更便宜的 prefill 频次 | 计划借鉴（M21，思路） | https://www.papercache.org/deepnotes-temp/papers/llm/engineering/moe/2025-02-fMoE-Fine-Grained-Expert-Offloading-for-Large-Mixture-of-Experts-Serving.html |
| R3 | Lookahead gate（LA-Gate） | 轻量前视门控预测后续层专家 | 层间专家预测与对齐训练；需额外训练，优先级低 | 待评估（可选） | https://www.sciencedirect.com/science/article/pii/S092054892500025X |
| R4 | REAP（ICLR 2026，Cerebras） | 路由加权专家激活剪枝，一次性 50% | `S_j = mean_t[g_j(t)·‖f_j(t)‖₂]` 打分 + 校准数据流程（128 条×1024 token、真实 chat 模板） | 计划借鉴（M23 前置评分；仅校准统计） | https://proceedings.iclr.cc/paper_files/paper/2026/hash/ed93b2b5722acc2341d421b8916404a1-Abstract-Conference.html |
| R5 | gpt-oss-120b REAP-50 实践 | llmcompressor 的 50% 专家剪枝操作记录 | 校准数据选择与操作步骤参考 | 调研 | https://blog.gitcode.com/a84add40a49b69d40752ade866fe0338.html |
| R6 | MoRA | 路由器偏置学习 + 专家近似 | 需训练 router 偏置/仿射近似，非本机推理期路线 | 未采用（备选） | https://hub.baai.ac.cn/paper/62824847-d2a8-4ad3-a97d-e6d75bfb496d |
| R7 | 专家剪枝综述/Edgepedia | 专家剪枝风险与经验 | 「超级专家」少量即关键、能力纠缠、样本数影响死专家比例 | 调研（质量评估依据） | https://www.edgepedia.org/zh/专家剪枝 |
| R8 | CCAMoE | 缓存条件下的自适应投机解码（卸载 MoE） | 用常驻目标专家做草稿、草稿引导缓存更新、成本感知草稿长度 | 计划借鉴（M25，思路） | https://arxiv.org/pdf/2611.28550 |
| R9 | DraftExpert | 端侧卸载 MoE 的 expansion-aware 自投机 | 验证块激活专家并集膨胀 → 置信扩张截断 + 预告验；每层轻量 draft expert（需训练，不采用其训练部分） | 计划借鉴（M25 机制） | https://arxiv.org/pdf/2607.24434 |
| R10 | LLaDA3.0-Live 技术报告 | 同系列自投机（7.9B/1.3B）+ 图捕获 | 官方数据：每前向 1→2.63 token、前向次数 −62%、配 CUDA Graph 426 TPS；作为 M25 参考 | 参考（官方同族） | https://k.sina.com.cn/article_6105753431_16bee675701901fc88.html |
| R11 | Qwen35A3B expert paging 设计笔记 | 第三方 SSD→RAM expert paging 记录 | 负结果：相邻 token top-8 重叠 ~70%，预取命中 0%，错误预取会把 hit 从 90% 打到 27% | 参考（决策依据：我们不先做预测式预取） | https://huggingface.co/HelloSun/qwen35a3b-moe-expert-paging-legacy_EPQ/raw/6c1a314b05f68580fe76476def52a346ea75232c/docs/02_design.md |
| R12 | ExpertFlow（DAC'26） | 预测式专家缓存 + token 调度 | 一次前向预测多层路由（Transformer 预测器，需训练）+ 按预测路由分组 token + 预测缓存运行时纠错；「预测错要在运行时纠正」的思路对应我们 M23.1(b) | 调研（M22/M23 参考；不采用其训练预测器） | https://arxiv.org/abs/2410.17954 |
| R13 | Mixtral-offloading（Eliseev & Mazur, 2023） | 消费级 GPU 的专家卸载推理 | 逐层等量 LRU 缓存 + 「当前层激活上套下一层 gate」的推测加载 + 混合量化；「预测只缩等待、不改结果」的原则 | 调研（M22/M24 参考；推测预取暂不做，见 R11 负结果） | https://arxiv.org/abs/2312.17238 |
| R14 | Pre-gated MoE（ISCA'24） | 训练 router 提前选下一层专家以便预取 | 需改训练，非推理期路线 | 未采用 | https://arxiv.org/abs/2308.12066 |
| R15 | AdapMoE | 下一层 gate 预取 + 自适应专家数与缓存大小 | 自适应缓存容量思路可借鉴（M22 槽位分配） | 调研（可选） | https://arxiv.org/abs/2408.10284 |
| R16 | omxpert prior-art 清单 | 第三方整理的 MoE 卸载 prior art 列表（含 PowerInfer/EdgeMoE/Fiddler/ProMoE/Read-ME 等链接） | 查漏索引用（2026-11 核对）；不代表我们采纳其中任何一项 | 参考（索引） | https://github.com/abhisheksreesaila/omxpert-dispatch/raw/refs/heads/main/docs/PRIOR_ART.md |

## 官方资料（基线/实现参考）

- LLaDA3.0-Air-Preview 模型卡：https://huggingface.co/inclusionAI/LLaDA3.0-Air-Preview （MIT）
- 底座 Ling-3.2-air：https://huggingface.co/inclusionAI/Ling-3.2-air （MIT）
- 官方 SGLang fork：https://github.com/AsaHIXx/sglang/tree/asahi/llada3_moe
- 官方博客：https://www.inclusion-ai.org/LLaDA3.0/

## 使用规则

1. 仅借鉴**思路/算法**时：在相应报告或代码注释中写明 `借鉴自 <ID>/<名称/链接>`，不复制文本/代码；
2. 需要**复制或改写代码**时：先确认原项目许可（MIT/Apache-2.0 等）并保留版权头与 LICENSE，优先放在独立文件，更新本表状态为「已采用」；
3. 采用后须在报告的数字旁注明对照基线（例如「相对 Mixtral-offloading 提升 X%」之类的原始论文口径不直接当作我们的数字）。
