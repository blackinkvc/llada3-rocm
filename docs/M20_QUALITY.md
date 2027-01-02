# M20.3 质量基线：asym vs sym（Gate A）

> 日期：2027-01-02  ·  状态：**已完成**
> 关联：[M20_REPORT.md](M20_REPORT.md) · [ROADMAP_M20.md](ROADMAP_M20.md)

## 1. 评测口径

- **题集**：`tests/eval/prompts.json`，共 42 题
  - `set=m17`：M17 原 18 题（数学 / 代码 / 知识 / 指令 / 写作 / 长上下文 / 逻辑）；
  - `set=ext`：新增扩展 24 题（math 8、code 8、knowledge 4、logic 4）。
- **被测两版**（只差专家权重量化格式，其余代码、非专家权重、采样参数、prompt 完全相同）：
  - `asym`：`C:/LLaDA3-ROCm/q4`，`format=w4g32_asym`，每专家 3,409,920 B；
  - `sym`：`C:/LLaDA3-ROCm/q4_sym_m18`，标准 g32 对称，每专家 3,317,760 B。
- **运行**：`probe/m7_serve.py --port 18080 --engine ar --thinking on --history-nudge [--q4 …]`，
  经 `tests/eval/run_eval.py` 走 OpenAI 兼容接口（`temperature=0` 或默认贪心，`max_tokens`：m17 2048 / ext 1024）。
- **判分**：`tests/eval/score.py` 规则判分（只看最终 `content`，不看 reasoning），边界题人工复核；`tests/eval/ab_compare.py` 出对比表。
- 输出：`logs/_m20_qa_asym.jsonl`、`logs/_m20_qa_sym.jsonl`、`logs/_m20_quality_ab.json`。

## 2. 得分对比

<!-- TABLE_START -->
| 集合 / 类别 | 题数 | asym 正确 | sym 正确 | asym 总耗时 | sym 总耗时 |
|---|---:|---:|---:|---:|---:|
| **M17 原 18 题** | 18 | 17 | 18 | 1979s | 1820s |
| **扩展 24 题** | 24 | 24 | 24 | 986s | 956s |
| **合计** | 42 | **41** | **42** | 2965s | 2775s |
| code | 11 | 11 | 11 | 464s | 374s |
| instruction | 2 | 2 | 2 | 250s | 271s |
| knowledge | 8 | 8 | 8 | 707s | 674s |
| logic | 5 | 5 | 5 | 283s | 333s |
| longctx | 2 | 2 | 2 | 109s | 114s |
| math | 13 | 13 | 13 | 1113s | 953s |
| writing | 1 | 0 | 1 | 39s | 56s |
<!-- TABLE_END -->

### 2.1 唯一差异项：W1（写作 / 指令长度）

| 版本 | 输出 | 字数 | 判定 |
|---|---|---:|---|
| asym | 「大语言模型推理成本随长度线性增长，研究者通过减少每步计算量（稀疏MoE、量化）和减少串行步数（投机解码、块扩散自回归验证）来降低延迟。」 | 67 | **FAIL**（>50 字上限，语义要点齐全） |
| sym | 「为应对推理成本随长度线性增长的问题，研究者主要从减少每步计算量和减少串行步数两个方向降低延迟。」 | 47 | PASS |

其余 41 题两版**全部同时通过**，无其它分歧。

### 2.2 输出形态与耗时（辅助指标）

| 指标 | asym | sym |
|---|---:|---:|
| 平均每题耗时（含 thinking） | 70.6 s | 66.1 s |
| 中位耗时 | 54.0 s | 49.6 s |
| 平均 content 长度（字符） | 263.7 | 240.1 |
| 平均 reasoning 长度（字符） | 478.1 | 402.6 |
| finish=`stop` / `length` | 41 / 1 | 42 / 0 |
| 空回答 / 截断 | 0 | 0 |

两版耗时差在单题波动范围内（同一服务、顺序运行），**不计为量化差异**。

## 3. 判分修订记录（人工复核）

| 题 | 问题 | 处理 |
|---|---|---|
| M3 | 原 M17 参考答案 `67/150` 与题面不符：1..100 取两数、和能被 3 整除 = C(33,2)+34×33 = 1650，1650/4950 = **1/3**。asym 答 1/3 正确 | 更正 `prompts.json` 的 `ref` 与 `score.py::chk_M3`（接受 1/3、1650/4950 等）；asym M3 由 FAIL 改 PASS |
| E_C6 | 模型给出正确的**相关子查询** SQL；原规则强制 `OVER`/`GROUP BY`，误判 FAIL | `chk_E_C6` 允许相关子查询写法；asym E_C6 改 PASS |
| C2 | sym 修法 `if not x % 2` 正确（等价于 `x % 2 == 0`），原规则只认 `==0` / 显式「偶数+奇数」字样 | `chk_C2` 增加 `not x % 2` 识别；sym C2 改 PASS |
| W1 | asym 写 67 字超过题面「不超过 50 字」；语义正确但违规 | 维持 FAIL（属实，不改规则） |

修订后：asym **41/42**，sym **42/42**。

## 4. Gate A 结论

> **G-A（asym 量化值不值）：不值得。asym 相对 sym 无任何可测质量收益，建议回退 sym。**

依据：
1. 42 题上 sym 42/42、asym 41/42，唯一差异 W1 是「是否遵守 50 字上限」的指令遵循随机性，非量化精度差异；其余 41 题逐题一致。
2. 按 ROADMAP 的决策门（「asym 若在 18 题上无得分提升且无 perplexity 优势，则考虑回退 sym」）：asym 在 M17 上 17/18，**低于** sym 18/18，触发回退条件。
3. 回退收益（已实测，见 M20_REPORT §3.2）：每专家省 92,160 B（2.7%）→ GPU alloc 36.66 → 35.90 GB（**−0.76 GB**，208 槽×40 层）、磁盘 ~1.9 GB、GB/token −2.4%；固定流速度持平（104.33 vs 104.12 ms，噪声内）；并去掉 asym 独有的 per-row zero-point 反量化支路。

**落地（2027-01-02 已执行，用户确认按建议）**：
- 默认权重目录已切到 `q4_sym_m18`（`runtime_config.DEFAULT_Q4_DIR`，可用 `LLADA3_Q4_DIR` / `--q4` 覆盖）；门禁与 M20–M21 探针默认值同步（M20_REPORT §4.4）；
- 切换后门禁全过：pytest 79 passed、`m15_equiv` 与基线一致（ARGMAX 2211）、`m5_accept` 7/7 PASS（gpu_alloc 35.90 GB）；
- `q4/`（asym，66 GB）**暂留不删**，稳定运行后再回收；
- **M20.6 的「删 q4_sym_m18」计划已反转为「保留 sym、回收 asym」**。
