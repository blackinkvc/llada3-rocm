# M20 报告：基线、基准规范与质量门禁（Gate A）

> 日期：2027-01-02
> 关联：[ROADMAP_M20.md](ROADMAP_M20.md) · [M19_REPORT.md](M19_REPORT.md) · [KEYS.md](KEYS.md) · [M20_QUALITY.md](M20_QUALITY.md)
> 口径：固定 token 流（`logs/_m19_ref_ids.json`，504+128）、预热 12 步、≥3 次独立子进程取 **median**。

## 1. 概览

| 项 | 结论 |
|---|---|
| M20.1 timeline | wall **91.63 ms/步（10.91 tok/s）**（6 步平均，内含 310 hits / 9.8 misses per step）；四类：**同步 26.96 ms（29.4%）、等待 9.65 ms（10.5%）、发射 46.63 ms（50.9%）、Python 8.39 ms（9.2%）**；分项和与 wall 闭合误差 **0.000 ms** |
| M20.2 基准规范 | `probe/m20_bench.py`：单个独立子进程跑固定流，默认 `--repeats 3`，取 median/min/max。**基线（M19 代码 + asym q4）**：avg **106.56 ms（9.38 tok/s）**（w12 **104.33 ms / 9.58 tok/s**），median 步长 101.3 ms，tail50 102.9 ms（9.72 tok/s），hit **93.4%**，0.0716 GB/tok，init 22.6 s，alloc 36.66 GB；3 次重复极差 0.3% |
| M20.3 质量基线 | 42 题（M17 18 + 扩展 24）：asym **41/42**，sym **42/42**；唯一分差 W1 为字数上限；**Gate A：asym 无质量收益，建议回退 sym**（详 §4、[M20_QUALITY.md](M20_QUALITY.md)） |
| M20.4 路由统计 | 149 条 / 4204 token / 40 层：coverage@208 **84.8%**，@256 **89.8%**，@320 94.6%；每层活跃 498.5/512；单 (prompt,层) 并集均值 66.6、**98.0% ≤208**；**Gate B 不通过（@256 <95%）→ 不剪枝** |
| M20.5 启动/配置 | 12 个 `LLADA3_*` 开关收敛为 `RuntimeConfig`（`rt.rc`，env 完全兼容）；init 22.59 s = 读入 meta/emb/lm_head **12.77 s（56.5%）** + 非专家常驻 5.93 s（26.3%）+ KDA 图 2.56 s + arena 0.94 s + MLA 图 0.35 s；首次 prefill（冷 JIT）13.02 s（详 §6） |
| M20.6 清理/tag | 默认已切 sym（§4.4，门禁全过）；`q4/` 暂留；tag/提交随收尾（§7） |

---

## 2. M20.1 统一 timeline 剖析（`probe/m20_timeline.py`）

探针：504-token 固定 prompt，预热 12 步后计 6 步；给 40 层 × 16 个 host 段挂 `torch.cuda.Event` 计时（GPU 侧另记 6 类 span），
并记录每层 miss 数与读盘字节。产物：`logs/_m20_timeline.json/.csv/.log`（`meta.init_s=23.0`，`alloc 37.05 GB`，`kda_w8=210`）。

### 2.1 一步总账（ms）

| 类别 | ms/步 | 占比 | 含义 |
|---|---:|---:|---|
| **同步 sync** | 26.96 | 29.4% | `topk_idx.cpu()` 每层一次 + 步末 `sync_end` 等 host 阻塞同步 |
| **等待 wait** | 9.65 | 10.5% | miss 专家读盘等待（host 线程池 copy-in） |
| **发射 launch** | 46.63 | 50.9% | 图 replay、eager kernel 提交、arena copy、gate/shared 发射等 |
| **Python** | 8.39 | 9.2% | 40 层调度/patch 逻辑/hooks 之外的纯 Python 开销 |
| **合计** | **91.63** | 100% | 与 wall 闭合误差 0.000 ms |

### 2.2 host 段汇总（ms/步）

| 段 | ms | 段 | ms |
|---|---:|---|---:|
| `mlp` 合计（40 层 MoE，含 gate/sync/load/replay） | 63.74 | `attn` 合计（KDA 35 + MLA 7） | 15.78 |
| ├ `attn_kda` | 13.21 | ├ `attn_mla` | 2.57 |
| `in_norm`（40 层） | 3.09 | `post_norm`（40 层） | 3.19 |
| `layer_gaps` | 2.53 | `fwd` 整前向 | 89.48 |
| `argmax`（host） | 1.95 | `lm_head` | 0.13 |
| `emb` / `final_norm` / `cast` | 0.04 / 0.08 / 0.03 | `fwd_other` | 1.03 |
| 40 层累计 `gate` | 9.2 | 40 层累计 `sync` | 25.0 |
| 40 层累计 `load`（其中 wait 9.65） | 10.8 | 40 层累计 `shared` | 7.1 |

### 2.3 GPU event span（ms/步）

| span | ms | span | ms |
|---|---:|---|---:|
| `attn_kda`（35 层图内） | 28.34 | `attn_mla`（7 层图内） | 6.25 |
| `mlp`（合计） | 53.90 | ├ `gate` | 3.97 |
| ├ `replay`（expert 图） | 18.24 | ├ `shared` | 3.79 |
| └ `load`（miss 拷贝） | 7.02 | `attn` 合计 | 34.59 |

**读法**：host 侧 91.6 ms 不是 GPU 算不完，而是 **host 串行链**：每层一次 `topk` 同步（共 ~27 ms）把 CPU 与 GPU 锁死成
「发射 → 等 GPU → 算下一层」的 ping-pong；发射 46.6 ms 中大头是 82 次逐层图 replay + 210 个 KDA W8 GEMV 的 host 提交。
GPU 侧各 span 之和 121.5 ms > wall 91.6 ms，说明 **GPU 有 ~30 ms 是空闲等 host 的**（与 M18 结论一致，queued 重叠只发生在层内）。
→ 决定：decode 侧优先做 M22（驻留/命中）与 M23（整步图消同步/发射），本里程碑不改 decode 路径，只做测量与 M21 prefill。

---

## 3. M20.2 基准规范（`probe/m20_bench.py`）

- 固定流：`logs/_m19_ref_ids.json`（504-token prompt 的 prefill 后重放 128 个参考 token）；每轮 `--repeats` 个**独立子进程**（避免 Triton/图缓存/页缓存跨轮影响），去掉前 12 步预热，汇总 median/min/max。
- 产物：`logs/_m20_bench_<label>.json`（含每轮明细 `_r1/_r2/_r3.json`）。
- **本机无 `rocm-smi/amdsmi`**，`gpu_clk/gpu_temp` 记为 `null`（已在 meta 标注）。

### 3.1 基线（M19 代码 + asym `q4`，`--label baseline`，2027-01-02 15:41）

| 指标 | median | min | max |
|---|---:|---:|---:|
| avg ms/步（含预热步） | 106.56 | 106.39 | 106.73 |
| tok/s（含预热步） | 9.38 | 9.37 | 9.40 |
| avg ms/步（去前 12 步） | 104.33 | 104.06 | 104.42 |
| tok/s（去前 12 步） | 9.58 | 9.58 | 9.61 |
| median 步长 ms | 101.3 | 100.6 | 101.4 |
| tail50 avg ms | 102.9 | 102.02 | 103.02 |
| hit rate | 0.9344 | 0.9344 | 0.9344 |
| GB/token | 0.0716 | 0.0716 | 0.0716 |
| init s | 22.6 | 22.5 | 22.7 |
| alloc GB | 36.66 | 36.66 | 36.66 |

> 3 次重复极差 0.3%，`hit/miss/GB` 三次逐位相同（确定性固定流）。**以后所有改动以此表为唯一对比基线**；
> 单次跑出的数字不进入结论。M20.1 timeline 的 91.63 ms 是 6 步、含整理期（探针 hook 开销）的剖析口径，不作为基准。

### 3.2 对照：sym 版（`q4_sym_m18`，`--label sym`，2027-01-02 17:35）

| 指标 | asym median（基线） | sym median | 差 |
|---|---:|---:|---:|
| avg ms/步（w12） | 104.33 | 104.12 | −0.2%（噪声内） |
| tok/s（w12） | 9.58 | 9.60 | +0.02 |
| tail50 ms | 102.9 | 101.78 | −1.1% |
| hit rate | 0.9344 | 0.9342 | 持平 |
| GB/token | 0.0716 | 0.0699 | **−2.4%** |
| alloc GB | 36.66 | **35.90** | **−0.76 GB** |
| 3 次重复极差（w12） | 0.36 ms（0.3%） | 5.2 ms（5%，r1 异常偏慢） | sym 轮间方差偏大 |

结论：sym 速度与 asym 在噪声内持平（tail50 略好 1%），省 **0.76 GB 显存**（208 槽×40 层×92,160 B）与 ~1.9 GB 磁盘，GB/token 降 2.4%；
**无任何速度代价支持保留 asym**。产物 `logs/_m20_bench_sym.json` 及 `_r1.._r3.json`。

---

## 4. M20.3 质量基线（Gate A：asym vs sym）

题集：`tests/eval/prompts.json` = M17 原 18 题（`set=m17`）+ 扩展 24 题（`set=ext`，math 8 / code 8 / knowledge 4 / logic 4），共 42 题。
运行：`tests/eval/run_eval.py`（OpenAI 兼容接口，`--thinking on`，`--history-nudge`；m17 `max_tokens=2048`，ext `max_tokens=1024`）。
评分：`tests/eval/score.py` 规则判分（只看最终 `content`，不看 reasoning；边界题人工复核）。对比：`tests/eval/ab_compare.py`。

### 4.1 结果

<!-- QUALITY_TABLE_START -->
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

唯一差异项 **W1**（写作，≤50 字概括）：asym 写了 67 字（语义要点齐全但超字），sym 47 字合格。
其余 41 题两版逐题同时通过。输出形态：空答/截断各 0；平均 content 263.7 vs 240.1 字，平均 reasoning 478.1 vs 402.6 字；
finish=stop 41/42 vs 42/42。详见 [M20_QUALITY.md](M20_QUALITY.md)。
<!-- QUALITY_TABLE_END -->

### 4.2 人工复核与评分修正

- **M3**：原 M17 参考答案 `67/150` 与题面不符（1..100 取两数、和能被 3 整除：C(33,2)+34×33=1650，1650/4950=**1/3**）。模型答 1/3 正确，已更正 `prompts.json` 与 `score.py::chk_M3`。
- **E_C6**：模型给出正确的相关子查询 SQL；原 `chk_E_C6` 强制要求 `OVER`/`GROUP BY`，误判为 FAIL。已允许「相关子查询」写法，重评通过。
- **C2**：sym 的修法 `if not x % 2` 正确（等价 `x % 2 == 0`），原规则只认 `==0`/「偶数+奇数」字样，误判 FAIL；已放宽，sym C2 通过。
- **W1**：asym 概括语义准确但 67 字 > 50 字上限，判 FAIL，属实不改。

### 4.3 Gate A 结论

<!-- GATE_A_START -->
**asym 量化不值得：相对 sym 无任何可测质量收益，建议回退 sym。**

- 42 题 sym **42/42** vs asym **41/42**；M17 上 sym 18/18 高于 asym 17/18，按决策门（asym 在 18 题上无得分提升 → 考虑回退）**触发回退条件**。
- 唯一分差 W1 是「是否遵守 50 字上限」的指令遵循差异，非量化精度差异；其余 41 题逐题一致。
- 回退收益（已实测，§3.2）：GPU alloc 36.66 → 35.90 GB（**−0.76 GB** = 208 槽×40 层×92,160 B；磁盘 ~1.9 GB），GB/token −2.4%，固定流速度持平（w12 104.33 → 104.12 ms，噪声内）；并去掉 asym 独有的 per-row zero-point 反量化支路。
- 落地决定（用户 2027-01-02 拍板：按建议执行）：**默认权重目录切到 `q4_sym_m18`**；`q4/`（asym，66 GB）暂留，确认后回收。

### 4.4 切换落地（M20.6 前半）

| 改动 | 位置 |
|---|---|
| `DEFAULT_Q4_DIR` = `C:/LLaDA3-ROCm/q4_sym_m18`，支持 `LLADA3_Q4_DIR` 覆盖；`server.py` 改为从 `runtime_config` 导入（不再各自写死） | `src/llada3_rocm/runtime_config.py`、`src/llada3_rocm/server.py` |
| 门禁 / M20–M21 探针默认 q4 同步指向 sym（`m15_equiv`、`m5_accept`、`m20_bench`、`m20_timeline`、`m20_init_profile`、`m20_router_stats`、`m21_prefill_profile`）；`tests/test_m*` 的 `LLADA3_Q4_DIR` 默认值同步 | 同左 |
| M15–M19 历史探针保持原 `q4`（asym）字面量不变（冻结的实验记录；重跑时用 `--q4`/环境变量覆盖） | `probe/m1[5-9]*` |

切换后门禁（全部在默认 sym 配置下）：

| 门禁 | 结果 |
|---|---|
| `pytest -q tests` | **79 passed**（3m39s；含 4 项 `test_runtime_config.py`） |
| `probe/m15_equiv.py`（图开/关两次） | TOKENS1/TOKENS2 两次逐位一致，`ARGMAX 2211` 与 M15/M18 基线一致（`logs/_m20_6_m15_equiv*.log`） |
| `probe/m5_accept.py --new 128` | 7/7 PASS：`gpu_alloc 35.90 GB`、peak 36.42 GB、host 9.61 GB、hit 90.5%、0.101 GB/tok（`logs/_m20_6_m5_accept.json`） |
<!-- GATE_A_END -->

---

## 5. M20.4 路由统计与专家画像

<!-- ROUTER_START -->
探针 `probe/m20_router_stats.py`（只读 gate 权重、在 gate 处挂 token 计数钩子，只跑 prefill 不问生成；结果 `logs/_m20_router_stats.json/.log`）。
校准集 `tests/eval/router_calib.json`：**149 条 / 7 领域**（zh 29、en 28、code 24、math 24、qa=M17 18 题、ext 24、long 2 篇长文），
共 **4204 个 token**，40 个 MoE 层（L2–L41）、512 专家、top-k=8。init 22.5 s，alloc 36.66 GB。

### 5.1 coverage@K（K 槽能覆盖多少路由权重）

| K | 每层均值 | 最差层（L2） | 最好层 | 跨层合并 ID 池（pooled） |
|---:|---:|---:|---:|---:|
| 170 | 79.54% | 73.98% | 87.56%（L6） | 44.4% |
| **208（当前 arena）** | **84.77%** | 79.99% | 91.37%（L6） | 52.2% |
| 256 | **89.82%** | 85.86% | 94.81% | 61.5% |
| 320 | 94.62% | 91.78% | 97.73% | 72.8% |

> 口径：对每个 (层, 领域) 统计该层专家权重的累计占比（按 token 路由次数加权），取使占比达 K 个专家的覆盖；表中为 40 层平均/最差。
> 「pooled」是把所有层的专家 id 当成同一集合（不区分层），仅作参考——实际驻留按层分槽，应看 per-layer 列。

- 单看覆盖：208 槽已覆盖 ~85% 路由权重（即固定槽驻留下的理论 ceiling，miss 仍会是 15% 左右），这也解释了固定 LRU 下 hit 稳在 ~93%（LRU 还会命中跨 prompt 的超级专家）；要到 **≥95% 权重** 需要 ~330+ 槽，远超显存余量。
- **Gate B（512→256 剪枝）不通过**：`coverage@256` 均值 **89.82%**（最差层 85.86%）< 95% 门槛，按 ROADMAP 判定 **不做剪枝**，M25 暂缓；主攻 M22 驻留 + M23 整步图（含零权重占位回退）。

### 5.2 专家活跃度与超级专家

- 40 层中每层活跃专家数（149 条 prompt 并集）平均 **498.5 / 512**（min 474，max 509）→ 在 B200 类多样化负载下几乎 512 个专家都会用到，「按全量负载静态裁剪/固定驻留」不现实，只能按 prompt 自适应。
- Top-20 超级专家（按 token 计数，lift = 相对均匀 512/512 的倍数）：

| 层 | 专家 | 命中次数 | 占该层比例 | lift |
|---:|---:|---:|---:|---:|
| L18 | e359 | 3105 | 9.23% | 47.3× |
| L11 | e505 | 2671 | 7.94% | 40.7× |
| L38 | e317 | 2594 | 7.71% | 39.5× |
| L35 | e95 | 2142 | 6.37% | 32.6× |
| L26 | e271 | 1983 | 5.90% | 30.2× |
| L14 | e400 | 1934 | 5.75% | 29.4× |
| L9 | e71 | 1912 | 5.69% | 29.1× |
| L24 | e420 | 1886 | 5.61% | 28.7× |
| L32 | e343 | 1758 | 5.23% | 26.8× |
| L8 | e505 | 1693 | 5.03% | 25.8× |
| L19 | e194 | 1689 | 5.02% | 25.7× |
| L19 | e13 | 1677 | 4.99% | 25.5× |
| L29 | e248 | 1671 | 4.97% | 25.4× |
| L3 | e290 | 1584 | 4.71% | 24.1× |
| L7 | e495 | 1578 | 4.69% | 24.0× |
| L39 | e77 | 1568 | 4.66% | 23.9× |
| L22 | e163 | 1540 | 4.58% | 23.4× |
| L8 | e372 | 1540 | 4.58% | 23.4× |
| L31 | e492 | 1532 | 4.56% | 23.3× |
| L8 | e500 | 1531 | 4.55% | 23.3× |

- 领域 × 头部专家（每领域 top 3）：
  - **zh**：L18 e359（12.0%）、L26 e271（10.7%）、L11 e505（10.6%）
  - **en**：L18 e359（12.5%）、L7 e394（11.5%）、L11 e505（11.4%）
  - **code**：L18 e359（12.0%）、L7 e116（11.1%）、L7 e94（10.1%）
  - **math**：L18 e359（12.1%）、L22 e163（11.7%）、L7 e495（11.6%）
  - **qa（M17）**：L38 e317（8.4%）、L39 e77（8.0%）、L7 e495（7.3%）
  - **ext（短问答）**：L18 e359（11.4%）、L11 e505（9.3%）、L18 e393（9.2%）
  - **long（长文）**：L30 e463（11.7%）、L38 e446（11.3%）、L20 e390（11.0%）
  - 跨领域普遍是 L18 e359 / L11 e505 这类通用「通才」；L7 e116/e94 偏 code、L38/L39 一对偏 qa——**路由确有领域分离，但通用专家占主导**。

### 5.3 单 prompt 的 prefill 专家并集（M22.2 / M23.1 决策依据）

| 统计 | 均值 | p50 | p90 | max |
|---|---:|---:|---:|---:|
| 单 (prompt, 层) 并集专家数 | **66.6** | 57.0 | 93.0 | **333** |
| 单 prompt（跨 40 层平均后）并集 | 66.6 | 56.4 | 87.4 | 248.8 |

- **≤208 槽的 (prompt, 层) 单元占 98.0%**（仅 5 个长输入在其峰值层超过：long_01 333、L1 296、L2 293、long_02 276、W1 275）。
- 分领域平均并集：math 50.9、zh 49.4、en 56.6、code 65.7、ext 72.1、qa 109.1、long 204.9。
  短 prompt（≤32 token）平均 55–70 个；长 prompt（169–291 token）在 180–333 之间。

**结论（给 M22.2 / M23.1）**：
1. 常规短/中 prompt 的每层 prefill 并集（~57 个）远小于 208 槽 → 「按 prompt 并集重排驻留」能让 decode 阶段接近 100% 命中，前提是 decode token 路由仍落在该 prompt 的 prefill 并集内（M22.2 实测）。
2. 长 prompt 在部分层会超过 208（最多 333）→ 必须有溢出策略：弹性槽 LRU 或 M23.1 的 zero-weight 占位 + 回退；不能假设「全命中」。
3. 超级专家按层出现且稳定（L18 e359 占 9.2%），做固定保留位（每层固定 4–8 个槽）可兜底跨 prompt 复用。
<!-- ROUTER_END -->

---

## 6. M20.5 启动/配置整理

### 6.1 配置收敛：`RuntimeConfig`

<!-- CONFIG_START -->
（详见 [KEYS.md §9](KEYS.md)；`src/llada3_rocm/runtime_config.py` 单一开关表，`stream_model.py` 不再散读 `os.environ`；`tests/test_runtime_config.py` 覆盖默认值/环境变量覆盖/`diff_from_defaults()`。）
<!-- CONFIG_END -->

### 6.2 init 分项

<!-- INIT_START -->
`probe/m20_init_profile.py`（新进程冷启动、默认开关全开；`logs/_m20_init.json/.log`）：

| 阶段 | 秒 | 占比 | 说明 |
|---|---:|---:|---|
| `meta_emb_lmhead` | 12.77 | 56.5% | 读 meta 分片里的 embedding / lm_head / 非专家 bf16 权重（尺寸最大，主要受盘读带宽/页缓存影响） |
| `materialize_nonexperts` | 5.93 | 26.3% | 42 层非专家张量常驻 GPU + gate 权重提升为 fp32 |
| `kda_graphs` | 2.56 | 11.3% | 35 个 KDA 层逐层图捕获 |
| `arena_alloc` | 0.94 | 4.2% | 专家 W4 arena 显存分配（208 槽×40 层） |
| `mla_graphs` | 0.35 | 1.5% | 7 个 MLA 层逐层图捕获 |
| `kda_w8` | 0.04 | 0.2% | KDA 6 个投影转 int8 行级（`_install_kda_w8_projections`，量级最小） |
| 其余（index/rmsnorm/mlp_aux） | 0.00 | — | 可忽略 |
| **合计 init_wall** | **22.59** | 100% | 与分项和闭合（未计入 +0.00 s） |
| prebuild expert graphs | 0.24 s | — | 服务路径：预建 40 张专家图 |
| 首次 prefill（504 token，冷 JIT） | 13.02 s | — | 含首用 kernel 的 Triton 编译；`first_decode` 0.38 s，`second_decode` 0.163 s |
| gpu_alloc / peak | 36.98 / 37.21 GB | — | 默认开关（`rt.rc` 见 JSON） |

**读法**：init 22.6 s 是一次的、可以在服务常驻下忽略；**真正影响体感的是首次 prefill 13.0 s（冷 JIT+prefill 本身）**，M21 专攻；
若想压 init：`meta_emb_lmhead` 12.8 s 已是读盘下限（~8 GB 量级权重），`materialize_nonexperts` 5.9 s 里主要是 KDA int8 量化与 H2D。
Triton 缓存为默认 `~/.triton/cache`（未额外调优）；`mlp_aux_graphs=0`（开关关）、`gidx_pin/miss_overlap/expert_tail_fuse` 均为关（默认）。
<!-- INIT_END -->

---

## 7. M20.6 清理、tag 与磁盘

<!-- CLEAN_START -->
- 默认权重已切 sym（§4.4）：`q4_sym_m18`（64 GB）为默认，`q4/`（asym，66 GB）**暂留不删**，待稳定运行后再回收磁盘。
- 磁盘现状（2027-01-02 17:50）：C 盘剩 ~121 GB。
- git tag `m19-baseline`、提交与推送：随收尾（task #11）一并做。
<!-- CLEAN_END -->

---

## 8. 遗留与下一步

- M21.1–M21.4（prefill/TTFT）：先出 M21.1 时间线，再做 expert 聚合 GEMM + 读盘流水（目标 TTFT 11.4 s → 6–8 s）。
- M22 起按 ROADMAP 推进；M23 整步图是 decode 上 13–15 tok/s 的关键，M20.1 的「同步 27 ms + 发射 46.6 ms」即其收益来源。
