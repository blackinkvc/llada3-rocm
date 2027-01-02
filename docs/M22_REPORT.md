# M22 报告：驻留、显存与自适应路由

> 日期：2027-01-02 · 状态：进行中（M22.1 完成；M22.2–M22.4 见后续小节）
> 关联：[ROADMAP_M20.md](ROADMAP_M20.md) · [M20_REPORT.md](M20_REPORT.md) · [M21_REPORT.md](M21_REPORT.md) · [M23_REPORT.md](M23_REPORT.md)

## M22.1 非专家减重：dense L0–1 + 40 个 shared expert int8 行级

### 做了什么

- `stream_model.py::_install_nonexpert_w8`（`__init__` 里紧跟 `_install_kda_w8_projections`、在 KDA/MLA 图捕获之前）：
  把 dense 层 L0–1 的 MLP（`first_k_dense_replace=2`）和 40 个 MoE 层的 `mlp.shared_experts`
  的 `gate_proj / up_proj / down_proj` 共 **126 个 `nn.Linear`**（bf16）用 `quantize_w8_rowwise`
  转成 int8 行级 + per-row fp32 scale，替换为 `_W8Linear`（复用 M19 的 `gpu_w8_gemv_row` Triton kernel；
  单 token decode 走 int8 GEMV，prefill/多 token 走 dequant→bf16 `F.linear`）。
- `_w8_launch_cfg(rows, k)` 抽成模块级函数（与 KDA W8 共用同一套 block_k/num_warps 选取规则）。
- 开关：`RuntimeConfig.nonexpert_w8`，`LLADA3_NO_NONEXPERT_W8=1` 回退，**默认开**。

### 先量出占用（`probe/m22_nonexpert_w8.py`，同一进程配置分别冷启动）

| 项 | 实际字节（bf16） | int8 行级后 | 省 |
|---|---:|---:|---:|
| dense L0–1（2 层 × 3 矩阵：6144×2560 / 2560×6144） | 188.74 MB | 94.52 MB | 94.22 MB |
| 40 个 shared expert（40 × 3 矩阵：768×2560 / 2560×768） | 471.86 MB | 236.56 MB | 235.30 MB |
| **合计（126 个矩阵）** | **660.60 MB** | **331.08 MB** | **329.53 MB（−49.9%）** |

装上后的实测（`logs/_m22_nonexpert_{on,off}.json`，`q4_sym_m18`、208 槽、42 层 resident）：

| 指标 | OFF（bf16） | ON（int8 行级） | 差 |
|---|---:|---:|---:|
| `gpu_alloc`（init 后） | 35.893 GB | **35.557 GB** | **−0.336 GB** |
| `gpu_peak`（init 后） | 35.893 GB | 35.557 GB | −0.336 GB |
| init 额外耗时 | — | **0.08 s**（126 矩阵） | 可忽略 |
| 首次 prefill（冷 JIT，504 tok） | 12.45 s | 12.39 s | 噪声内（prefill 回退 dequant→bf16 linear 无可见代价） |

> ROADMAP 原估「释放 ≥1GB（约 +7 槽/层）」偏高：dense L0–1 + shared 的 bf16 总量只有 0.66 GB，
> 行级 int8 **理论上限就是 0.33 GB**（≈ 2.5 槽/层：0.33GB / 3.32MB / 40 层）。
> 剩余非专家大头是 embedding 0.81 GB、lm_head bf16 0.81 GB + W8 0.40 GB、MLA 7 层 0.76 GB、
> KDA 35 层 W8 后 ~2.3 GB —— 均不在 M22.1 范围。

### 正确性

| 检查 | 结果 |
|---|---|
| `m15_equiv`（ON） | `TOKENS1 [13,198,32,3782,42669,198,33,5402,6778,198,34,5187]`、`TOKENS2 [264,5248,198,35,3516,354]`、`ARGMAX 2211`，与 M15/M19/M21 基线逐位一致（`LAST_LOGIT_MAX 24.0`，OFF 对照 `24.125`，历史值 24.25 属末位 logit 抖动） |
| `m15_equiv`（OFF） | 同上，token 逐位一致 |
| `probe/m22_nonexpert_equiv.py`（8 步贪心 logits 对照，`logs/_m22_logits_{on,off}.npz`） | 9 个位置 argmax 全同、贪心 token 逐位相同；logits 最大绝对差 3.52（157k 词表上，相对 top1 差值 ≤0.5），mean 0.157——int8 行级舍入 + SwiGLU 逐层放大的预期量级 |
| 模块级微检（快路径 int8 GEMV vs dequant-bf16 `F.linear`，实际权重） | 每矩阵 max abs 0.0039–0.03125、相对误差 ≤0.7%（≤1 bf16 ulp；fp32 累加顺序差） |

### 门禁

| 门禁 | 结果 |
|---|---|
| `pytest -q tests` | **80 passed**（基线 79 + 新增 `test_nonexpert_w8_install_and_gemv_ulp`；`test_resident_q4_matches_streaming_q4` 加 `LLADA3_NO_NONEXPERT_W8=1` 固定两路同为 bf16，与 M19 对 KDA W8 的处理一致） |
| `m20_bench --repeats 3`（固定流，`logs/_m20_bench_m22_1_on.json`） | avg **107.19 ms（9.33 tok/s）**（min 106.71 / max 110.20），w12 104.49、median 步 100.1、tail50 101.64（9.84）、hit **93.42%**、0.0698 GB/tok、alloc **35.56 GB**（基线 106.58 / 104.30 / 93.4% / 0.0704 / 35.90 GB）→ 速度持平（噪声内），命中/字节逐位不变，**少 0.34 GB** |
| `m5_accept --new 128`（`logs/_m22_m5_accept_on.json`） | **7/7 PASS**：init 23.6 s，prefill 冷 12.32 s，gpu_alloc 35.56 GB，peak 36.09 GB，host_peak 9.09 GB，hit 90.6%，0.100 GB/tok，avg 116.6 ms（8.57 tok/s，last50 9.44） |

### 结论

- M22.1 以 0.08 s 的 init 代价换来 **0.336 GB 常驻显存**（35.89→35.56 GB），decode 速度不变（被减重的权重原本只占 ~3 个 GEMV/layer，很小）；
- 收益不如 ROADMAP 原估（0.33 vs ≥1 GB 上界不同），后续 256 槽扩容余量主要看 208→256 的 +6.5 GB 是否仍能压进 ≤44 GB peak；
- 回退开关：`LLADA3_NO_NONEXPERT_W8=1`。

---

## M22.2 prompt 自适应驻留（频次/新近度填槽 + 固定/弹性分区）

### 先做离线策略评估（`probe/m22_trace.py` + `probe/m22_residency_sim.py`）

为不盲改、先看策略上限：用 gate forward hook 录下固定流（504 prompt + 127 强制 decode 步）每层每步的 `topk_idx`
（`logs/_m22_trace.npz`，40 层 × 127 步 × 8 = 40640 次查找；基线运行时 miss 2742、hit 93.42%），
在单层容量 208 的精确缓存模拟器上对比策略（`logs/_m22_sim.log`）：

| 策略（每层 208 槽） | miss/40640 | hit | miss/步 | 有 miss 的步 |
|---|---:|---:|---:|---:|
| LRU（= 现状：prefill 频次序 + decode LRU） | 2702 | 93.35% | 21.28 | 127/127 |
| **理论下限：prefill top-208 固定 + 之后不再删已见专家（compulsory）** | 2187 | 94.62% | 17.2 | — |
| oracle_static（事后按 decode 频次选 208，上界） | 20 | 99.95% | 0.16 | 20/127 |
| 固定集 F=64/96 + 弹性 LRU（修好容量后） | 2694/2679 | 93.37/93.41% | 21.2/21.1 | 127/127 |
| LFU / LFU+prefill 加权 / 衰减 / 两阶段重排（w=4..32） | 2667–4944 | 87.8–93.4% | — | — |
| 仅新近度加权（decay 0.9–0.99 或只看 last-k） | 2779+ | ≤93.16% | — | — |
| **union-last-32 优先 + 频次填满 + 固定集 F=96** | **2588** | **93.63%** | **20.38** | 127/127 |

关键发现（直接影响 M23）：

1. **208 槽下 LRU 已接近上限**：任何只调淘汰/排序的策略最多逼近 compulsory 界 94.62%（比 LRU +1.3pp），
   因为 decode 每步平均要碰 1–17 个「prefill 没见过/没进前 208」的新专家；**任何策略都做不到「整步全命中」**
   （基线每步 21 miss，最好 ~20 miss；每步至少 1 个 miss 的概率 100%）。
2. `oracle_static`（事后知道 decode 用哪些专家）能做到 99.95%，但 prefill 频次对它预测力弱（top-208 只覆盖 94.6%）；
   union-last-32（最近 32 个 prompt token 的专家优先）比纯频次再砍 ~90 miss/127 步。
3. 短 prompt（32 token，`logs/_m22_trace_s32.npz`）：基线 miss 4709（88.4%）——prompt 并集只有 ~94 个，
   后 114 个槽全靠 decode 现场填；固定集对它基本中性（F=96: 4739 vs 4713，+0.05pp miss，噪声级）。
4. 容量才是硬杠杆（离线 compulsory 界）：208→224→240→256→288→320 = 94.62 → 95.17 → 95.61 → **96.01** → 96.75 → 97.35%。

### 实现（`LLADA3_NO_ADAPTIVE_RESIDENCY=1` 可关，默认开）

- `PackedExpertArena`（M22.2）：
  - `fixed[layer]` 固定集 + `alloc()` 淘汰顺序：跳过固定集（并尊重 `protect`）→ 仅当剩余槽全是固定集才退化为忽略固定集
    （保证 prefill 中途换 prompt 不会死锁）；`commit_prefill(li, desired_order, fixed=...)` 落固定集，`drop_layer` 清空。
  - decode 的所有 miss 入口（`_decode_finish_misses_packed` 等）都走 `alloc()`，因此**固定集只在弹性槽内被 LRU 淘汰**。
- `_prefill_moe_layer`（M22.2）：
  - 排序分改成「最近 `residency_recent=32` 个 prompt token 命中的专家优先（越近越前）→ 其余按 (prefill 次数, 末次位置) 降序」；
  - 前 `residency_fixed=96` 个进固定集；`desired_order` 逆序写入（front = 最该先淘汰），保持原 LRU 语义；
  - `RuntimeConfig` 新开关：`adaptive_residency`（`LLADA3_NO_ADAPTIVE_RESIDENCY`）、`residency_fixed`（`LLADA3_RESIDENCY_FIXED`，96）、
    `residency_recent`（`LLADA3_RESIDENCY_RECENT`，32）。

### A/B（固定流 3 次独立进程，`m20_bench`）

| 指标 | OFF（`LLADA3_NO_ADAPTIVE_RESIDENCY=1`） | **ON（默认）** | 差 |
|---|---:|---:|---:|
| avg ms（w12，median [min,max]） | 105.86 [104.32, 106.27] | **105.61 [105.49, 105.74]** | −0.24%（噪声内） |
| avg ms（含预热，median） | 108.24 [106.67, 108.69] | 107.61 [107.49, 107.68] | −0.6% |
| tok/s w12（median） | 9.45 | 9.47 | +0.02 |
| tail50 ms | 103.39 | 103.75 | 噪声内 |
| **hit rate** | 93.42% | **93.55%** | **+0.13pp** |
| **GB/token** | 0.0698 | **0.0684** | **−2.0%**（miss 少 ~5%） |
| init s / alloc GB | 23.5 / 35.56 | 23.7 / 35.56 | 不变 |

- token 一致性：驻留策略不改任何计算（只改淘汰顺序），`m15_equiv` 与 M22.1 ON 逐位一致（`TOKENS1/TOKENS2` 同、`ARGMAX 2211`、`LAST_LOGIT_MAX 24.0`）。
- 结论：命中/字节有可复现的小幅正收益（miss −5%、GB/tok −2%），**时延增益在 ±8% 单次噪声下只到噪声下沿**（−0.2%~−0.6%）；
  离线界说明 208 槽上没有大收益空间 → 真收益要靠 M22.3 扩槽与 M23 消 host 开销。
- 单测：新增 `test_arena_fixed_partition_evicts_only_elastic`（合成 arena，验证固定集不被顶出、换 prompt 替换固定集、全固定退化）；
  `test_runtime_config.py` 增加新开关断言。
