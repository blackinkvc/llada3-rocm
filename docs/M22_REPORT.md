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
