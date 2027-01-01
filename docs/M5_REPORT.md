# M5 验收报告：42 层常驻非专家 + W4 专家 arena（LLaDA3.0-Air-Preview）

> 日期：2027-01-01 · 提交：M5d（验收/校验工具）+ M5b–M5g（见 `docs/M5_NOTES.md` §5–§10）
> 复现命令（均在 `E:/LLaDA3-ROCm/worktrees/dev`，解释器 `C:/Users/pamphile/AI/ComfyUI/venv/Scripts/python.exe`）：
>
> ```
> python probe/m5_accept.py --new 128                 # 504-token prompt + 128 token 生成（DoD 主验收，M5g 默认路径）
> python probe/m5_resident.py --new 200               # 短 prompt 200 token 稳态（短 prompt 验收）
> python probe/m5g_verify.py                          # 42 层：eager packed vs torch-graph vs fused-graph（token/logits/KL）
> python probe/m5_vs_bf16.py --new 12                 # W4 常驻 vs 官方 BF16 流式（teacher forcing 逐位置）
> python probe/verify_weights.py content --samples 8  # q4 vs 官方 BF16 权重抽样
> python probe/verify_weights.py build                # q4 SHA-256 + BF16 分片抽样清单
> python probe/verify_weights.py check [--fast]       # 对照清单校验
> ```
>
> M5e/M5f/M5g 起默认路径为：**packed W4 专家 arena（208 槽/层）+ 融合 W4 反量化 GEMV + 每层 CUDA Graph**
> （`m5_accept.py` 启动时 `prebuild_expert_graphs()` 一次性捕获 40 张图，~0.5s，不计入 decode 步时）。

## 1. DoD 对照（PLAN v0.2 M5 验收标准）

| 验收项 | 门槛 | 实测（504-token prompt → 128 token，42 层全量，M5e–M5g 后） | 结论 |
|---|---|---|---|
| GPU 侧内存 | ≤40GB | 峰值 **35.48GB**（packed arena 208 槽/层 = 27.6GB + 常驻 7.34GB） | ✓ |
| 主机内存 | ≤16GB | 进程峰值工作集 **5.07GB** | ✓ |
| 速度 | ≥2 tok/s | 128 token 平均 **172.6ms = 5.79 tok/s**（中位 162.4，min 130.1，max 376.0；末 50 步 176.9ms = 5.65） | ✓ |
| 均盘读 | ≤0.50 GB/token（目标 0.35） | **0.078 GB/token** | ✓（远低于目标线）|
| 专家命中率 | ≥60% | decode **92.7%**（37,652 / 40,640） | ✓ |
| 连续 200 token | 不崩 | 短 prompt 200 token 跑通（avg 184.3ms = **5.43 tok/s**，min 131.9） | ✓ |
| 512-token prompt TTFT | ≤60s | 504-token prefill **13.47s**（11,523 miss，38.23GB 专家读） | ✓ |
| 与参考 logits top-1 一致率 | ≥90% | W4 vs 官方 BF16：**11/12 = 92%**（仅 pos0 不同；mean KL 0.0227） | ✓ |

复现运行日志：`C:/LLaDA3-ROCm/m5g_accept_208.{log,json}`（最新）、`m5g_200b.log`（短 prompt）、
`m5g_verify42.log`（三路径 42 层对比）、`m5_accept.{log,json}` / `m5e_accept_208.*`（早期 M5d/M5e）、
`m5_vs_bf16.log/json`、`verify_content.log`、`verify_manifest.log`。

### 性能演进（同一台机器，42 层全量，W4 g32）

| 阶段 | 504+128 验收 avg | 短 prompt 200 token | 关键改动 |
|---|---|---|---|
| M5d | 312.6ms = 3.20 tok/s | — | 64 槽 bf16 arena + 批量 pinned 读 |
| M5e | 260.5ms = 3.84 tok/s | 257.8ms = 3.88 tok/s | packed W4 arena 208 槽/层（3.3MB/槽），命中反量化到 scratch |
| M5f | —（未跑全验收） | 218.5ms = 4.58 tok/s | 每层 CUDA Graph 捕获 8 专家整块计算（torch 路径） |
| M5g | **172.6ms = 5.79 tok/s** | **184.3ms = 5.43 tok/s** | 融合 Triton W4 反量化 GEMV（不走 bf16 scratch）+ 每层 graph + 预捕获 |
| M6（计划） | — | — | Self-Spec 投机解码，目标 tpf ≥ 2.0 |

## 2. 长上下文连续生成（504 prompt + 128 new，最终上下文 632，M5g 最新运行）

- init ~15–16s（42 层非专家 5.63GB + embed/lm_head 1.61GB 常驻 + packed 专家槽 27.6GB
  → `gpu_alloc 34.95GB`），prefill 后 `prebuild_expert_graphs()` 捕获 40 张图 **0.46–0.48s**。
- prefill 504 token：**13.47s**，11,523 个专家 miss，读 38.23GB（experts 直接并行读入 packed 槽位，
  层末仅保留每层最常用的 208 个专家；命中时 unpack 到共享 scratch）。
- decode 128 step：平均 **172.6ms**（median 162.4、min 130.1、max 376.0），末 50 步 176.9ms = 5.65 tok/s；
  hit 92.7%、0.078GB/token、GPU 峰值 35.48GB、主机峰值 5.07GB。
- 生成文本（W4 贪心，前 300 字符）：

```
 The capital of France is Paris.

The above is a long technical note about machine learning inference. The final line is a simple question and answer. The question is: what is the capital of France? Answer: The capital of France is Paris.

The above is a long technical note about machine learning in
```

长上下文下语义连贯、未崩，速度没有随上下文（504→631）明显衰减（末 50 步仍 5.65 tok/s）。

## 3. 正确性证据

1. **W4 常驻 vs 官方 BF16 流式**（`probe/m5_vs_bf16.py`，12 个位置，teacher forcing 同一 token 序列）：
   - top-1 一致 **11/12**；唯一不同是第 0 个位置（W4 `'.'`=13 vs BF16 `' _'`=1640，KL 0.1955），
     从第 1 个位置起两者选中同一 token 且之后 11 步贪心完全同步；
   - 逐位置 KL：0.0000–0.0247，均值 0.0227；logits 最大绝对差 1.27–3.02（量级 ≈ 量化噪声）；
   - 对照成本：BF16 流式 12 token 读了 **124.2GB**（142.4s），W4 稳态 0.31GB/token。
2. **逐位一致（bit-exact）回归**（`tests/test_m5_resident.py` 4 项 + `test_quant.py` 全过）：
   - resident vs streaming（同 q4 权重）logits 位一致；per-layer 配额 4 强制逐层淘汰仍位一致；
   - decode 批量 pinned 读开关对比：逐 4 步 logits maxdiff 0.0（`probe/m5c_verify.py` 13 步 maxdiff 0.0）；
   - 504-token prefill 新/旧路径 42 层 logits maxdiff 0.0；Triton unpack 与 torch 参考 bit-exact。
3. **M5e/M5f/M5g 路径一致性与误差量化**（`probe/m5g_verify.py`，42 层，5 prompt + 5 decode）：
   - eager packed（M5e）vs torch-graph（M5f）：**逐位一致**（maxdiff 0.0）；
   - eager vs fused-graph（M5g 默认）：6 个位置 token 完全相同 `[13,198,32,3782,42669,198]`；
     logits maxdiff 0.984（max|logit| 19.62，≈8 bf16 ulp 累积，71% 元素非零），
     分布 KL 均值 **4.2e-4**、最大 **1.7e-3**（远小于 W4 vs BF16 的 0.023）；
   - 3 层切片 fused vs eager：maxdiff 0.03125（1 个 bf16 ulp）。
   - 单测（`tests/test_m5_resident.py` 5 项 + `test_quant.py` 3 项，8 passed）：缓存/量化策略测试
     固定走 eager 非融合路径做逐位断言；`test_fused_gemv_path_matches_within_ulp` 覆盖默认路径。
4. **q4 权重内容抽样**（`verify_weights.py content --samples 8`，8 个随机 (layer, expert) × 3 矩阵）：
   反量化 vs 官方 BF16 相对 L2 误差 **0.0971–0.0977**（rms 比 1.004–1.005），与 W4-g32 量化噪声预期一致，
   说明 q4 文件确实由这批官方权重导出、布局正确。

## 4. 权重完整性清单（应对 E: T7 Shield 瞬断）

`probe/verify_weights.py build` 生成 `C:/LLaDA3-ROCm/weights_manifest.json`（65s）：

- **q4**：40 个 `layer_02..41.q4` 的完整 SHA-256 + 大小（合计 67.9GB），以及 `q4/meta.json` 哈希；
  `check` 可全量复算（~65s）或 `--fast` 只比大小。
- **BF16 分片**：24 个 `model-*.safetensors` 的文件大小 + 头/中/尾 3×1MB 块 SHA-256
  （全量 125GB 太长，抽样 + 大小足以发现截断/覆盖写）。
- 本次 `check --fast`：`OK - all files match manifest`。

## 5. 已知限制 / 风险

- **E: 盘**（BF16 125GB）仍是单点：已加读重试（6 次、退避）与抽样清单，但没有冗余副本；
  q4（68GB，C: 盘）才是日常运行依赖。
- 参考 logits 来自官方 BF16 贪心路径的 teacher-forcing 对比（12 位置）；样本量偏小但覆盖面含
  prefill 与 11 步 decode；更长对比每 12 位置约 2.5 分钟（124GB 读）。
- 内存余量：packed arena 208 槽/层（27.6GB）后 GPU 峰值 35.48GB / 40GB 预算，余量 ~4.5GB；
  `per-layer` 再往上加（如 256 → 34GB slots）会触及 40GB 上限，保持 208。
- M5g 融合 GEMV 是「近似逐位」路径：单层 fp32 累加顺序不同 → 42 层 logits 最大差 ~1.0、
  KL ~1e-3 量级，贪心 token 与参考一致（6/6 位置）；需严格逐位时设 `use_fused_gemv=False`。
- 稳态 172.6ms/步构成（估）：MoE 专家块图执行 ~70–90ms + attention/KDA(35 层)/MLA(7 层) ~40–50ms
  + 每层 gate/topk 同步与调度 + host 等待 pinned miss 读；继续提速方向见 `docs/M5_NOTES.md` §10。
