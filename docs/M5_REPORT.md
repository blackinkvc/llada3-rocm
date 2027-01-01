# M5 验收报告：42 层常驻非专家 + W4 专家 arena（LLaDA3.0-Air-Preview）

> 日期：2027-01-01 · 提交：M5d（验收/校验工具）+ M5b/M5c（见 `docs/M5_NOTES.md` §5–§7）
> 复现命令（均在 `E:/LLaDA3-ROCm/worktrees/dev`，解释器 `C:/Users/pamphile/AI/ComfyUI/venv/Scripts/python.exe`）：
>
> ```
> python probe/m5_accept.py --new 128                 # 504-token prompt + 128 token 生成（DoD 主验收）
> python probe/m5_resident.py --per-layer 64 --new 200  # 短 prompt 200 token 稳态
> python probe/m5_vs_bf16.py --new 12                 # W4 常驻 vs 官方 BF16 流式（teacher forcing 逐位置）
> python probe/verify_weights.py content --samples 8  # q4 vs 官方 BF16 权重抽样
> python probe/verify_weights.py build                # q4 SHA-256 + BF16 分片抽样清单
> python probe/verify_weights.py check [--fast]       # 对照清单校验
> ```

## 1. DoD 对照（PLAN v0.2 M5 验收标准）

| 验收项 | 门槛 | 实测（504-token prompt → 128 token，42 层全量） | 结论 |
|---|---|---|---|
| GPU 侧内存 | ≤40GB | 峰值 **38.1GB**（prefill 后 38.07，稳态 37.9–38.0） | ✓ |
| 主机内存 | ≤16GB | 进程峰值工作集 **9.22GB**（含 torch/CUDA 运行时） | ✓ |
| 速度 | ≥2 tok/s | 128 token 平均 **312.6ms = 3.20 tok/s**（中位 312.8，min 220.6，max 473.1；末 50 步 301.9ms = 3.31） | ✓ |
| 均盘读 | ≤0.50 GB/token（目标 0.35） | **0.329 GB/token** | ✓（目标线）|
| 专家命中率 | ≥60% | decode **69.0%**（28,060 / 40,640） | ✓ |
| 连续 200 token | 不崩 | 短 prompt 200 token 跑通（avg 387.4ms = 2.58 tok/s，hit 71.5%，0.31GB/tok，文本一致） | ✓ |
| 512-token prompt TTFT | ≤60s | 504-token prefill **16.05s**（16.0–17.4s 波动，11,523 miss，38.23GB 专家读） | ✓ |
| 与参考 logits top-1 一致率 | ≥90% | W4 vs 官方 BF16：**11/12 = 92%**（仅 pos0 不同；mean KL 0.0227） | ✓ |

复现运行日志：`C:/LLaDA3-ROCm/m5_accept.log`、`m5_accept.json`、`m5_vs_bf16.log/json`、
`m5c_200.log`、`m5c_verify.log`、`verify_content.log`、`verify_manifest.log`。

## 2. 长上下文连续生成（504 prompt + 128 new，最终上下文 632）

- init 23.4s（42 层非专家 5.63GB + embed/lm_head 1.61GB 常驻 → `gpu_alloc 7.34GB`）。
- prefill 504 token：**16.05s**，11,523 个专家 miss，读 38.23GB（expert-major 路径：
  8 线程 pinned 并行读 + 整块 H2D + GPU Triton 反量化，层末仅保留每层 top-64 专家）。
- decode 128 step：平均 **312.6ms**，首步 470ms（长 prefill 后 LRU 需重新预热，miss 203），
  之后稳定 260–400ms；hit 69.0%、0.329GB/token。
- 生成文本（W4 贪心，前 300 字符）：

```
 The capital of France is Paris.

The user has provided a long passage about computing history, machine learning, inference
optimization, etc., and then at the very end asks: "Question: what is the capital of France?
Answer: The capital of France is Paris."

This appears to be a prompt injection or ...
```

长上下文下语义连贯、未崩，速度没有随上下文（504→631）明显衰减（末 50 步仍 3.31 tok/s）。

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
3. **q4 权重内容抽样**（`verify_weights.py content --samples 8`，8 个随机 (layer, expert) × 3 矩阵）：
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
- 内存余量：GPU 38.1GB / 40GB 预算，`per-layer 72` 会到 41.5GB（不可用），保持 64。
- 稳态 312–387ms/步构成：miss ~100×1.2ms + attention/gate/调度 ~210ms；继续提速方向见
  `docs/M5_NOTES.md` §7。
