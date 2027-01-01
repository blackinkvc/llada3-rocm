# M5 进展笔记：常驻非专家 + 每层配额专家 arena + W4 g32 单步

> 状态：M5a 完成并实测 42 层 200 token 连续生成（W4 g32 专家 + BF16 非专家常驻 GPU）。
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
| 速度 | ≥2 tok/s | 稳态 1.7–2.1 tok/s（受后台 CPU 负载 70% 影响波动，min 274ms=3.6 tok/s） △ 接近 |
| 均盘读 | ≤0.50GB/token（目标 0.35） | **0.31 GB/token** ✓ |
| 命中率 | ≥60% | **71.6%** ✓ |
| 连续 200 token | 不崩 | ✓（rc=0） |
| 512-token prompt TTFT | ≤60s | 未测（按 200 token 唯一专家 ~230/层推算约 20k miss×2.7ms≈54s + 计算，预计 60–90s，待专门优化 prefill） |

## 4. 下一步（M5 余项 / M6）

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
