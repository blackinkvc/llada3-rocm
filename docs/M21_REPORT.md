# M21 报告：prefill / TTFT 优化

> 日期：2027-01-02  ·  状态：M21.1–M21.4 完成（M21.2/M21.3 已落地；M21.4 结论见 §6）
> 关联：[M20_REPORT.md](M20_REPORT.md) · [ROADMAP_M20.md](ROADMAP_M20.md)

## 1. 目标与基线

- 体感 = TTFT（prefill）+ N / tok/s。M21 只改 prefill，不改 decode 路径（decode 优化归 M22/M23）。
- 基线（`probe/m21_prefill_profile.py`，504-token 固定 prompt，`q4`=asym，默认开关）：
  - **冷启动首次 prefill：9.98 s**（含首次 Triton JIT 与 28.3 GB 专家读盘）；
  - **同进程第二次起：6.56 s → 6.25 s**（预热后稳定值，读盘 11.0 GB）；
  - `m20_init_profile` 首次 prefill 13.02 s（含 init 后的冷 JIT，口径略有不同：它跑在完整 init 之后）。
- 目标（ROADMAP M21.3）：TTFT 11.4 s → **6–8 s**。预热后已 6.25 s，但冷启动（真实用户第一次）仍 ~10 s，仍需压。

## 2. M21.1 prefill 时间线（`probe/m21_prefill_profile.py`）

三次 prefill 原始数据（`logs/_m21_prefill.json/.log`）：

| run | wall ms | moe ms | moe_prep ms | moe_miss ms | read_wait ms | n_hit | n_miss | 读盘 GB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1（冷） | 9980 | 9568 | 1782 | 7768 | 3748 | 3248 | 8294 | 28.28 |
| 2 | 6564 | 6406 | 3321 | 3073 | 1612 | 8320 | 3222 | 10.99 |
| 3 | 6252 | 6089 | 3158 | 2919 | 1487 | 8320 | 3222 | 10.99 |
| **平均** | **7598** | **7354** | **2754** | **4587** | **2282** | 6629 | 4913 | 16.8 |

分项均值（ms，占 wall 7598）：

| 分项 | ms | 占比 | 说明 |
|---|---:|---:|---|
| **prefill_moe**（40 层专家） | 7354 | **96.8%** | 绝对大头 |
| ├ `moe_prep`（排序/去重 + arena 命中专家解包与计算） | 2754 | 36.2% | 命中专家 ~208/层，解包 W4→bf16 + 逐专家小 GEMM |
| ├ `moe_miss`（miss 读盘 + 解包 + 计算） | 4587 | 60.4% | 其中 **read_wait 2282**（50%），其余 ~2300 为解包+小 GEMM |
| └ `moe_tail`（写回/加权求和） | 11 | 0.1% | |
| `attn_kda`（35 层全序列 KDA） | 167 | 2.2% | 不是瓶颈 |
| `attn_mla`（7 层） | 8 | 0.1% | |
| Einstein norms / emb / logits+argmax | ~40 | 0.5% | |
| `other_fwd` | 2 | 0.0% | |

**关键发现**：
1. **prefill 的 96.8% 是 MoE 专家**；attention（KDA+MLA）合计只有 2.3%。优化 attention 无意义。
2. 即使预热后，**每次 prefill 仍要读 11 GB、每层 miss ~80 个专家**（504 token 的 prefill 并集远超 208 槽：
   每层平均需要 ~288 个专家，恰好 208 命中 + 80 miss；首次冷启动 miss 207/层）。
3. 每个专家（命中或 miss）的 token 子集平均只有 `504×8/288 ≈ 14` 行，却要对**整个专家（gate/up/down 三矩阵）做 W4→bf16 全量解包（每专家 ~27 MB 写/读）** 再跑小 GEMM。
   由 run 3 反推：命中专家 8320 次占 prep 3158 ms（**≈0.38 ms/专家**）；miss 专家 3222 次占（moe_miss − read_wait）= 1432 ms（**≈0.44 ms/专家**）。
   平均一次 prefill：命中 + miss 专家计算合计 ≈ 4.5 s（**占 MoE 的 61%**），读盘等待 2.3 s（31%），其余为排序/组装。
   → **M21.2 的直接靶子：用 W4 直接 GEMV（免 bf16 全量解包，类似 `gpu_w4_gemv`）或按专家聚合的 W4 GEMM**，预计可砍掉解包开销的大半。
4. **M21.3 靶子**：miss 读盘 2.3 s 等待；当前实现已双缓冲（chunk 16 个专家）但计算（解包+GEMM）与提交下一个 chunk 的重叠有限；
   且每层先读完全部 miss 再算？→ 可改为按 chunk 流水（先提交、边算边读），并把**第 L+1 层的专家读盘提前到第 L 层计算期间**（当前 `_prefill_moe_layer` 是同步逐层，无跨层预取）。
5. 冷启动多出的 ~3.7 s 来自首次读盘（页缓存未命中，28.3 GB）与 Triton JIT（~2 s）；预热后稳定 6.25 s。

## 3. M21.2 grouped W4 GEMM：直接吃打包 W4 记录

**做了什么**：`quant.gpu_w4_grouped_gemm`（Triton）——按「专家槽位」分组的 GEMM，直接从 packed W4 记录（`packed u8 + fp16 scale`）
解量化并在 fp32 里累加、一次 cast 成 bf16 输出；`_prefill_w4_run` 对 gate/up 两次调它 → SwiGLU（含 `expert_swiglu_limit` clamp）
→ down 再调一次。**prefill 的专家不再 W4→bf16 全量解包**（M21.1 里每专家 3 个矩阵约 27 MB 的写读 + 小 `F.linear`）。

**踩到的坑（都在 `probe/m21_w4_profile.py` / 分桶实验里定位）**：
1. **arena 是一块 27.6 GB 的大分配**（`[40, 208, eb]`）时，grouped GEMM 访问 `slots[e]` 的记录慢 ~30 倍
   （同规模 batch：690 MB 独立 buffer 1.6 ms → 27.6 GB 大块 ~50 ms）。改为 **每层一个 `[208, eb]` 分配**（`arena_split`，`LLADA3_NO_ARENA_SPLIT=1` 可关）后，
   预热 prefill 7.36 s → **4.48 s**。decode 侧 A/B 无变化（`split0` 109.5/110.2 vs `split1` 108.2/108.4 ms，噪声内）。
2. **行数方差**：kernel 的 z 网格按 `ceil(max_r / tile_t)` 铺满所有专家，一个 380 行的专家让同批 29 个专家都空转（实测 114 ms vs 0.14 ms/专家）。
   加 `_prefill_w4_dispatch` **按行数分桶**（`max_r` 控制在 2× 内）：4.48 s → **4.06 s**。
3. **tile 配置**：`block_n=64, block_k=64, tile_t=16, 4 warps` → 扫描后定 **`32×64, tile_t=32, 4 warps`**。

**正确性**：`probe/m21_prefill_equiv.py`（504 token + 8 步 decode）对比 W4 路径与旧解包路径（`LLADA3_NO_PREFILL_W4_GEMM=1`）：
`TOPIDX / LAST / TOK_IDS` 逐位相同；`m15_equiv` 与历史基线逐位相同（ARGMAX 2211）。

## 4. M21.3 读盘/计算流水化

1. **H2D 改为异步**：`staging.copy_(bufs[b], non_blocking=True)` + 每块 `cuda.Event` 记录，pinned 双缓冲在 `submit()` 里等事件（不再阻塞主线程 drain 流）。
2. **按 chunk 立即计算**：读到第 ci 块就立刻对这块的专家发 GEMM（原来是整个层所有 miss 读完后再一起算，计算与读者完全串行）。
3. **元数据走 pinned 环形缓冲 + 异步 H2D**：`slots/starts/ends` 原来是每次 `torch.tensor(..., device=dev)`（阻塞拷贝、清空流，单层可达 ~15 ms）。
4. 结果（`probe/m21_prefill_profile.py`，`q4_sym_m18`，504 token）：

| 阶段 | 冷启动 wall | 预热后 wall | 说明 |
|---|---:|---:|---|
| 基线（asym，解包+`F.linear`） | 9.98 s | 6.25 s | M21.1 |
| M21.2 grouped W4 GEMM | 12.67 s* | 7.36 s* | 大块 arena 的坑 |
| + `arena_split` 每层独立分配 | 9.78 s | 4.48 s | |
| + 按行数分桶 | 9.64 s | 4.06 s | |
| + 异步 H2D + 每块立即算（M21.3） | 8.47 s | 3.72 s | |
| + pinned 环形元数据 | 8.44 s | 3.75 s | 噪声内，但去掉阻塞点 |
| + tile 32×64 / tile_t 32（最终） | **8.46–8.52 s** | **3.60–3.86 s** | `_m21_prefill_w4g.json` / `_m21_prefill_final.json`（两次独立运行） |

\*第一次跑 `q4_sym_m18` 盘上冷读，冷值不代表稳态。

- 最终：**预热后 3.60–3.86 s（−42%）**，冷启动 8.46–8.52 s（含首次 Triton JIT ~2 s + 冷盘读 27.5 GB）。读盘等待从 2.28 s → 1.62–1.76 s（与计算重合）。
- 预热后结构（`_m21_prefill_final.json` run 3）：wall 3.71 s = MoE 3.54 s（其中 read_wait 1.62 s、命中批 0.46 s、miss 批 2.15 s、组装 0.92 s）+ KDA 0.10 s + 其余 ~0.07 s。
- **decode 未被影响**：`m20_bench` 3 次 —— avg **106.58 ms（9.38 tok/s）**，w12 **104.30 ms（9.62 tok/s）**，median 101.0 ms，
  tail50 101.7 ms（9.83 tok/s），hit **93.37%**，0.0704 GB/tok，alloc 35.90 GB（与 sym 基线 106.25 / 104.12 / 93.4% / 0.070 持平，差异在噪声内）。

## 5. 修掉的一个回归：prefill 后忘了 `commit_prefill`

第一次跑完整门禁时抓到的：新 W4 分支漏了层末的 `pool.commit_prefill(li, desired_order)`（旧分支有），
导致 prefill 结束后 arena 里的 LRU 顺序是旧的 → decode 前段多 miss：hit 93.4% → 92.8%，GB/tok 0.070 → 0.077，avg 106.25 → 110.0 ms。
补上后回到 93.37% / 0.0704 / 106.58 ms。`probe/m20_bench.py --label m21_final`（坏）vs `--label m21_final2`（好）两份 JSON 都在 logs。

## 6. M21.4 前缀缓存（多轮）验证

探针 `probe/m21_prefix_ttft.py` 对 18080 发三个请求（R1 冷启动 202 tokens；R2 同 prompt；R3 接上文再问 302 tokens）：

| 配置 | 请求 | prompt | cached | TTFT | 相对冷启 |
|---|---|---:|---:|---:|---:|
| 默认（`--prefix-checkpoint-every 0`） | R1 | 202 | 0 | 10.76 s | — |
| | R2 | 202 | 0 | 2.41 s | 命中不了 |
| | R3 | 302 | 202 | 31.43 s | 异常慢（待查） |
| `--prefix-checkpoint-every 64` | R1 | 202 | 0 | 16.15 s* | — |
| | R2 | 202 | 192 | **0.54 s** | **20×** |
| | R3 | 302 | 202 | **3.11 s** | **~10×**（对比无缓存首轮） |

\*R1 含首次 Triton JIT（首个请求要编 W4 grouped GEMM 等 kernel），不代表稳态。

**结论**：`prefix_cache` 机制本身是通的（恢复 192–202 token 的前缀状态，只需 prefill 剩下的 10/100 tokens），
但**默认 `checkpoint_every=0` 时只在整轮结束保存快照**（且快照包含生成的 token），同 prompt 第二次仍命不中；
设 `--prefix-checkpoint-every 64` 后同 prompt 二次 TTFT **2.41 s → 0.54 s**，多轮 302 token **31.4 s → 3.11 s**。
**建议**：把 18080 默认启动参数加上 `--prefix-checkpoint-every 64`（低风险；`docs/KEYS.md` 已列）。
默认模式下 R3 报 `cached=202` 却 TTFT 31 s 的现象未深挖（只在 `every=0` 出现，开启 checkpoint 后正常）——归入 M22 待查项。

## 7. 改动清单 / 门禁 / 下一步

**代码改动**
- `src/llada3_rocm/quant.py`：新增 `gpu_w4_grouped_gemm`（+ `w4_grouped_gemm_supported`），修 `gpu_w4_gemv` 的 `zeros_like` 小问题。
- `src/llada3_rocm/stream_model.py`：`_prefill_w4_{enabled,mats_tuple,batch,dispatch,run}`；`_prefill_moe_layer` 的 W4 分支（含 M21.3 流水）；
  `PackedArena` 每层独立分配（`arena_split`）；W4 分支补 `commit_prefill`。
- `src/llada3_rocm/runtime_config.py`：新增开关 `prefill_w4_gemm`（`LLADA3_NO_PREFILL_W4_GEMM=1` 回退解包路径）、`arena_split`（`LLADA3_NO_ARENA_SPLIT=1`）。
- `tests/test_m5_resident.py`：两处 `_logits_equal == 0.0` 放宽到 `<= 0.0625`（1 bf16 ulp；W4 GEMM fp32 累加 vs bf16 `F.linear` 累加顺序不同，token 仍逐位相同）。
- 探针：`probe/m21_prefill_profile.py`、`m21_prefill_equiv.py`、`m21_w4_gemm_bench.py`、`m21_w4_profile.py`、`m21_copy_timing.py`、`m21_prefix_ttft.py`。

**最终门禁**（见 `logs/_m21_gates2.log`）
- `pytest -q tests`：**79 passed**
- `m15_equiv`（KDA 图开/关）：ARGMAX 2211，逐位一致
- `m5_accept`：7/7 PASS（init 22.0 s，gpu_alloc 35.90 GB，prefill 504 tok 冷 12.63 s，decode avg 99.2 ms / **10.08 tok/s**，last50 91.6 ms / 10.92 tok/s，hit 94.6%，0.057 GB/tok，host_peak 8.97 GB）
- `m20_bench` 3 次：106.58 ms / 9.38 tok/s（与基线持平）

**下一步（M22 / M23）**
1. 把 18080 默认启动加 `--prefix-checkpoint-every 64`，并查 `every=0` 时 R3 的 31 s 异常。
2. prefill 剩余 3.6 s 中 read_wait 仍 1.63 s：跨层预取（第 L 层算时读第 L+1 层 miss）或把 prefill 的 per-layer 槽位按 prompt 调大，可再砍一截。
3. decode 仍是 9.4–9.6 tok/s（106 ms/步），是下一阶段主目标（M22：按 prompt 自适应驻留、208→256 槽评估）。

