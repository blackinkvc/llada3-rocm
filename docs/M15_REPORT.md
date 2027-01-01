# M15：AR decode 性能优化（一）— KDA 35 层 CUDA Graph 集成

> 日期：2027-01-01
> 环境：Windows + ROCm（Radeon 8060S / gfx1151，64GB 统一内存，GPU 池 ~47GB），Python `C:\Users\pamphile\AI\ComfyUI\venv`
> 相关文件：`src/llada3_rocm/stream_model.py`、`probe/m15_profile.py`、`probe/m15_kda_profile.py`、
> `probe/m15_kda_graph_proto.py`、`probe/m15_equiv.py`、`probe/m15_torch_profile.py`

## 1. 做了什么

把 35 个 KDA 层（`attention_layer_type != "attention"`）的单 token decode
（`hidden_states [1,1,2560]` bf16，`use_cache=True`）各自捕获成一张 CUDA Graph，
在 `StreamingLLaDA3.__init__` 末尾（`_patch_moe_blocks` 之后）一次性建好：

- `_make_kda_graph_state(li)`：为每层建静态缓冲 `rec [1,32,128,128] fp32`（KDA 递推状态）、
  3 个 `convs [1,dim,W] bf16`（q/k/v 短卷积状态，dim 分别取 `q_proj.out_features` / `v_proj.out_features`）、
  `x [1,1,2560] bf16` 输入、`out` 输出。
- `_capture_kda_graph(li, st)`：构造只含该层的临时 `TrackedCache`（`DynamicLayer.keys=st.rec`、
  `.values=st.convs`），侧流 warmup 2 次后在捕获流上 `torch.cuda.graph(g)` 捕获原 `attn.forward`；
  捕获后记录 **graph 写入的新状态张量引用** `rec_out = cache.layers[li].keys`、
  `conv_out = tuple(cache.layers[li].values)`（fla `fused_recurrent_kda` 传
  `inplace_final_state=False`，**每次返回新张量而非原地写回**；`causal_conv1d_update` 则原地改 cache）。
- `_install_kda_graph_forward(li, st)`：替换 `layers[li].attention.forward`。仅当
  `no_grad`、单 token（B=1,T=1）、bf16、cuda、cache 层 keys/values 形状与 dtype 与静态缓冲一致时走图：
  `rec_in.copy_(keys); conv_in.copy_(v); x.copy_(hidden_states); graph.replay();
  keys.copy_(rec_out); v.copy_(conv_out[c]); return out, None, past_key_value`；
  其他情况（prefill / 多 token / 非 bf16 / 恢复的快照 dtype 不同）回退原 `attn.forward`。
- `_build_kda_layer_graphs()`：返回捕获张数，耗时记 `self.kda_graph_seconds`（实测 **1.8–2.1s**，35 张）；
  环境变量 `LLADA3_NO_KDA_GRAPH=1` 可整体关闭；
  条件：`use_kda_layer_graph and device.type=="cuda" and resident_layers` 且该层 `q_proj.weight` 在 cuda 上。

## 2. 两个关键坑（都已修复并回归）

1. **replay 后状态没更新**：首版只在捕获后回写 `keys.copy_(rec_in)`，但 fla 的公共
   `fused_recurrent_kda` 返回新张量并把它赋给 `cache.layers[li].keys`，图里的 `rec_in` 从未被写；
   结果等价性测试 ON 输出乱码（`TOKENS1 [13,198,32,13,220,...]`，`key maxdiff=1.06e-1`）。
   → 改为捕获时保存 `rec_out/conv_out` 引用，replay 后从它们 `copy_` 回真实 cache。
2. **warmup 污染捕获输入**：warmup 两次后 `cache.layers[li].keys` 已被 fla 换成 warmup 的临时输出张量；
   直接捕获会让图读取「warmup 的旧输出」而不是每次 replay 前 `rec_in.copy_(keys)` 刷新的静态输入缓冲。
   → 捕获前把 `cache.layers[li].keys/values` 重新指向 `st.rec / st.convs`（并恢复缓冲内容），再 `graph.capture`。

## 3. 等价性验证

`probe/m15_equiv.py`：42 层贪心 12 token，并在第 6 个 token 后
`snapshot_cache` → `restore_cache` 换成全新张量的 cache 继续 6 token（验证缓存换绑与回写）：

| | graph OFF (`LLADA3_NO_KDA_GRAPH=1`) | graph ON（默认） |
|---|---|---|
| `kda_graphs` / capture | 0 / 0.00s | **35 / 1.82–1.99s** |
| `TOKENS1` | `[13, 198, 32, 3782, 42669, 198, 33, 5402, 6778, 198, 34, 5187]` | **完全一致** |
| `TOKENS2`（恢复后） | `[264, 5248, 198, 35, 3516, 354]` | **完全一致** |
| `LAST_LOGIT_MAX` / `ARGMAX` | 24.125 / 2211 | **24.125 / 2211** |

全套回归：`pytest -q tests` → **73 passed**（207s）。

## 4. 性能

### 4.1 单步剖析（`probe/m15_profile.py`，42 层，per_layer=208，12 步预热后 6 步平均）

| 项 | 基线（eager KDA） | KDA graph 后 |
|---|---|---|
| 总/步 | 215.4 ms（4.64 tok/s，该轮 50.5 miss/步） | **attn 68.55 → 47.71 ms**；`miss_host` 占 57.2ms（50.7 miss/步，盘读等候） |
| attn_kda | 60.95 ms（1.74 ms/层） | **41.16 ms（1.18 ms/层）** |
| attn_mla | 7.60 ms | 6.55 ms |
| expert_graph | 29.60 ms | 24.71 ms |
| gate / shared | 3.62 / 4.16 ms | 2.85 / 3.89 ms |
| logits | ~4 ms | 3.97 ms |

（eager 的高 miss 轮与 graph 轮的 miss 数不一致，故总时长不能直接横比；见下节端到端。）

### 4.2 端到端（同脚本、同参数、同 greedy 路径）

| 场景 | M5g 基线 | M15（KDA 图） | M15c（+splits=4，默认） |
|---|---|---|---|
| 短 prompt 200 token（`probe/m5_resident.py --per-layer 208 --new 200`） | 5.43 tok/s（184.3 ms/步） | 6.28 tok/s（159.2 ms/步） | **6.43 tok/s**（155.5 ms/步，+18% vs 基线） |
| 504-token prefill + 128 decode（`probe/m5_accept.py --new 128`） | 5.79 tok/s（172.6 ms/步） | 7.55 tok/s（132.5 ms/步） | **7.71 tok/s**（129.8 ms/步，last50 **8.08 tok/s**，+33% vs 基线） |

504+128 验收各项：TTFT **13.63s**、hit **92.7%**、**0.078 GB/token**、GPU 峰值 **38.2GB**（图池约 +2.7GB，≤40GB）、
主机峰值 9.39GB，7 项 DoD **全部 PASS**。

### 4.3 追加实验（M15b / M15c）

- **M15b：命中专家计算与 miss 盘读重叠**（`_run_expert_graph_sub`：按专家数拆分的子图，hit 先跑、miss 到齐再补跑，
  结果按路由顺序拼回；`LLADA3_MISS_OVERLAP=1` 开启，默认关）。逐 token 等价性完全一致，但实测 150 token
  **5.83 vs 5.97 tok/s（略慢）**：子图拆分多出一次 graph replay（约 +10 个 node 的 launch 间隙）+ cat/index 合并 kernel，
  抵消了被掩盖的 ~0.2–0.45ms hit 重放时间；且 25 个 miss 层中 `_decode_load_misses_packed` 等待仍平均 1.8ms，
  命中重放只覆盖其中小部分。**结论：默认关闭，仅保留 opt-in 开关**（子图按需懒捕获，全量预捕获时 40 层 ×14 张 = 560 张，1.0s）。
- **M15c：`_dec_splits` 读盘并行度**（`_decode_submit_misses` 把每条 3.3MB 专家记录切成 N 段交给 8 线程并行 pread）。
  相同 miss 序列的对照（`probe/m15c_splits_bench.py`，24 步冷 arena，2922 miss）：splits 2 → **208.7ms**、4 → **145.0ms**、
  6 → 152.4ms、8 → 149.3ms；稳态 150 token A/B（`m5_resident`）：splits 2 → 5.96、3 → 6.18、**4 → 6.21 tok/s**。
  → 默认 `_dec_splits=4`（`LLADA3_DEC_SPLITS` 可覆盖）；读取线程数 8 vs 16 无差别（6.21 vs 6.16 tok/s），保持 8（`LLADA3_READ_WORKERS` 可覆盖）。
  单步剖析（50.7 miss/步）：miss_host 57.18→51.58ms，expert_graph 24.71→23.42ms，总 169.0→164.0ms。

### 4.4 其它试过的方向（未采纳）

- bf16 GEMV 合并（q/k/v 拼成一个 12288×2560 GEMV）：实测 3×4096 与 concat 12288 都是 ~300µs（DRAM 带宽 ~206GB/s 已打满），无收益。
- 说明：本机 ROCm 上 `_run_expert_graph_sub`/`_run_expert_graph` 内小张量 `copy_`（pageable H2D）会同步当前 stream，
  每次 replay 宿主阻塞 ~0.14–0.3ms，这是 host 开销的一部分。

## 5. 已评估/否决的方向

- **重写 W4 GEMV 内核**（行分块 v2）：不如原 `gpu_w4_gemv` 且输出 nan → 放弃；原内核 8 专家 gate/up/down
  约 107/102/130 µs，已与 expert_graph 24.7ms/40 层相符，非当前首要瓶颈。
- **`_dec_splits` 调优**：读写微基准 n≥2 时 splits=2 已近最优（n=1 用 4 更好但量小）→ 不改。
- **增大 arena 到 256 槽/层**：init 即占 44.04GB 后崩溃（OOM）→ 208 已是该机实际上限（208 槽峰值 38.2GB）。

## 6. 剩余瓶颈与下一步候选（132.5ms/步 @ 504+128 场景）

| 项 | 量级 | 候选优化 |
|---|---|---|
| KDA attn（35 层图内） | 41.2 ms | 每层 ~1.18ms 仍是最大项：融合/减少图内小 kernel（7 GEMV + 3 conv + KDA recurrent + o_norm） |
| MoE host 调度/同步空洞（moe_rest） | ~28 ms | 每层 `topk_idx.cpu().numpy()` D2H 同步 + Python 查找/加权求和等；减少 host 往返、把加权求和/共享专家入图 |
| 盘读 miss 等待（miss_host） | ~26 ms（accept，~23 miss/步）；短 prompt 57ms（~50 miss/步） | 命中专家计算与 miss 盘读重叠（拆分 hit/miss 两次 replay 或 miss 单独路径）、更大 arena（受限）、更准 LRU/预取 |
| expert_graph | 24.7 ms | 与 miss 盘读重叠时利用率可提高 |
| MLA（7 层） | 6.5 ms | 类似 KDA 的整层图（需处理 KV cache 长度动态） |
| lm_head/logits | ~4 ms | 采样/argmax 融合 |

## 7. 使用

```bash
# 默认开启（无额外操作）；关闭对照：
LLADA3_NO_KDA_GRAPH=1 python probe/m7_serve.py --port 18080 --engine ar --thinking on --history-nudge
```

显存：KDA 图捕获占用约 +2.7GB（实测 504+128 峰值 38.2GB），启动耗时 +~2s（35 张图捕获）。
