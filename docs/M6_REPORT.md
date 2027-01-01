# M6 Report — Self-Speculative Decoding（自投机解码）

> 日期：2027-01-01 · 分支 `dev` · 状态：**完成**（tpf 2.12 ≥ 2.0；贪心输出与 AR 逐 token 48/48 一致；稳态 5.83 tok/s）
> 相关文件：`src/llada3_rocm/selfspec.py`（新）、`src/llada3_rocm/stream_model.py`（M6 融合 spec MoE + `prune` 参数）、
> `probe/m6_generate.py`、`probe/m6_profile.py`、`probe/m6_verify_small.py`、`probe/m6_preview_inv.py`、
> `tests/test_m6_selfspec.py`。日志在 `C:/LLaDA3-ROCm/m6_*.log`。

## 1. 设计（对齐 SGLang 参考 `asahi/llada3_moe` 的 BD 起草 + 因果验证）

每轮投机解码 = 一次**双向预览（draft）** + 一次**因果验证（verify）** + 提交 `1 + a` 个 token 的 cache 状态：

1. **Preview（起草，只读，不改 cache）**  
   输入 `[pending, MASK×(W−1)]`（`mask_token_id=156894`），位置 `cache.seen .. cache.seen+W−1`：
   - **KDA 层（35 层）**：short conv 变成块内双向 conv —— 左侧 4 tap（含当前，历史来自 conv state `[B,D,4]` 的 `[:, :, 1:]` 转置）+ 右侧 3 tap（权重 `attention.{q,k,v}_conv1d_right.weight`，kernel 3，尾部补零）；`silu(left+right)` 后舍入 bf16。q/k l2norm 在 **fp32** 做（`rsqrt(sum+1e-6)`，q 乘 `128^-0.5`）。decay/beta：`no_kda_lora` 时 `a=f_proj(x)`；`af = a + dt_bias`；`rate=exp(A_log)`；`kda_safe_gate/lower_bound` 分支 `g = −5.0 * sigmoid(rate*af)`；`decay=exp(g)`；`beta=sigmoid(b_proj(x))`。两路扫描：
     - 正向（读后更新）：从已提交 prefix 状态 `S` 出发；
     - 反向（读先于更新）：从零状态出发；
     - 两路 fp32 输出相加 → bf16，再过 `o_norm(o, gate)`（`FusedRMSNormGated`，gate 来自 `g_proj(x)`）与 `o_proj`。
   - **MLA 层（7 层：5,11,17,23,29,35,41）**：块内 query 可 attend 到全部 prefix KV + 块内全部 KV（无因果 mask，块内双向）。
   - 取位置 `1..W−1` 的 logits 作为提案分布 `Q` 并取 draft token。
2. **Verify（因果验证，同时记录快照）**  
   输入 `[pending, d1..d_{W−1}]`（W 个 token）做正常因果前向：
   - KDA：因果 conv（`F.conv1d` 等价实现）+ 正向 delta-rule 扫描，每步记录 `S` 快照（`[T,B,H,K,V]` fp32）及 q/k/v conv 状态快照（`(q,k,v)` 各 `[T,B,D,4]`）；q/k l2norm 走与 `fla_shim` 一致的 bf16 round-trip 路径；
   - MLA：因果 mask（`kpos > qpos`），返回块内 `ks/vs`。
   - 输出全部 W 个位置的 logits（logits 取 `rt.logits(vh)`，lm_head 只算一次）。
3. **接受 / 纠正**（`accept_verify`）：
   - 贪心：draft 与 verify 的 `argmax` 从第 1 位起逐个比较，接受最长匹配前缀 `a`，首个不匹配位置取 verify 的 argmax 作为纠正 token；全接受则额外取末位 argmax 作 bonus；输出 `a+1` 个 token。
   - 采样（`greedy=False`）：精确投机拒绝采样 —— 草稿以 `u < min(1, P(d)/Q(d))` 接受；首个拒绝处从 `(P−Q)+` 归一化重采样；全接受则 bonus 从 `P[W−1]` 采样。
4. **提交 cache**（`commit_verify(cache, state, k=1+a)`）：MLA `cat` 前 k 个 `ks/vs`；KDA 取 `rec_snaps[k−1]` 与 `conv_snaps` 的第 k−1 项；`cache.seen += k`。`pending = seq[-1]`。
5. **融合 spec MoE（`stream_model._spec_moe_layer`，只对 `_spec_pass=True` 的投机 pass 生效）**  
   小块（`n_tok ≤ 32`）走一条新的 MoE 路径：gate 路由后立刻用 8 线程 pinned 异步读缺失专家；命中对 `(token, k)` 先用 3 次 `gpu_w4_gemv`（gate/up/down，直接从 arena 槽位 packed 记录读）计算，与磁盘读重叠；miss 读完后 `_spec_load_finish`（`arena.alloc(protect=本次 uniq 集合)` + pinned→slot 非阻塞拷贝）再对 miss 对做同样 3 次 GEMV；最后按 `topk_weight` 加权求和（bf16）。pinned 索引缓冲按 hit/miss 两相位隔离（`h`/`m`），避免异步 H2D 源被下一相位覆写；`wbufs[n]` 复用按 pair 数缓存的 GPU 工作缓冲。普通 prefill / AR 仍走 M5 的位一致路径（`_prefill_moe_layer` / graph），互不影响。
6. **草稿 MoE 限专家（可选 `cap`）**：`_capped_moe` 按块内 sigmoid 分数总和取 top-cap 专家后在其内部按 `scores+expert_bias` 选 top-8，走 `_prefill_moe_layer(..., prune=False)`（**prune=False 修复了早期版本每轮清空 arena 其余专家的 bug**）。实测 cap=16 仍会因专家集合轮换降低 arena 命中率，默认关闭。

## 2. 正确性验证

| 检查 | 结果 |
|---|---|
| 6 层小模型 `m6_verify_small.py`：preview(w=1) vs AR 单步 | top-1 相同；差异仅来自 fp32 l2norm vs bf16 round-trip 的 ulp 级 |
| 同上：verify(W=16) vs 逐步 AR | top-1 14/15；commit k=6 后 KDA/MLA cache 与 AR 逐步前向一致（`kda_maxdiff=0.0625`、`mla_maxdiff=0.30`），后续 next-step top-1 相同 |
| `m6_preview_inv.py`：preview(W=2) 末位 vs 同输入因果 verify 末位 | top-1 相同（同为 58383，maxdiff 0.766，fp32 双向/因果路径差异量级） |
| 融合 spec MoE vs eager（6 层临时对拍） | prefill(n=7) maxdiff 0.0703、argmax 同；block(n=16) maxdiff 0.09375、top-1 16/16 同（bf16 累加顺序差） |
| **42 层贪心 self-spec vs AR 贪心（预热后）** | **48/48 token 完全一致**（`m6_warm_cmp_w8.log`，`first_diff=None`）；不同 width/cap/融合配置的 48-token 序列也相同 |
| 采样拒绝采样分布（单测 4000 次） | 首个输出 token 分布 = 目标 `P`（atol 0.03）；接受概率 = `Σ min(P,Q)`；全接受时 bonus 服从 `P[W−1]`（atol 0.04） |
| 42 层采样模式（`--sample --temp 1.0 --seed 0 --width 8`，32 token） | 正常跑完：3.38 tok/s（temp=1 分布更平，mean_a=1.67、tpf=1.33，符合预期）；无 device/数值报错 |

## 3. 性能实测（42 层全量，prompt "The capital of France is"，per_layer=208 packed arena）

### 3.1 最佳配置（width=8, cap=None, 预热 2 轮不计时）

```
python probe/m6_generate.py --new 48 --width 8 --warmup 2 --ar 48 --ar-warm 8
```

- **self-spec：48 token / 8.23s = 5.83 tok/s**
  - 12 轮 / 24 passes；`mean_a=3.25`、**`tpf=2.12`**（≥ 2.0 达标）
  - accepts = `[3, 4, 4, 3, 1, 1, 4, 6, 6, 1, 2, 4]`
  - preview 合计 4.0s（~333ms/轮），verify 合计 4.3s（~358ms/轮）
  - 命中率 **93.31%**，读盘 7.04GB（12 轮），GPU 峰值 **36.39GB**
- **AR 同轮对照（`--ar 48 --ar-warm 8`）**：48 token / 11.11s = **4.32 tok/s**（avg 226.9ms，min 120.2ms，hit 76.17%，读盘 22.98GB）  
  （M5g 已验收的 200-token 稳态 AR：短 prompt **5.43 tok/s** / 504+128 **5.79 tok/s**，自投机 5.83 略高于其 ~7%。）
- 冷启动/不预热时（`m6_fused48c.log`）：48 token 30.31s = 1.58 tok/s —— 首轮 verify 约 15.9s（冷 miss + Triton/图 JIT 一次性开销），所以干净测速需 `--warmup`。

### 3.2 配置扫描（预热 2 轮，48 token，均 cap=None 除注明）

| width | cap | tok/s | rounds | mean_a | tpf | hit | 备注 |
|---|---|---|---|---|---|---|---|
| **8** | **None** | **5.83** | 12 | **3.25** | **2.12** | **0.933** | 最佳 |
| 6 | None | 4.84 | 12 | 3.25 | 2.12 | 0.833 | 与 w8 总生成一样快，但轮数不少、读盘多（14.6GB） |
| 4 | None | 4.55 | 15 | 2.40 | 1.70 | 0.828 | 单轮便宜但接受少 |
| 12 | None | 3.96 | 12 | 3.25 | 2.12 | 0.868 | verify 变重 |
| 10 | None | 3.92 | 13 | 2.92 | 1.96 | 0.866 | |
| 8 | 16 | 4.13 | 12 | 3.25 | 2.12 | 0.814 | cap 改变每轮专家集合，arena 命中降、更慢（`prune=False` 修复后仍如此） |

### 3.3 瓶颈剖析（`probe/m6_profile.py`，逐层 cuda event + MoE 分桶）

- 稳态单轮（w8）约 0.7s：preview 33–45% + verify 40–50%。
- 逐层分解（it2，带事件开销，it2 preview 451ms / verify 537ms）：attention GPU 仅 ~61ms（KDA 58 / MLA 3–5），**MoE GPU ~359–412ms（其中等盘 `wait` ~178–193ms / 约 200 miss）**；MoE 纯 Python/CPU 开销（d2h 路由同步、numpy unique、pinned 提交）~0.14s/轮。
- 主要瓶颈：① verify/preview 每次 MoE 要算 8×8=64 个 `(token, expert)` pair，而 AR 单步只要 8 个；② 每轮 ~0.58GB miss 盘读等待；③ KDA verify 逐位置 Python 扫描 + 快照 clone；④ 首轮 JIT/冷启动。

## 4. 测试

`tests/test_m6_selfspec.py`（8 项，全过）+ M5/quant 回归（`16 passed`）：
- 纯 torch 单测：贪心接受（匹配/不匹配/全接受）、采样拒绝采样分布一致性、`draft_from_preview`、`_kda_run` 正/反向/record 语义（beta=0 解析对照）、conv 快照与逐前缀状态一致性、`commit_verify` 的 MLA cat / KDA snap 推进；
- GPU 集成（3 层切片）：spec 融合 MoE vs 非融合（maxdiff ≤0.25、argmax 一致）；`self_spec_generate` 贪心与定种子采样可复现、stats 自洽。
- 回归命令：`pytest tests/test_m6_selfspec.py tests/test_m5_resident.py tests/test_quant.py -q`（16 passed）。

## 5. 验收对照（PLAN M6）

| 项 | 门槛 | 实测 |
|---|---|---|
| tpf | ≥ 2.0 | **2.12**（w8 warm） |
| 与 AR 分布一致 | 一致 | 贪心 **48/48 token 完全一致**；采样拒绝采样在单测中精确还原目标分布 |
| 速度 | — | 稳态 **5.83 tok/s**（同轮对照 AR 4.32，M5g 稳态 AR 5.43–5.79） |
| 显存 | ≤ 40GB | 峰值 36.39GB |

## 6. 试用命令

```bash
cd E:\LLaDA3-ROCm\worktrees\dev
C:\Users\pamphile\AI\ComfyUI\venv\Scripts\python.exe probe/m6_generate.py --new 48 --width 8 --warmup 2
# 采样：
C:\Users\pamphile\AI\ComfyUI\venv\Scripts\python.exe probe/m6_generate.py --new 32 --width 8 --warmup 2 --sample --temp 1.0 --seed 0
# 与 AR 对照：
C:\Users\pamphile\AI\ComfyUI\venv\Scripts\python.exe probe/m6_generate.py --new 48 --width 8 --warmup 2 --ar 48 --ar-warm 8
```

## 7. 已知限制与后续优化方向

- **净收益目前 ~7%**（5.83 vs M5g AR 稳态 5.43–5.79）：一次投机 pass 成本 ≈ 2× AR 单步（MoE pair 数 8×、KDA 扫描更重），tpf 2.12 只能打平；要拉开差距需把 pass 成本压到 ~1.3× AR 单步或把 tpf 提到 3+。
- 候选优化：① MoE 按专家分组（多 token 共享同一专家权重、减少 64 pair 的重复读权重，~30% 理论节省）；② KDA verify 用 fla 原生 `fused_recurrent_kda` 内核或减少每步快照 clone/预分配；③ 增大 per-layer arena（如 256 槽，+6.4GB）压低 `wait`（当前 ~0.15–0.2s/轮）；④ 自适应 width / 树形投机；⑤ 预热/图捕获摊薄首轮 15.9s 冷启动（probe 已带 `--warmup` 口径）。
- 采样模式在 temp=1 下 tpf 仅 1.33（分布更平，接受率天然低）；低温/贪心更有利，后续可做 temperature-aware 宽度自适应。
- `cap` 草稿限专家在 208 槽 arena 上降低命中率与速度，默认关闭（保留为实验开关）。
