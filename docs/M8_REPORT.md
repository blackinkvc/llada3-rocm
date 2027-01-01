# M8 报告：多轮前缀状态缓存（Prefix State Cache）

> 日期：2027-01-01 ｜ 代码：`src/llada3_rocm/prefix_cache.py`（新）、`src/llada3_rocm/server.py`（改）、
> `probe/m8_prefix_bench.py`、`tests/test_m8_prefix_cache.py`
> 状态：**完成**（M7 后续项：多轮对话复用已算过的 KDA/MLA 前缀状态，只 prefill 新增 suffix）

## 1. 问题

M7 的 OpenAI 服务每轮请求都从零 prefill 整个对话历史：504-token prompt 约 13s TTFT，多轮对话越聊越慢。
对话模板渲染是严格前缀拼接的（已实测：thinking on/off 下 turn N+1 的 prompt 字符串都以 turn N 的 prompt 开头），
所以只要把某一轮的完整 cache 状态（KDA 递推/卷积状态 + MLA KV）存下来，下一轮就能从该位置继续。

## 2. 实现

**`src/llada3_rocm/prefix_cache.py`**

| 函数/类 | 作用 |
|---|---|
| `snapshot_cache(cache)` | 深拷贝 `TrackedCache` 每层状态（tensor / tuple of tensor / None 递归 clone），记录 `seen` 与字节数 |
| `restore_cache(saved)` | 克隆成新的 `TrackedCache`（每次 restore 都重新 clone，后续 decode/提交不会污染存档）；**关键**：新 `DynamicLayer` 必须设 `is_initialized=True` 与 `dtype/device`，否则官方 `DynamicLayer.update()` 的 lazy-init 会把恢复的 MLA KV 清空（测试时实际踩到） |
| `PrefixCache` | LRU 条目 `{tokens: tuple[int], state, uses}`；`find(prompt_ids)` 在 `prompt_ids[:-1]` 里找**最长且完全相等**的已存 token 前缀（至少 `min_prefix`，末位 token 必须留给 forward 出 logits）；`restore(entry)`；`save(tokens, cache)`（`cache.seen == len(tokens)` 才存；同前缀替换；超 `max_entries` 或 `max_bytes` 淘汰最旧）；`has()`、`clear()`、`info()` |

存档大小（42 层）：KDA 每层递推状态 `[1,32,128,128]` fp32（2.1MB）+ 3 个短卷积状态 `[1,4096,4]` bf16 ≈ **2.2MB/层，35 层约 77MB 固定**；
MLA KV `[1,32,T,192]` / `[1,32,T,128]` bf16 ≈ 20KB/token/层 × 7 层 = **140KB/token**。实测 4 条（T=88/114/137/168）共 **380MB**（全在 GPU）。

**`server.py` 集成**

- `ChatEngine(..., prefix_cache=PrefixCache(...))`：请求开头 `find(prompt_ids)`，命中则 `restore` 并按 `start=命中长度` 预填充 suffix；否则整段 prefill。
- **AR 与 self-spec 两条路径都接入**：AR prefill 完 prompt 后在生成前存一份快照（`prompt` 长度）；self-spec 在 prefill `prompt[:-1]` 后存快照；请求结束再存一份 `prompt + 已输出` 长度的快照（若与已有条目相同则跳过 clone）。
- `usage` 新增 OpenAI 风格 `prompt_tokens_details: {"cached_tokens": N}`（非流式与流式最终 chunk 都有）；`finish` 事件带 `cached_tokens`；`/v1/status` 增加 `prefix_cache`（entries/tokens/字节/hits/misses/saves/evicts/reused_tokens）。
- CLI：`--no-prefix-cache`、`--prefix-entries 4`、`--prefix-min 32`、`--prefix-max-mb 1200`。
- 只在 token id 序列完全相等时复用；命中不依赖采样参数（快照只含 prompt 状态，与后续采样无关）。

## 3. 实测

### 3.1 多轮对话 TTFT（42 层，`probe/m8_prefix_bench.py`，greedy，thinking off，max_new 32）

| 轮次 | prompt tokens | cached tokens | 有缓存 TTFT | 无缓存 TTFT | 有缓存 total | 无缓存 total |
|---|---|---|---|---|---|---|
| turn0（Q1 介绍巴黎） | 37 | 0 | 6.008s ¹ | 1.470s | 12.05s | 6.19s |
| turn1（Q2 人口） | 88 | **68** | **1.443s** | 4.337s | 6.42s | 7.93s |
| turn2（Q3 总结） | 137 | **114** | **1.578s** | 4.521s | 7.98s | 9.88s |

¹ turn0 是本次进程第一次 forward（Triton kernel 首次 JIT），随后无缓存 turn0 已热；两条引擎之后各 3 轮均热，TTFT 对比有效。
prefix cache 汇总：`entries=4, tokens=[88,114,137,168], bytes_mb=380, hits=2, saves=6, evicts=2, reused_tokens=182`。

- **turn1/turn2 TTFT 从 ~4.4s 降到 ~1.5s（约 3×）**；缓存复用 114/137 tokens，只剩 23 个新 token 的 prefill + 首 token decode。
- 回复文本：turn1 前 ~20 token 与冷跑一致，之后措辞分叉（`大巴黎地区（包括郊区）` vs `巴黎都会区`，都通顺）。原因与 M7 §2.1 同源：
  suffix-prefill 与整段 prefill 的 bf16 GEMM tiling/累加顺序不同，logits 有数个 bf16 ulp 差异，接近并列时 argmax 翻转；
  这不是状态错误（6 层数值对照见 §4）。贪心可复现性在“是否命中前缀缓存”两种路径间不保证逐 token 相同。

### 3.2 HTTP 流式冒烟（真实服务 `probe/m7_serve.py --port 18081`，`C:/LLaDA3-ROCm/m8_http_smoke.py`）

- turn1：流式 OK，`usage.prompt_tokens=28, completion_tokens=12, prompt_tokens_details.cached_tokens=0`，回复 `'法国首都巴黎是位于塞纳河畔的浪漫之都，以其'`（max_tokens=12 截断）。
- turn2（带上 turn1 回答与 Q2）：`prompt_tokens=59, cached_tokens=39`，TTFT 4.33s，回复正常。
- `/v1/status.prefix_cache`：`entries=3, tokens=[39,59,70], bytes_mb=254.6, hits=1, misses=1, saves=3, reused_tokens=39`。
- 断言 `cached1==0`、`cached2>0` 均通过。

## 4. 测试

`tests/test_m8_prefix_cache.py`（6 项，全过）：

- 纯 tensor：snapshot/restore 深拷贝隔离（改源 cache / 改恢复出的 cache 均不影响存档；tuple 值保持 tuple）；
- PrefixCache 逻辑：最小长度、`seen` 不匹配、超 `max_tokens` 拒存；`prompt[:-1]` 前缀匹配、`prompt==entry` 不复用、分叉不复用、最长前缀优先、重复保存替换不重复、LRU 淘汰、字节预算淘汰；
- GPU 集成（6 层，含首个 MLA 层 layer 5）：
  - `snapshot(prompt[:5])` → restore → forward 剩余 9 token 与整段 14-token prefill 对比：MLA KV 形状一致，suffix logits `maxdiff 0.359`（bf16 量级，容差 max(0.5, 3%×量程)），**末位 argmax 一致**；再走 `PrefixCache.find/restore` 续 1 token 仍一致；
  - `ChatEngine` 两轮对话：turn2 `cached_tokens ≥ 8`，贪心 4-token 回复与禁用缓存的冷跑**完全相同**；
  - self-spec 引擎同样命中前缀（turn2 `cached_tokens ≥ 8`）。

回归：`pytest tests/test_m8_prefix_cache.py tests/test_m7_server.py tests/test_m6_selfspec.py tests/test_m5_resident.py tests/test_quant.py -q` = **35 passed**。

## 5. 已知限制 / 后续

- **只按完整条目长度复用**：KDA 递推状态无法从长快照“回卷”到中间长度，因此只在“每轮 prompt prefill 后 / 每轮结束时”各存一个快照；对话若在中间被编辑（前缀分叉），只能命中分叉前的某个历史快照。真正任意长度复用需要在关键位置存多个 KDA/conv 检查点（显存约 77MB/个）。
- **快照常驻 GPU**：KDA 固定 77MB/条，MLA 随 token 线性增长；默认 4 条 / 1200MB 预算 LRU 淘汰。要存更多可增大预算，或后续改 pinned/CPU 存储（restore 时 H2D ~3ms/100MB）。
- **数值**：命中前缀缓存时 suffix prefill 的 bf16 舍入与冷跑不同，近并列 token 可能分叉（见 §3.1）；不影响回答质量，但不保证与冷跑逐 token 一致。
- **未持久化**：快照只在服务进程内，重启清空；跨进程复用需另做序列化。
- self-spec 采样（拒绝采样）未接 top_k/top_p 的问题同 M7；视觉塔仍未做。
