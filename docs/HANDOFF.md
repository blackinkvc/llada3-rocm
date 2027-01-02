# HANDOFF — 会话交接单（给新开的对话窗口）

> 更新时间：2027-01-02 19:05 · 仓库 HEAD 以 `git log -1` / `origin/dev` 最新为准（本文件随每次提交更新）
> 当前状态：**窗口 1（M20–M21）已完成**：M20.1–M20.6 + M21.1–M21.4 全部落地并过门禁；下一步开**窗口 2（M22–M23，L3-02 驻留与整步图）**。

## 窗口拆分（2027-01-02 定，操作手册在桌面 `C:\Users\pamphile\Desktop\LLaDA3-ROCm 窗口任务手册\`）

后续不再用长对话，按 4 个窗口推进；每个窗口的开场白/任务/退出条件/交接清单在桌面手册的 `01–04` 文件里（本仓库只存状态）。
当前对话 = `L3-00 归档 M15–M19`。

| 窗口 | 对话名 | 覆盖 | 目标 |
|---|---|---|---|
| 1 | `L3-01 测量与TTFT（M20–M21）` | M20.1–M20.6 + M21.1–M21.4 | 基线/质量 A/B（Gate A）/路由统计；TTFT 11.4→6–8s |
| 2 | `L3-02 驻留与整步图（M22–M23）` | M22 + M23 | 9.3→13–15 tok/s（Gate C） |
| 3 | `L3-03 IO剪枝与内核（M24–M26）` | M24 + M25（Gate B）+ M26 | 单流 18–25 tok/s；并发 ×1.5–2 |
| 4 | `L3-04 多token与发布（M27–M28）` | M27 + M28 | 30–50 tok/s（Gate D）；HF 发布 |

## 新窗口开场怎么说（直接复制）

> 接 LLaDA3-ROCm 项目。先读 `C:/LLaDA3-ROCm/worktrees/dev/docs/HANDOFF.md`，再读桌面手册 `C:\Users\pamphile\Desktop\LLaDA3-ROCm 窗口任务手册\` 里对应窗口的文件（含开场白/任务/退出条件），按里面的「下一步」继续。

（每个窗口的完整开场白在桌面手册 `01`–`04` 文件的「开场白」小节，优先复制那里面的。）

## 30 秒现状

| 项 | 值 |
|---|---|
| 仓库 / worktree | `C:/LLaDA3-ROCm/worktrees/dev`（分支 `dev`，push 用 `tools/gh_push.py --branch dev --remote-branch dev`） |
| 量化 | **默认 `q4_sym_m18/`（sym W4 g32，64GB）**（M20.6 切换，Gate A 判 asym 无收益）；旧 `q4/` = `w4g32_asym` 66GB 暂留未删；`C:/LLaDA3-ROCm/weights/meta` + `nonexpert` |
| 基线性能 | 固定流 `m20_bench`（sym，M21 后 3 次）：avg **106.58ms（9.38 tok/s）** / w12 104.30ms（9.62） / median步 101.0ms / tail50 101.7ms（9.83）/ hit 93.37%，0.0704 GB/tok，init 22.3s，alloc **35.90GB**。**prefill 504 tok（M21.3 后）预热 3.6–3.9s，冷 8.5s**（基线 6.25 / 9.98） |
| 回归 | `pytest -q tests` **79 passed**（~3m32s）；`m15_equiv`（ARGMAX 2211）、`m5_accept`（7/7 PASS，avg 99.2ms/10.08 tok/s）、`m21_prefill_equiv`（W4/解包逐位一致） |
| 18080 服务 | 见 `logs/m21_serve*.log`；**跑任何探针/基准前先停**（`taskkill //PID <pid> //F`）。M21 后建议启动参数带 `--prefix-checkpoint-every 64`（前缀缓存命中：同 prompt TTFT 2.41→0.54s，多轮 31.4→3.11s） |
| 旧权重（asym） | `C:/LLaDA3-ROCm/q4`（asym 66GB，**未删**，稳定后回收；`--q4` 可切回） |

关键结果文件（不要凭记忆，现场读）：`C:/LLaDA3-ROCm/logs/_m20_bench_sym.json` / `_m20_bench_m21_final2.json`（decode 固定流基准）、`_m20_timeline.json`、`_m20_qa_{asym,sym}.jsonl` + `_m20_quality_ab.json`、`_m20_router_stats.json`、`_m20_init.json`、`_m21_prefill_final.json`（prefill 时间线）、`_m21_prefix_ttft_ckpt64.json`、`_m21_gates2.log`（最终门禁）、`_m19_ref_ids.json`（固定流 128 ids）。

## 必读顺序（只读这些就够接上）

1. `docs/M20_REPORT.md` + `docs/M20_QUALITY.md` — 窗口 1 上半：timeline 剖析、基准规范、asym vs sym 质量 A/B（Gate A）、路由统计（Gate B 不通过）、init 分项、`RuntimeConfig`
2. `docs/M21_REPORT.md` — 窗口 1 下半：prefill 时间线、grouped W4 GEMM（M21.2）、异步 H2D + 流水（M21.3）、前缀缓存（M21.4）
3. `docs/ROADMAP_M20.md` — **M20→M28 详细 WBS v2**：缺口 G1–G14、任务号、验收、决策门 Gate A–D
4. `docs/PLAN.md` 的 M19 / M20+ 段 + `README.md` 状态表
5. `docs/COMMUNITY_REFS.md` — R1–R16 社区工作与借鉴规则（**目前未复制任何第三方代码**；引用时标 ID）
6. memory 日志 `C:/Users/pamphile/WorkBuddy/spaces/2026_12_05_18-28-08/.workbuddy/memory/`（2027-01-02：M18/M19/M20+ 与 M20/M21 两段）

## 下一步（窗口 2：M22–M23，ROADMAP 顺序）

窗口 1 结论（详见 M20/M21 报告）：
- Gate A：asym 无收益 → 回退 **sym**（`q4_sym_m18` 已是默认）；`q4/`（asym 66GB）留取回，`--q4` 可切。
- Gate B：coverage@256=89.8% < 95% → **不做 512→256 剪枝**（M25 提前否决）。
- 路由：每层活跃专家 ~498/512；单 (prompt, 层) prefill 并集均值 66.6，98% ≤208 槽（短 prompt 50–70，长 prompt 峰值 275–333）→ M22.2 自适应驻留可行。
- M21：prefill 预热 6.25→3.6–3.9s（冷 9.98→8.5s）；decode 未变 106.6ms/9.38 tok/s；下一个可压点 = 剩余 read_wait 1.6s（跨层预取）+ decode 本身。

- **M22.1** 非专家减重：dense L0–1（2 层 MLP）+ 40 个 shared expert bf16→int8 行级（复用 `quantize_w8_rowwise`，`_W8Linear`）；先量出占用
- **M22.2** prompt 自适应驻留（按 prefill 并集决定每层保留哪些专家，短 prompt 50–70 个，长 prompt 溢出回退）
- **M22.3** arena 208→256 评估（显存余量：现 alloc 35.9GB；256 槽预计 +6GB 量级，需压测 peak ≤44GB）
- **M22.4** （评估）288 槽：仅当 M22.1 省出空间且 peak 仍 ≤44GB 时试，否则记录上限
- **顺带收尾项（非 M22.1 本体）**：18080 启动参数加 `--prefix-checkpoint-every 64`；查 `every=0` 时 R3 `cached=202` 却 TTFT 31s 的异常（M21 报告待查项）
- 之后 **M23 整步 HIP Graph**（最大不确定性）→ M24 I/O → M26 kernel/并发 → M27 self-spec → M28 发布

## 常用命令（都在 `C:/LLaDA3-ROCm/worktrees/dev` 下，Python 用 `C:/Users/pamphile/AI/ComfyUI/venv/Scripts/python.exe`）

```
# 停 / 起 18080 服务（跑任何探针/基准前必须先停！）
taskkill //PID <pid> //F
.../python.exe probe/m7_serve.py --port 18080 --engine ar --thinking on --history-nudge > C:/LLaDA3-ROCm/logs/m19_serve.log 2>&1

# 验收 / 固定流 A/B / 等价性 / 回归
.../python.exe probe/m5_accept.py --new 128
.../python.exe probe/m19_fixed_ab.py --ids C:/LLaDA3-ROCm/logs/_m19_ref_ids.json --out <out.json>
.../python.exe probe/m15_equiv.py
.../python.exe -m pytest -q tests

# 重灌量化（示例：只重灌某几层）
.../python.exe tools/requant_q4.py --meta C:/LLaDA3-ROCm/weights/meta --shard-dir E:/LLaDA3-ROCm/weights/hf_bf16 --out C:/LLaDA3-ROCm/q4 --layers 2-41 --fmt w4g32_asym --force

# 提交 + 推送（gh_push 会 replay 改写哈希，原 dev 分支 HEAD 以 origin 为准）
git add -A && git commit -m "..." && .../python.exe tools/gh_push.py --branch dev --remote-branch dev
```

## 红线 / 踩过的坑

- **同一时间只跑一个 runtime**：64GB 统一内存（GPU 池 43.87GB 报告 + OS 可见 31.65GB 是同一池），服务 36.7GB + host 11.4GB 时只剩 ~10GB；别同时开 Ollama/ComfyUI/第二个探针。arena 扩到 256 槽（M22.3）后 GPU ~43–44GB，必须压测 peak ≤44GB。
- **图捕获期不要用 `is_grad_enabled()` 判快路径**：init 捕获图时 grad 是开的，会导致全走 fallback 并泄漏 2.2GB（M19 踩过）。
- **测试**：`test_resident_q4_matches_streaming_q4` 用 `LLADA3_NO_KDA_W8=1` 固定两路同精度（否则 logits 差 0.83、token 一致）；M21 起 packed arena 的 prefill 走 grouped W4 GEMM，两个 M5 测试的 logits 容差放宽到 ≤0.0625（1 bf16 ulp，token 仍逐位相同）；`test_quant.py` 断言 sym `expert_bytes == 3_317_760`、asym `3_409_920`，改布局必同步。
- **prefill 三个坑（M21 踩过）**：arena 必须是每层独立分配（单块 27.6GB 让 grouped GEMM 慢 30 倍）；grouped GEMM 要按行数分桶（`max_r` 方差会拖垮整批）；层末别忘 `pool.commit_prefill(li, desired_order)`（漏了 decode 命中率会掉 0.6pp、慢 3.8%）。
- **A/B 一定用固定 token 流**：贪心流在 ON/OFF 间首 token 易翻转，命中率差 2.8% 会掩盖真实收益。
- **`_W8Linear` 只对单 token bf16 decode 走快路径**，prefill/self-spec/vision 回退 `F.linear`（所以 self-spec 要另外做 GEMM）。
- 开关统一走 `src/llada3_rocm/runtime_config.py`（`rt.rc`，env 完全兼容，表见 `docs/KEYS.md` §9）：M21 新增 `LLADA3_NO_PREFILL_W4_GEMM=1`（回退解包 prefill）、`LLADA3_NO_ARENA_SPLIT=1`（恢复 27.6GB 单块 arena）。
- **默认已是 sym**（`q4_sym_m18`，`runtime_config.DEFAULT_Q4_DIR`）；`q4/` 仍是 asym 数据，两目录不要混用，切换用 `--q4` 或 `LLADA3_Q4_DIR`。M15–M19 历史探针仍写死 `q4`（asym）。
- 磁盘：C 盘约剩 121GB；删 `q4/`（asym）可回收 66GB。
- 用户偏好：中文；每次只推进一个聚焦点、看结果再下一步；明确说过「用 AI 做，不要报等效人工日」。

## 历史遗留（非 M20 主线，别主动做）

E 盘 chkdsk / 剩余目录搬运、删 HKLM Valve 空键、M17 报告进 docs（M17 结论已写进 PLAN/M19 报告）。
