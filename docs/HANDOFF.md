# HANDOFF — 会话交接单（给新开的对话窗口）

> 更新时间：2027-01-02 11:58 · 仓库 HEAD 以 `git log -1` / `origin/dev` 最新为准（本文件随每次提交更新）
> 当前状态：**M19 已完成并验收，M20+ 路线图 v2 已定稿，下一步 M20.1 尚未开始。**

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
| 量化 | `q4/` = `w4g32_asym` 非对称 W4 g32，66GB（40 层 × 1.75GB），`C:/LLaDA3-ROCm/weights/meta` + `nonexpert` |
| 基线性能 | 504+128 **9.27 tok/s**（avg 107.9ms / median 104.8 / p 尾部 366.7ms；prefill 11.37s，init 22.8s；gpu_alloc 36.66GB / peak 37.18GB；host_peak 11.44GB；hit 92.1%，0.087 GB/token） |
| 回归 | `pytest -q tests` **75 passed**（~4 min） |
| 18080 服务 | **正在运行**（PID 32112，`probe/m7_serve.py --port 18080 --engine ar --thinking on --history-nudge`，日志 `C:/LLaDA3-ROCm/logs/m19_serve.log`，`/health` ok），占 GPU ~36.7GB + host ~11.4GB |
| 旧权重备份 | `C:/LLaDA3-ROCm/q4_sym_m18`（对称版 64GB，**未删**，待 M20.6 决定） |

关键结果文件（不要凭记忆，现场读）：`C:/LLaDA3-ROCm/logs/_m19_accept_final.json`（验收）、`_m19_fixed_off/on/final/final2.json`（固定 token 流 A/B）、`_m19_ref_ids.json`（固定流 128 ids）、`_m19_m15_equiv.log`。

## 必读顺序（只读这些就够接上）

1. `docs/M19_REPORT.md` — 最新一轮做了什么、数字多少（asym 量化 / KDA W8 / detokenize）
2. `docs/ROADMAP_M20.md` — **M20→M28 详细 WBS v2**：缺口 G1–G14、任务号、验收、决策门 Gate A–D、每任务「需载入模型」列
3. `docs/PLAN.md` 的 M18 / M19 / M20+ 段 + `README.md` 状态表
4. `docs/COMMUNITY_REFS.md` — R1–R16 社区工作与借鉴规则（**目前未复制任何第三方代码**；引用时标 ID）
5. memory 日志 `C:/Users/pamphile/WorkBuddy/spaces/2026_12_05_18-28-08/.workbuddy/memory/2027-01-02.md`（M18/M19/M20+ 三段）

## 下一步（ROADMAP 顺序，别跳）

- **M20.1** 先停 18080，重测 timeline 剖析（`moe_rest`/`miss_host`/`attn_kda` 还是 M18 口径，asym+KDA W8 后比例变了）
- **M20.2** 基准规范：固定 token 流（`probe/m19_fixed_ab.py --ids logs/_m19_ref_ids.json`）×3 取 median，单次波动 ±8% 不算数
- **M20.3** **Gate A：asym vs sym 质量 A/B**（M17 18 题 + 扩展小集）；若 asym 无明显提升 → 回退 sym（省 2GB 和一条 zp 路径）。主对话里用户认为 asym"没意思"（速度零收益），很可能回退
- **M20.4** 路由统计探针（coverage@170/208/256/320、专家×领域、每 prompt prefill 并集）
- 之后：M21 TTFT → M22 驻留/减重/arena 256 → **M23 整步 HIP Graph**（最大不确定性）→ M24 I/O → M25 剪枝（可选）→ M26 kernel/并发 → M27 self-spec → M28 发布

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
- **测试**：`test_resident_q4_matches_streaming_q4` 用 `LLADA3_NO_KDA_W8=1` 固定两路同精度（否则 logits 差 0.83、token 一致）；`test_quant.py` 断言 sym `expert_bytes == 3_317_760`、asym `3_409_920`，改布局必同步。
- **A/B 一定用固定 token 流**：贪心流在 ON/OFF 间首 token 易翻转，命中率差 2.8% 会掩盖真实收益。
- **`_W8Linear` 只对单 token bf16 decode 走快路径**，prefill/self-spec/vision 回退 `F.linear`（所以 self-spec 要另外做 GEMM）。
- 四个开关：`LLADA3_NO_KDA_W8` / `LLADA3_NO_ML_GRAPH` 等（见 `stream_model.py` 顶部与 M18/M19 报告）。
- `q4/` 现为 asym 数据；若回退 sym，直接换回 `q4_sym_m18` 的 `meta.json` + `layer_*.q4`（或重灌）。**这两个目录不要混用**。
- 磁盘：C 盘约剩 120GB；删 `q4_sym_m18` 可回收 64GB。
- 用户偏好：中文；每次只推进一个聚焦点、看结果再下一步；明确说过「用 AI 做，不要报等效人工日」。

## 历史遗留（非 M20 主线，别主动做）

E 盘 chkdsk / 剩余目录搬运、删 HKLM Valve 空键、M17 报告进 docs（M17 结论已写进 PLAN/M19 报告）。
