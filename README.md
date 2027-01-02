# llada3-rocm

在 **AMD Strix Halo**（Radeon 8060S / gfx1151，64GB 统一内存，Windows 11）上本地运行
**LLaDA3.0-Air-Preview**（124B-A5.5B MoE，KDA + Gated MLA 混合注意力）的轻量运行时与工具链。

> 目标：把 124B 的权重压到 W4（~75GB），**热专家驻留统一内存、冷专家驻留 SSD**，每个 token 只读被路由到的 8 个专家 + 1 个共享专家（router-first），在本机 AR 跑通并达到可用的 tok/s。
> 全程不依赖 NVIDIA / CUDA / FA3 / Marlin / AITER。

## 状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| M0 | 环境探针、磁盘测速、Triton/fla 可用性、路线 B 核对 | ✅ 完成（路线 B 源码核对待做）→ [docs/M0_REPORT.md](docs/M0_REPORT.md) |
| M1 | 缩小模型 + 真 fla KDA 对拍 + 整模型前向/缓存/长上下文一致性 | ✅ 完成 → [tests/test_tiny_model.py](tests/test_tiny_model.py) |
| M2 | 权重键名/布局核对，按 (层, 专家) 读取器 | ✅ 完成（`weights.py` + `inspect_shard.py` + `verify_shards.py`；24 分片 62,683 张量全部校验通过）→ [docs/KEYS.md](docs/KEYS.md) |
| M3 | 全量 BF16 **router-first** 流式 AR + 云机参考 logits 对拍 | 🟡 42 层全量 BF16 流式 AR 跑通（`' _\nA.Paris\nB.London\n'`，~11.2s/forward，读 114.8GB/11 forward）；层 0–5 与 eager 参考 logits 逐位一致；**待**：路线 C 云机参考 logits → [docs/M3_NOTES.md](docs/M3_NOTES.md) |
| M4 | W4 g32 流式量化 + 反量化 GEMM | 🟡 40 层 W4 g32 全部量化完成（`C:\LLaDA3-ROCm\q4`，64GB）；`stream_model(q4_dir=)` 已接；单测 `tests/test_quant.py` 过 → 待全量 W4 对比 |
| M5 | 专家 arena + LRU + 盘后端 分层缓存 | ✅ 非专家 5.63GB 常驻 GPU + **packed W4 专家 arena（208 槽/层，27.6GB，3.3MB/槽）+ 融合 Triton 反量化 GEMV + 每层 CUDA Graph** + expert-major prefill + decode 批量 pinned 读。42 层 504-token prefill **13.5s**；504+128 验收：TTFT **13.47s**、**5.79 tok/s**（avg 172.6ms）、hit **92.7%**、**0.078 GB/token**、GPU 35.48GB、主机 5.07GB（DoD 全 PASS）；短 prompt 200 token **5.43 tok/s**；W4 vs 官方 BF16 top-1 一致 92%（12 位置），M5g 融合路径 vs eager 42 层 token 一致、KL ≤1.7e-3 → [docs/M5_NOTES.md](docs/M5_NOTES.md) · [docs/M5_REPORT.md](docs/M5_REPORT.md) |
| M6（可选） | Self-Spec（BD 起草 + TVCE 校正头） | ✅ 自研 BD 起草（KDA 块内双向 conv + 正/反向扫描、MLA 块内双向注意力）+ 因果验证快照 + 贪心/采样拒绝采样；42 层稳态 **5.83 tok/s**（width 8，tpf **2.12**，hit 93.3%，峰值 36.4GB），贪心输出与 AR **48/48 token 完全一致**；TVCE/SOLDIFF 校正头未做 → [docs/M6_REPORT.md](docs/M6_REPORT.md) |
| M7（可选） | 视觉塔 / OpenAI 兼容接口 | **✅ HTTP 服务 + 视觉塔（M13）**（`server.py`：`/v1/chat/completions` SSE 流式 / `reasoning_content` 拆分 / stop / top_k/top_p / 可选 M6 self-spec / `image_url` 图像输入；`vision.py` 27 层 ViT + merger + linear_proj）→ [docs/M7_REPORT.md](docs/M7_REPORT.md)、[docs/M13_REPORT.md](docs/M13_REPORT.md) |
| M8（后续） | 多轮前缀状态缓存（M7 扩展） | ✅ `prefix_cache.py`（KDA 递推/卷积状态 + MLA KV 快照，LRU 按 token 前缀精确复用；AR 与 self-spec 均接入）+ `usage.prompt_tokens_details.cached_tokens`；42 层多轮 TTFT 4.4s→**1.5s**（~3×），4 条快照 380MB；回归 35 passed → [docs/M8_REPORT.md](docs/M8_REPORT.md) |
| M21（TTFT） | prefill 优化 | ✅ **grouped W4 GEMM**（`gpu_w4_grouped_gemm`，prefill 专家免 W4→bf16 解包）+ **异步 H2D + 读盘/计算流水** + arena 每层独立分配 + 按行数分桶 + pinned 元数据环；504-token prefill **6.25→3.6–3.9s**（预热后，冷 9.98→8.5s），decode 不变（106.58ms / 9.38 tok/s）；前缀缓存 `--prefix-checkpoint-every 64`：同 prompt TTFT 2.41→0.54s、多轮 31.4→3.11s；pytest **79 passed**、`m5_accept` 7/7、`m15_equiv` ARGMAX 2211 → [docs/M21_REPORT.md](docs/M21_REPORT.md) |
| M20（基线） | 测量 + 质量 A/B + 路由统计 + 配置整理 | ✅ timeline 剖析（同步 29%/等待 11%/发射 51%/Python 9%）；固定流基准规范 `m20_bench`；**Gate A**：42 题 asym 41/42 vs sym 42/42 → asym 无收益，**回退 sym 为默认**（`q4_sym_m18`，显存 36.66→35.90GB）；**Gate B**：coverage@256=89.8% < 95% → 不剪枝；路由：每层活跃专家 ~498/512、单(prompt,层)并集均值 66.6（98% ≤208 槽）；`RuntimeConfig`（12 开关）+ init 分项（22.6s）→ [docs/M20_REPORT.md](docs/M20_REPORT.md) · [docs/M20_QUALITY.md](docs/M20_QUALITY.md) |
| M20+（路线） | 后续优化路线（基线/质量→TTFT→驻留→整步 HIP Graph→I/O→剪枝→kernel/并发→self-spec） | 🚧 M20、M21 已完成（见上两行），下一步 **M22 驻留/显存 + M23 整步 HIP Graph**；目标阶梯 9.38→10–11（M22）→13–15（M23 整步图）→18–25（M26）→30–50（M27 self-spec）；社区借鉴清单见 [docs/COMMUNITY_REFS.md](docs/COMMUNITY_REFS.md) → [docs/ROADMAP_M20.md](docs/ROADMAP_M20.md) |
| M19（量化+优化） | decode 提速 + 量化质量 + detokenize | ✅ **非对称 W4 g32**（`w4g32_asym`，per-group 零点，SQNR 20.25→22.18 dB、仅 +2.78% 体积，`q4/` 66GB）、**KDA W8 投影**（210 个投影 int8 行级，`LLADA3_NO_KDA_W8=1` 可关，固定流 8.17→9.17 tok/s，显存 38.1→35.9GB）、流式 detokenize 末尾 U+FFFD 修复（`stable_decode`）；回归 **75 passed**；504+128 **8.33→9.27 tok/s**（TTFT 13.13→11.37s，峰值 37.18GB，hit 92.1%，0.087 GB/token） → [docs/M19_REPORT.md](docs/M19_REPORT.md) |
| M18（优化） | decode 性能优化 · 第二轮：KDA 之外的瓶颈 | ✅ W4 GEMV `64:1`、**MLA 7 层整层 decode CUDA Graph**、RMSNorm Triton 快路径、lm_head int8 GEMV（均默认开，各有 `LLADA3_NO_*` 开关）；gate/shared 辅助图、g_idx pinned、expert tail 融合实测否决，保留 opt-in；回归 73 passed；504+128 **7.71→8.33 tok/s**（last50 8.56，TTFT 13.13s，hit 93.3%，0.071 GB/token，峰值 38.62GB），200 token **6.43→6.70–6.74 tok/s** → [docs/M18_REPORT.md](docs/M18_REPORT.md) |
| M15（优化） | decode 性能优化 · KDA 35 层 CUDA Graph + 读盘并行度 | ✅ 35 个 KDA 层单 token decode 图（静态 rec/conv 缓冲 + replay 前后 copy-in/out，`LLADA3_NO_KDA_GRAPH=1` 可关）+ `_dec_splits=4`；与 eager 逐 token 完全一致，回归 73 passed；attn_kda 60.95→41.16ms；504+128 **7.71 tok/s**（last50 8.08，基线 5.79），200 token **6.43 tok/s**（基线 5.43）；hit 92.7%、0.078 GB/token、峰值 38.2GB → [docs/M15_REPORT.md](docs/M15_REPORT.md) |

完整计划与验收标准见 **[docs/PLAN.md](docs/PLAN.md)**（v0.2，含 64GB 内存预算、易错点 checklist、风险表）。

## M0 结论（2026-12-31，详见 [docs/M0_REPORT.md](docs/M0_REPORT.md)）

- **ROCm 环境**：复用 `C:\Users\pamphile\AI\ComfyUI\venv`（py3.13.14，torch 2.13.0+rocm10.0.0，hip 7.15，Radeon 8060S / gfx1151，GPU 池 43.87GB）
- **算力非瓶颈**：BF16 4096³ 26.1 TFLOPS；M=1 专家 GEMM 39.7µs → 9 专家×40 层 ≈ 15ms/token
- **Triton ✅ 已解决（M0 追加探针）**：`triton-windows 3.7.1.post27`（自带 AMD 后端）+ `fla-core 0.6.2` 装进 ComfyUI venv 后，**真实 `fla` KDA Triton 内核在 gfx1151 上编译通过且数值正确**（recurrent 真实维度 maxerr 0.0，热态 T=1 <1ms、T=128 2ms；chunk 真实维度首次编译 549s 但热缓存 2ms）。官方 modeling 不装 shim 即可跑 KDA 层 → **路线 A 主路径 = 真 fla + W4**；`src/llada3_rocm/fla_shim.py`（纯 torch）降级为无 Triton 兜底/对拍参考
- **磁盘**：C: NVMe 读 4.96GB/s、3.25MB 随机读 0.81ms；E: T7 读 0.91GB/s、随机读 3.83ms → **W4 权重放 C:\LLaDA3-ROCm\q4**，E: 放 BF16 归档与冷层
- **下载**：直连 HF 被本机代理 502，需 `HF_ENDPOINT=https://hf-mirror.com`（元数据 17/17 已下到 `weights/meta`）

## 关键数字（核对自 config / 权重索引）

- 模型：42 层 = 35 KDA + 7 Gated MLA；前 2 层 dense，其余 40 层 MoE（512 路由专家 top-8 + 1 共享专家，专家 5.90M 参数）
- 快照：24 分片共 232.6GiB（BF16）；路由专家为**每专家独立张量**（`model.layers.N.mlp.experts.{0..511}.{gate,up,down}_proj.weight`）
- W4 g32 后 ≈ 75GB（路由专家 68GB + 非专家 7GB）
- 每 token 满 miss 读盘：BF16 4.24GB / W4 1.19GB（含共享专家）
- 64GB 预算：GPU 侧 ≤40GB（非专家 7GB + 专家 arena 31GB ≈ 9,300 槽 + KV/工作区）、主机缓存 ≤16GB、余量 8GB

## 目录 / 工作树约定

```
E:\LLaDA3-ROCm\            # 项目根（数据不进 git）
├─ repo\                   # main 工作树（稳定分支，只接受 merge）
├─ worktrees\dev\          # dev 工作树（日常开发，分支 dev；M2 起都在这里写）
├─ weights\{hf_bf16,q4,tiny,meta}\
├─ cache\paged_experts\
├─ bench\{ref_logits,samples}\
└─ logs\

仓库内部：
  docs\PLAN.md   docs\M0_REPORT.md   docs\KEYS.md
  probe\         m0_probe.py / disk_speed.py / fetch_meta.py
  src\llada3_rocm\   __init__.py / fla_shim.py / (M2) weights.py ...
  tools\gh_push.py   GitHub REST API 推送器（本机 git-over-https 被墙时的通道）
  tests\         test_fla_shim.py / _tiny_probe.py
```

**工作流**：
1. 日常改动都在 `worktrees\dev`（分支 `dev`）里做、`git commit`；
2. 推送用 `python tools/gh_push.py --branch dev --remote-branch dev`（本机 `git push` 走 github.com 会失败：schannel 断开 / CONNECT 502；脚本走 api.github.com，并用 Git Data API 重放提交、本地重建同 SHA 的 commit，保持本地与远端一致）；
3. `dev` 稳定后 `git checkout main && git merge --ff-only dev`，再在 `repo\` 运行 `python tools/gh_push.py` 推 `main`。

## 快速开始（M0 探针）

```powershell
# 1) 环境探针（复用 ComfyUI 的 ROCm venv，不装任何东西）
& "C:\Users\pamphile\AI\ComfyUI\venv\Scripts\python.exe" E:\LLaDA3-ROCm\repo\probe\m0_probe.py

# 2) 磁盘测速（系统 python 即可）
python E:\LLaDA3-ROCm\repo\probe\disk_speed.py --path E:\LLaDA3-ROCm\logs --size-mb 1024
python E:\LLaDA3-ROCm\repo\probe\disk_speed.py --path C:\Users\pamphile\AppData\Local\Temp --size-mb 1024
```

## 硬件 / 环境

- AMD Ryzen AI Max+ 395 / Radeon 8060S（gfx1151，RDNA3.5），64GB LPDDR5X 统一内存
- Windows 11；ROCm PyTorch：`C:\Users\pamphile\AI\ComfyUI\venv`（py3.13.14，torch 2.13.0+rocm10.0.0，hip 7.15）
- 项目盘：`E:`（Samsung T7 Shield 2TB USB SSD，exFAT）；热层优先放 `C:` NVMe

## 文档

- [docs/PLAN.md](docs/PLAN.md) — 项目计划 v0.2（目标、事实、技术方案、里程碑、风险、checklist）
- [docs/HANDOFF.md](docs/HANDOFF.md) — **会话交接单**：新开对话窗口先读这个（现状、下一步、常用命令、红线）
- [docs/ROADMAP_M20.md](docs/ROADMAP_M20.md) — 后续优化路线（M20+）：步骤、目标 tok/s、验收门禁、发布计划
- [docs/COMMUNITY_REFS.md](docs/COMMUNITY_REFS.md) — 社区工作调研与借鉴标注（R1–R11，含许可/使用规则）
- [docs/M19_REPORT.md](docs/M19_REPORT.md) — 非对称 W4 g32 + KDA W8 + detokenize 修复（最新报告）
- [docs/M0_REPORT.md](docs/M0_REPORT.md) — M0 环境探针报告
- [docs/KEYS.md](docs/KEYS.md) — 权重键名 / 形状核对
- [docs/M3_NOTES.md](docs/M3_NOTES.md) — M3 流式运行时设计 + 层 0–2 对拍结果
- 模型：<https://huggingface.co/inclusionAI/LLaDA3.0-Air-Preview>（MIT）
- 官方推理参考：SGLang fork `asahi/llada3_moe`（Linux + 4×FA3 GPU + TP4）

| M16（运维） | 运行资产迁 C 盘 | ✅ 非专家权重包 8.17GB（`weights\nonexpert`，1243 tensor）；默认 `META/SHARD` 路径→`C:/LLaDA3-ROCm/weights/`；`ShardedWeights` shard 目录 index 优先；项目/`repo`/`worktrees` 迁 C 并 `git worktree repair`；`pytest` 73 passed、`m15_equiv` 一致。C 盘清理：Ollama 非 huihui-35B 155GB→`E:\ollama-archive`、Steam 卸载、`.herdsman`→D、`output`/`Trae-CN`→D、旧 `LLaDA`/`h3-image`→E，ComfyUI+zimage+huihui-35B 留 C → `docs/PLAN.md` M16 |

## 许可

本仓库代码为个人实验项目；模型权重与建模代码遵循上游 **MIT License**。
