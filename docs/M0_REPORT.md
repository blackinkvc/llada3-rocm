# M0 环境探针报告

> 日期：2026-12-31 · 状态：**完成**（路线 B 源码核对除外，标 TODO）
> 机器：AMD Ryzen AI Max+ 395 / Radeon 8060S（gfx1151）+ 64GB 统一内存 + Windows 11 (10.0.26200)

## 1. 结论（决策门）

| 问题 | 结论 |
|---|---|
| ROCm PyTorch 可用？ | ✅ 复用 `C:\Users\pamphile\AI\ComfyUI\venv`：py3.13.14，torch 2.13.0+rocm10.0.0，hip 7.15.26333，8060S（gfx1151），20 CU，GPU 池 43.87GB（可用 43.72GB） |
| 算力够不够？ | ✅ BF16 4096³ GEMM **26.1 TFLOPS**、拷贝带宽 151GB/s；M=1 专家 GEMM（K=2560,N=768）39.7µs/次 → 9 专家×40 层 ≈ **15.2ms/token**。**算力不是瓶颈**（eager torch 下 compute 上限 ≫30 tok/s） |
| Triton / fla 能用吗？ | ✅ **已解决（M0 追加探针）**：`triton-windows 3.7.1.post27`（PyPI 上社区轮子）装进 ComfyUI venv 后，在 gfx1151 上 **add kernel 与真实 `fla` KDA Triton 内核全部编译通过、结果正确**。详见 §9 |
| 那 KDA 怎么办？ | ❌→✅ **真实 `fla`（Triton）可用**：`chunk_kda` / `fused_recurrent_kda` 与 `naive_recurrent_kda` 对拍 maxerr ≤ 1e-3（bf16），官方 `modeling_llada3_moe_vl.py` 不需 shim 即可导入并跑通 KDA 层。**主路径改用真 fla**；纯 torch `fla_shim`（`src/llada3_rocm/fla_shim.py`）保留作无 Triton 兜底 |
| 盘放哪？ | ✅ **W4 权重放 C: NVMe**（剩 113GB → 放 75GB 后余 ~38GB）：顺序读 4.96GB/s、3.25MB 随机读 0.81ms（4.0GB/s）。E: USB SSD：顺序读 0.91GB/s、3.25MB 随机读 3.83ms（0.85GB/s）→ 只放 BF16 归档与冷层 |
| 网络 | ❌ 直连 `huggingface.co` 经本机代理 502；✅ `HF_ENDPOINT=https://hf-mirror.com` 可用（17/17 元数据文件成功）；modelscope 200。全量 233GiB 需走镜像并夜间下 |

**I/O 估算（W4 g32，满 miss 1.19GB/token，60% 命中 → 0.48GB/token）**
- 全在 C:：0.48/4.0 ≈ 0.12s/token → 上限 ~8 tok/s（再扣计算/调度 → 现实 3–5 tok/s）
- 全在 E:：0.48/0.85 ≈ 0.56s/token → 上限 ~1.8 tok/s（不够）
- 混合（C: 热层 31GB arena + 冷层 E:）也可，但**首选整份 W4 放 C:**

## 2. 算力 / 带宽实测（`probe/m0_probe.py`）

| 项 | 结果 |
|---|---|
| device / arch | AMD Radeon(TM) 8060S Graphics / gfx1151，20 CU |
| total_memory (GPU 池) | 43.87 GB（free 43.72 GB） |
| BF16 matmul 4096³ | 5.264 ms → **26.11 TFLOPS** |
| FP16 matmul 4096³ | 5.138 ms → **26.75 TFLOPS** |
| 显存拷贝带宽 | **151.0 GB/s**（读+写合计计数） |
| GEMM M=1, K=2560, N=768（1 个专家） | 39.7 µs/次（有效权重带宽 99.2 GB/s，权重 3.93MB） |
| 9 个专家（同 token 路由） | 379.9 µs / 层 → 40 层 ≈ 15.2 ms |
| triton / fla | 未安装 / 未安装 |
| transformers / safetensors / einops / hf_hub / numpy | 5.22.1 / 0.8.0 / 0.8.2 / 2.4.0 / 2.5.5 |

原始输出：`logs/m0_probe.json`。复现：
`C:\Users\pamphile\AI\ComfyUI\venv\Scripts\python.exe E:\LLaDA3-ROCm\repo\probe\m0_probe.py`

## 3. 磁盘实测（`probe/disk_speed.py`，FILE_FLAG_NO_BUFFERING 绕过页缓存）

| 指标 | C:（NVMe，NTFS） | E:（Samsung T7 Shield，USB，exFAT） | 倍率 |
|---|---|---|---|
| 顺序写 1GB | 4979.7 MB/s | 887.0 MB/s | 5.6× |
| 顺序读 1GB | 4963.8 MB/s | 914.5 MB/s | 5.4× |
| 64× 3.25MB 随机读（模拟专家块） | 4007.0 MB/s（0.81 ms/次） | 847.5 MB/s（3.83 ms/次） | 4.7× |

- C: 剩余 113 GB（放 W4 75GB 后余 ~38GB，够但别放其他大文件）
- 原始输出：`logs/disk_C.json`、`logs/disk_E.json`
- 顺带发现 E: 根目录有 macOS 的 `._*` / `.Trashes` 等残留文件（exFAT 被 Mac 用过），不影响使用。

## 4. Triton / fla 探针证据

- 两个 venv 的 `site-packages` 均无 `triton`；`pip index versions triton` → 无匹配发行版；`triton-windows` 有 Windows 轮子（3.9.0.post30），但为 CUDA 向构建，未与 ROCm torch 集成。
- `pip download --no-deps fla-core` 得到 `fla_core-0.6.2-py3-none-any.whl`（1.35MB，纯 py）。
  - `Requires-Dist`: einops、packaging；`rocm` extra 只列 `torch>=2.7.0`（无 triton），`cuda` extra 才列 triton。但实际导入链仍有硬 `import triton`。
  - 安装到 `E:\LLaDA3-ROCm\.pylib` 后：`import fla` ✅（0.6.2）；`import fla.ops.kda` ❌（`fla/ops/__init__.py` → `fla/ops/abc/chunk.py` → `import triton`）。
  - **`fla/ops/kda/naive.py`（6.3KB）只 import torch + einops**，提供：
    - `naive_recurrent_kda(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False)`（逐 token 递归，适合 AR decode 参考）
    - `naive_chunk_kda(..., chunk_size=64)`（分块参考）
    - 另有 `fla/ops/kda/gate.py` 中的 `naive_kda_gate` / `naive_kda_lowerbound_gate`（需检查是否纯 torch 后移植）
- `fla/ops/kda/__init__.py` 同时导出 `fused_kda_gate`, `naive_kda_gate`, `naive_kda_lowerbound_gate` → **shim 需实现的全部符号**（kda 侧）+ `simple_gla` 侧（`fused_recurrent_simple_gla` / `chunk_simple_gla`）+ `fla.modules`（`FusedRMSNormGated`, `ShortConvolution`）+ `fla.ops.utils.index`（`prepare_cu_seqlens_from_mask`, `prepare_lens_from_mask`）+ `fla.utils.tensor_cache`。

## 5. 权重结构（`weights/meta/model.safetensors.index.json`）

- `metadata.total_size` = 249,765,389,284 B = **232.6 GiB**；**62,683 个张量**，24 个分片（每片 729–2723 个张量）。
- 层结构（与 config 核对一致）：

| 层 | MLP | 注意力 | 备注 |
|---|---|---|---|
| 0, 1 | dense（gate/up/down，intermediate 6144） | **KDA** | `first_k_dense_replace=2` |
| 2–4, 6–10, 12–16, 18–22, 24–28, 30–34, 36–40 | MoE（512 专家 + 1 共享专家） | **KDA** | 35 层 KDA 中的 MoE 层 |
| **5, 11, 17, 23, 29, 35, 41** | MoE | **Gated MLA** | 每 6 层最后一个（`layer_group_size=6`），共 7 层 |

- 路由专家键：`model.layers.N.mlp.experts.{0..511}.{gate_proj,up_proj,down_proj}.weight`，**每专家独立张量**；路由张量总数 40×512×3 = **61,440**，其余张量 1,243 个。
- 路由门：`model.layers.N.mlp.gate.weight` + `model.layers.N.mlp.gate.expert_bias`
- 共享专家：`model.layers.N.mlp.shared_experts.{gate_proj,up_proj,down_proj}.weight`
- KDA 层键（17 个）：`attention.{A_log, dt_bias, b_proj, f_proj, g_proj, q_proj, k_proj, v_proj, o_proj, o_norm, q_conv1d, q_conv1d_right, k_conv1d, k_conv1d_right, v_conv1d, v_conv1d_right}` + 2 个 layernorm
- MLA 层键：`attention.{q_proj, kv_a_proj_with_mqa, kv_a_layernorm, kv_b_proj, dense, g_proj}` + 2 个 layernorm
- 非层张量：`model.word_embeddings.weight`, `model.norm.weight`, `lm_head.weight`；`model.visual.*`（331 个，27 层 ViT）；`linear_proj.{0,2}.{weight,bias}`；`p_head.{gate_up,norm,score}.weight`（SOLDIFF OrderPrior）；`correction_head.*`（12 个：gate/gru/key/preview/proj/scale_weight/strength）
- AR 路径不用：`p_head.*`、`correction_head.*`、`model.visual.*`、`linear_proj.*` → 加载时过滤即可

## 6. 元数据文件（`E:\LLaDA3-ROCm\weights\meta\`，17 个）

`config.json`、`configuration_llada3_moe_vl.py`、`modeling_llada3_moe_vl.py`、`generation_config.json`、`model.safetensors.index.json`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`、`processing_llada3_moe_vl.py`、`image_processing_llada3_moe_vl.py`、`llada3_moe_vl_utils.py`、`llada3_moe_vl_utils_video.py`、`special_tokens_map.json`、`preprocessor_config.json`、`LICENSE`、`NOTICE.md`、`README.md`。
脚本：`probe/fetch_meta.py`（需 `HF_ENDPOINT=https://hf-mirror.com`）。日志：`logs/fetch_meta.log`。

## 7. 待办 / TODO

- [ ] **路线 B 核对**：llama.cpp `bailingmoe3` 源码是否覆盖 `kda_safe_gate`/`lower_bound`、`swiglu_limit`、MLA head-wise gate、RoPE 布局（半天）
- [ ] 全量 233GiB 下载测速（hf-mirror 带宽），决定是否/何时下
- [ ] 在 `naive.py` 基础上确认 `naive_kda_gate` / `naive_kda_lowerbound_gate` 是否纯 torch（读 `gate.py`）
- [ ] M1：`tiny` 模型 + `fla_shim`（直接文件加载 `naive.py` 绕过 `fla.ops.__init__`）+ `kda_ref` 对拍

## 8. 对计划的回写（已并入 PLAN v0.2）

- Q4 放 C:（已实测支持），E: 放归档/冷层 —— 见 PLAN §4.3-2
- Triton 不可用已确认 → 路线 A 纯 torch（kda_ref + torch 反量化）；风险表“无 Triton”降为已发生，缓解 = 纯 torch 兜底 / 可选 WSL2
- 计算不是瓶颈（15ms/token 级），瓶颈只在 I/O 与 Python/调度 —— 目标 tok/s 改为由盘速推导
- 下载需走 `HF_ENDPOINT=https://hf-mirror.com`

## 9. 追加探针（同日）：triton-windows + 真实 fla KDA 在 gfx1151 跑通

早先“Triton 不可用”的结论是**只查了 PyPI 的 `triton` 包名**就下的，漏了社区轮子 `triton-windows`。补测结果推翻了它：

### 9.1 安装（ComfyUI venv，torch 2.13.0+rocm10.0.0）

```bat
REM 1) triton-windows 轮子（PyPI 直连慢，用清华镜像）
pip install triton-windows==3.7.1.post27          REM 或 -i https://pypi.tuna.tsinghua.edu.cn/simple
REM 2) fla-core（包名 fla-core，import 名 fla）
pip install --no-deps fla-core==0.6.2
```

- `triton-windows 3.7.1.post27` 的 wheel 里**自带 `triton/backends/amd/`**，不是只给 CUDA 的；与 ROCm torch 共存无冲突。
- 之前装在 `E:/LLaDA3-ROCm/.pylib` 的那份副本可以删（不再需要）。

### 9.2 结果

| 测试 | 结果 |
|---|---|
| `triton.jit` add kernel（1024 元素，BLOCK=256） | maxerr **0.0**，gfx1151 编译+运行通过 |
| `fla.ops.kda.fused_recurrent_kda` bf16，H=4/K=32，T=64 | **0.22s**（含编译），maxerr **0.0000** vs `naive_recurrent_kda`（fp32 CPU） |
| `chunk_kda` bf16，H=4/K=32，T=128 | **0.17s**，maxerr **0.0010** |
| `fused_recurrent_kda` bf16，**H=32/K=128（真实维度）**，T=64 | **0.02s**，maxerr **0.0000** |
| `chunk_kda` 真实维度 T=128，冷编译 | 首跑 **549.6s**（一次性编译，已入 `~/.triton/cache`，约 119MB），maxerr **0.0005** |
| 同上，热缓存（二次进程） | **2 ms**（T=128）；`recurrent T=1` **<1ms** |

- 结论：**真实的 fla Triton KDA 内核在 gfx1151 上数值正确、热态极快**（单层 2ms 级）；代价只是首次编译很慢（真实维度 chunk 内核 549s，建议提前跑一次热缓存；`~/.triton/cache` 记得保留/备份）。
- 官方 `modeling_llada3_moe_vl.py` 在**不装 `fla_shim`**的情况下可正常 import（21.4s，含 transformers 导入）；`LLaDA3MoeKimiDeltaAttention` 用真 config、bf16、8060S 跑通：T=16 首跑 46.1s（编译）→ 热 **2ms**；T=1 首跑 1.56s → 热 **2ms**。

### 9.3 对路线的影响

- 路线 A 主路径改为 **真 fla（Triton on gfx1151）+ W4**；`fla_shim`（`src/llada3_rocm/fla_shim.py`，纯 torch）从“主实现”降级为：CPU 测试 / 无 Triton 环境的兜底、以及 KDA 数值对拍的第三份参考。
- 之前担心的“KDA Triton kernel 在 RDNA3.5 上不可用”风险**关闭**；剩余风险只剩首次编译慢（可用预编译/缓存规避）与长上下文 chunk 内核在 ROCm 上的边界正确性（M1/M3 用 512+ token 实测）。
- 待办更新：M1 直接以官方 modeling + 真 fla 做缩小模型前向；`fla_shim` 不再阻塞 M1。
