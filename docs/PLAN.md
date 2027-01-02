# LLaDA3.0-Air-Preview 本地 ROCm 化项目计划

> **版本 v0.2** · 2026-12-31（依据 v0.1 复核修订）
> 目标机器：AMD Ryzen AI Max+ 395 / Radeon 8060S（gfx1151）+ 64GB 统一内存 + Windows 11
> 模型：`inclusionAI/LLaDA3.0-Air-Preview`（MIT）
> 仓库：https://github.com/blackinkvc/llada3-rocm

### v0.1 → v0.2 修订摘要

| # | 修订 | 原因 |
|---|---|---|
| 1 | 内存预算统一按 **64GB 物理池**记账：GPU 侧 ≤40GB / 主机显式缓存 ≤16GB / 余量 8GB | GPU 池（~47GB）与 OS 可见（~31.6GB）是同一块内存的两种记账，不能相加 |
| 2 | **Q4 权重优先放 C: NVMe**（M0 实测读速后定）；E:（USB SSD）只放 BF16 归档与冷专家 | 满 miss 路由专家 1.19GB/token，50% 命中时 T7（~1GB/s）上限仅 ~1.7 tok/s |
| 3 | DoD 重定义：命中率 ≥60%（目标 70%）、均盘读 ≤0.50GB/token（目标 0.35）、tok/s 依 M0 实测 | 旧版“盘读 ≤1GB/token”= 满 miss，是恒真指标；旧 DoD 数值互相矛盾 |
| 4 | M3 起即 **router-first**：先读 gate 算 top-8，只读命中专家 + 共享专家 | 逐层全读 = 233GB/token ≈ 4 分钟/token |
| 5 | 参考 logits 从“可选”升为 **M3 硬门槛**（路线 C） | 本地算不出 124B BF16 logits，没有参考就无法验收正确性 |
| 6 | 新增 §4.4 **易错点 checklist**（fla 硬导入、路由细节、swiglu_limit、RoPE 布局、KDA 参数…） | 都是“不报错但算错”的类型 |
| 7 | M0 增加：C: 盘测速、Triton 冒烟、llama.cpp `bailingmoe3` 源码核对 | 决定 Q4 放哪、路线 A 快路径是否存在、路线 B 是否只是“写转换器” |
| 8 | UMA 下 tier-1/tier-2 合并为“**RAM 专家 arena + LRU + 盘后端**” | iGPU 直接访问系统 RAM，无独立显存，两套 tier 无意义 |
| 9 | 新增 prefill 策略与 TTFT 指标 | T 个 token 几乎命中全部 512 专家，一次 prefill 可能扫全量 75GB |
| 10 | 量化命名统一为 **W4 g32（~75GB）**，不再写 “Q4_K_M” | Q4_K_M 是 GGUF 的格式名，自研格式不叫这个 |

---

## 1. 目标与非目标

### 1.1 总目标

在这台 Strix Halo 机器上，用自研轻量运行时把 **LLaDA3.0-Air-Preview 的 W4 量化版**跑起来：

- 权重分层：**RAM 专家 arena（GPU 池内约 31GB，LRU）→ 主机缓存（可选 mmap 页缓存）→ 行内/外置 SSD**
- **router-first**：每个 token 只读被路由到的 8 个专家 + 1 个共享专家；冷专家留在盘上
- 首期跑 **AR（自回归）**；**Self-Spec（BD 起草 + TVCE 校正头）** 作为 M6 可选
- 不依赖 NVIDIA / CUDA / FA3 / Marlin / AITER；Triton 不可用时不阻塞（纯 torch 兜底）

### 1.2 非目标（首期不做）

- 多并发服务、高吞吐调度（单请求即可）
- 1M 上下文 YaRN（先 32K 以内；首期 prompt ≤512 token）
- 视觉塔 / 图像输入（`model.visual.*` / `linear_proj.*` 忽略；M7 再做）
- SOLDIFF 先验（`p_head.*`）与 TVCE 校正头（`correction_head.*`）——AR 路径不用
- 训练 / 微调；不修改权重数值结构（只量化）

### 1.3 验收标准（DoD，v0.2）

| 维度 | 标准 |
|---|---|
| 正确性（小模型） | `tiny` 模型与 HF 原版前向逐元素对齐（max abs err < 1e-3，FP32 CPU） |
| 正确性（全量） | 路线 C 参考 logits 对拍：50 prompt × 200 token teacher-forced，**逐位置 top-1 一致率 ≥ 90%**，且平均 KL ≤ 0.15（采样温度下无明显乱码/复读） |
| 速度（AR） | 单请求 ≥ 2 tok/s；Q4 热层在 C: NVMe 且实测 ≥2.5GB/s 时目标 4 tok/s |
| 速度（prefill） | 512-token prompt 的 TTFT ≤ 60s（Q4，含扫盘） |
| 显存/内存 | GPU 侧峰值 ≤ 40GB、主机显式缓存 ≤ 16GB、系统 commit 峰值 ≤ 56GB（64GB 池留 8GB） |
| 盘读 | 稳态平均 ≤ 0.50GB/token（目标 0.35）；专家槽位命中率 ≥ 60%（目标 70%） |
| 可选 | Self-Spec 跑通后 tpf ≥ 2.0 |

---

## 2. 已知事实（2026-12-31 核对 config / README / modeling / 索引 / 本机）

### 2.1 模型（`config.json` 实测）

| 项 | 值 |
|---|---|
| 参数 | 124B 总参 / 5.5B 激活（底座 Ling-3.2-air） |
| 层 | 42 层；`layer_group_size=6` → 每 6 层 5 层 KDA + 1 层 Gated MLA（共 35 + 7）；`first_k_dense_replace=2`（前 2 层 dense，intermediate 6144） |
| 隐藏 | hidden 2560；`moe_intermediate_size 768`；32 heads，`head_dim 128` |
| MoE | 512 个路由专家 top-8（`n_group 8` / `topk_group 4`，sigmoid 路由，`expert_bias`，`norm_topk_prob`，`routed_scaling_factor 2.5`，`router_dtype fp32`）+ 1 个共享专家（intermediate 768）；**每专家 5,898,240 参数**（3×2560×768） |
| KDA | `no_kda_lora`、`short_conv_kernel_size 4`、`use_qk_norm`、`linear_silu`、`kda_safe_gate`、`kda_lower_bound -5.0` |
| MLA | `kv_lora_rank 512`、`qk_nope 128`、`qk_rope 64`、`v_head 128`、`rotary_dim 64`；**`llada3_mla_rope_semantics`: checkpoint `pair_interleaved` → runtime `half_split`** |
| SwiGLU 截断 | `expert_swiglu_limit_list` / `share_expert_swiglu_limit_list` 为逐层列表（后段层 >0），必须逐层套用 |
| 词表 | `vocab_size 157184`，`valid_vocab_size 157179`，mask token 156894；thinking 默认开 |
| 其他头 | `p_head.*`（SOLDIFF OrderPrior）、`correction_head.*`（TVCE）、`model.visual.*`（27 层 ViT）、`linear_proj.*` —— **AR 路径不用，可忽略** |
| 上下文 | 原生 256K；4× YaRN 可到 1M |
| 快照 | 24 分片：23×10.73GB + 1×2.86GB = **232.6GiB（249.8GB 十进制）**；索引 `model.safetensors.index.json`（5.7MB） |
| 官方推理 | SGLang fork `asahi/llada3_moe`：Linux + 4×FA3 GPU + TP4，`--llada3-fast ar|bd|self-spec` |
| 许可 | MIT |

**关键核对结论**

- **路由专家是每专家独立张量**：`model.layers.N.mlp.experts.{0..511}.{gate,up,down}_proj.weight` → 按专家粒度读盘可行 ✓
- **HF `modeling_llada3_moe_vl.py` 只有 AR**：forward-only + `GenerationMixin`；无 block_diffusion / soldiff / correction / generate 循环
- **KDA 依赖 `fla` 且是硬导入**：`fla.ops.simple_gla.*` 无 try/except；`fla.modules` / `fla.ops.kda` 缺则 `ImportError`；`q_len ≤ 64` 走 `fused_recurrent_kda`，`> 64` 走 `chunk_kda`；**无纯 torch 回退** → 自研项目需要 `fla_shim`
- **MoE forward**：HF 用 `nn.ModuleList` 512 个专家 + 逐专家循环（`moe_infer`），自研 runner 不要照搬，只调命中的 9 个

### 2.2 体积与 I/O 账（W4 g32：4bit 权重 + fp16 scale/32 权重 = 4.5bit）

| 项 | BF16 | W4 g32 |
|---|---|---|
| 每个路由专家（5.90M 参） | 11.8MB | 3.32MB |
| 20,480 个路由专家（120.8B 参） | 225GiB（241.6GB 十进制） | **68.0GB** |
| 非专家（嵌入/lm_head 0.80B + KDA/MLA ~2.4B + shared 0.24B + dense 0.09B + norm）≈ 3.5B | 7.0GB | 7.0GB（保留 BF16） |
| **整份** | **≈ 232.6GiB** | **≈ 75GB** |
| 每 token 满 miss 路由专家（8×40×3.32MB） | 3.77GB | **1.06GB** |
| 再加共享专家（40×3.32MB） | 0.47GB | 0.13GB |
| **每 token 满 miss 合计** | **4.24GB** | **1.19GB** |

**slot 预算（按 64GB 池）**：专家 arena 31GB → 31,000/3.32 ≈ **9,300 槽**（占 20,480 的 45%）；主机显式缓存 16GB → **4,800 槽**；合计 14,100 槽 = **理论覆盖 69%**，LRU 实际命中预计 **45–60%**（专家热度有偏，命中率可能更好）。
**盘读**：60% 命中 → 0.48GB/token；70% → 0.36GB/token。
**盘速决定上限**：T7 USB ~1GB/s → 0.48GB/token 时 I/O 上限 ~2.1 tok/s（太紧）；C: NVMe 若 3GB/s → 6 tok/s 上限，瓶颈回到算力/Python 调度。

### 2.3 现有软件资产

| 资产 | 状态 | 结论 |
|---|---|---|
| SGLang fork `asahi/llada3_moe` | Linux + FA3 + TP4；Hopper 快路径全带 `torch.version.cuda`/capability 条件 | 本机不可用；作 Self-Spec 参考实现来源 |
| HF `modeling_llada3_moe_vl.py` | 纯 torch AR 前向（MLA eager、MoE 纯 torch、视觉 SDPA 回退）；KDA 走 fla | **本项目基线代码** |
| SGLang Paged Experts | CUDA-only disk tier；ROCm 无实现 | 设计参照 |
| vLLM | 不支持 llada3；ROCm 仅主机内存 UVA 卸载 | 不用 |
| llama.cpp | 有 `bailingmoe3`（Ling-3.2-air 底座），不支持 llada3 | 路线 B 备选（M0 核对实现细节） |
| 本机既有 LLaDA2 工程 | `C:\Users\pamphile\LLaDA`（llada2_engine.py 等，自研 int4/int8 量化加载 + OpenAI 服务，venv-rocm） | 可借鉴：量化格式、服务壳、venv 复用 |

### 2.4 本机现状（M0 初查）

| 项 | 值 |
|---|---|
| 统一内存 | 64GB LPDDR5X（GPU 池 ~47GB 与 OS 可见 ~31.6GB 是同一块内存，按 64GB 记账） |
| C:（NVMe 系统盘） | 951GB，剩 ~113GB → 放 W4 75GB 可行但需清出 ≥20GB 余量（M0 测速） |
| D:（RTL9210 USB，exFAT） | 465GB，剩 ~116GB |
| **E:（Samsung T7 Shield 2TB USB SSD，exFAT）项目盘** | 1.81TB，剩 ~980GB；`E:\LLaDA3-ROCm\` |
| ROCm 环境 | ① `C:\Users\pamphile\AI\ComfyUI\venv`（py3.13.14, torch 2.13.0+rocm10.0.0, hip 7.15, 8060S, transformers 5.22.1, safetensors 0.8.0, einops, hf_hub 2.4.0）；② `C:\Users\pamphile\LLaDA\venv-rocm`（torch 2.11.0+rocm7.13） |
| Triton / fla | **两套环境均未安装**；`pip index versions triton` 在 Windows 无匹配发行版 → 见 M0 结论 |
| 工具链 | git 2.56 ✓ / gh（未登录）/ ollama ✓ / 既有 cmake+llvm-mingw+zig（在 `C:\Users\pamphile\LLaDA\toolchain`） |

---

## 3. 总体路线

### 路线 A（主线）：自研轻量栈 `llada3-rocm`

基于 Transformers + PyTorch ROCm，按“正确性 → 量化 → 分层 → Self-Spec”推进。Triton 不可用时全走纯 torch（kda_ref + torch 反量化 GEMM），慢但正确；Triton 可用时（Linux/WSL2 或后续 wheel）再换快路径。

- 优点：不碰 SGLang fork 的 Hopper 快路径；每层可单测；Windows 原生可跑
- 缺点：无 CUDA graph / Marlin / torch.compile（Windows ROCm 上 inductor 依赖 triton）

### 路线 B（备选/对冲）：给 llama.cpp 写 LLaDA3 转换器（AR only）

复用 `bailingmoe3` 底座 + Q4 + mmap 卸载（`-ot "exps=CPU"`）。**前置验证**：llama.cpp 的 bailingmoe3 是否实现 safe_gate/lower_bound、swiglu_limit、MLA head-wise gate、相同 RoPE 布局；若没有则是“改 llama.cpp 算子”，成本重估。已知坑：Strix Halo RoPE 配对 bug（issue #33079）。

### 路线 C（对照）：云机 4×H100/H20 或 4×MI300X，几小时

用官方 SGLang fork 对 50 条固定 prompt 导出 top-k logits 存 `bench/ref_logits/`。**M3 的硬门槛**。

---

## 4. 技术方案

### 4.1 目录规划

```
E:\LLaDA3-ROCm\                 # 项目根（不进 git）
├─ repo\                        # git 工作树（= GitHub blackinkvc/llada3-rocm）
│  ├─ README.md  requirements.txt  .gitignore
│  ├─ docs\PLAN.md  docs\M0_REPORT.md  docs\KEYS.md
│  ├─ probe\m0_probe.py  probe\disk_speed.py
│  ├─ src\llada3_rocm\...
│  ├─ bench\                    # 评测脚本与样例定义
│  └─ tests\
├─ weights\
│  ├─ hf_bf16\                  # 原版 24 分片（~233GiB）
│  ├─ meta\                     # config / modeling / index / tokenizer / chat_template
│  ├─ q4\                       # 自研 W4 g32 产物（~75GB）→ 优先放 C:（见 4.3）
│  └─ tiny\                     # 缩小随机权重（几十 MB）
├─ cache\paged_experts\         # 专家缓存/索引
├─ bench\{ref_logits,samples}\  # 参考 logits 与评测样例
└─ logs\
```

> venv 不新建；直接用 ComfyUI 的 ROCm venv 跑脚本，额外纯 python 包用 `pip install --target E:\LLaDA3-ROCm\.pylib` 挂 `PYTHONPATH`，不污染 ComfyUI 环境。
> 磁盘：BF16 233GB + W4 75GB + 缓存 20GB ≈ 330GB ≪ 980GB（E: 余量充足，但 W4 热层放 C: 更快）。

### 4.2 代码模块

| 模块 | 职责 |
|---|---|
| `probe/` | M0 探针（环境、磁盘测速） |
| `kda_ref.py` | 纯 torch KDA 参考（conv1d + L2 norm + safe gate + 递归状态更新），与 fla 对拍 |
| `fla_shim.py` | 替换 HF 代码里全部 fla 符号（`fused_recurrent_simple_gla` / `chunk_simple_gla` / `FusedRMSNormGated` / `ShortConvolution` / `prepare_*` / `tensor_cache`）→ 指向 kda_ref |
| `tiny.py` | 缩小 config 的随机模型（4 层/32 专家/hidden 512/vocab 4096），CPU FP32 对拍用 |
| `model/` | 从 HF `modeling_llada3_moe_vl.py` 裁剪的可改版本（保留原文件对照） |
| `weight_map.py` | 解析 index，核对键名/形状/每专家布局，产出 `docs/KEYS.md`；按 (shard, offset) 直接 pread 单专家 |
| `quantize.py` | 逐 shard 流式 W4 g32（对称，4.5bit）量化：路由专家 W4；其余保留 BF16；M3 跑通后可加 imatrix/GPTQ 校准 |
| `dequant.py` | 反量化：先 torch 参考版（`dequant -> F.linear`），Triton 可用时再写 fused GEMM |
| `expert_store.py` | 专家 arena（31GB）+ LRU + 盘后端（pread 3.3MB/专家，可选异步预取）；统计命中率/盘读 |
| `runner.py` | AR 解码循环：embed → 42 层（KDA 递归状态 + MLA KV）→ router-first MoE → lm_head → 采样 |
| `selfspec.py` | （M6）BD 起草 / 拒绝采样 / TVCE / SOLDIFF |
| `tests/` | 单测与对拍 |

### 4.3 关键设计决策（v0.2）

1. **统一内存预算（64GB 池）**：GPU 池 ≤40GB（非专家 7GB + 专家 arena 31GB + KV/state 0.4GB + 工作区 1.5GB）；主机显式缓存 ≤16GB；OS/余量 8GB。**不把 GPU 池与 OS 可见内存相加**。
   - KV 测算：7 层 MLA × 32K × (512+64) × 2B ≈ 0.26GB；KDA 状态 35 层 × 32 heads × 128×128 × 4B ≈ 73MB。
   - **UMA 简化**：iGPU 直接读系统 RAM，tier-1（GPU 槽位）/tier-2（主机行）物理上是同一层 → 实现为“RAM 专家 arena + LRU + 盘后端”；仍按 64GB 总量记账。
2. **Q4 存放**：W4 权重 75GB 优先放 **C: NVMe**（`C:\LLaDA3-ROCm\q4\`，M0 实测读速 ≥2.5GB/s 才值得）；E: 放 BF16 归档 + 冷专家导出的“冷层文件”。若 C: 空间紧张 → 热层（高频访问的层/专家）放 C:、冷层放 E:。
3. **KDA**：`fla` 不可用（Windows ROCm 无 Triton）→ 走 `kda_ref` + `fla_shim`；AR 解码时每层每 token 只做一次递归状态更新（便宜），prefill 顺序扫 T 步（首期限 T ≤ 512）。数值基准是 `kda_ref`；若后续上 Linux/WSL2 有 Triton，再与 fla 对拍。
4. **router-first**（M3 起强制）：每层先读 `mlp.gate.weight`（512×2560，BF16 2.6MB/层，常驻 0.1GB）算 top-8（fp32 路由 + expert_bias + 8 选 4 组 + norm + ×2.5），再只读命中专家 + 共享专家。BF16 流式 ≈ 4.24GB/token，W4 ≈ 1.19GB/token。
5. **量化**：W4 g32 对称（4.5bit）先求能跑；质量不达标再上 group 64、混精（KDA/MLA/嵌入/lm_head 保留 BF16/8bit）、校准（M3 可跑前向后做 GPTQ/imatrix 式缩放）。
6. **偏好存储布局**：按 (层, 专家) 独立张量直读；缓存层用索引表 + LRU；盘读用大缓冲 + 可选双缓冲预取（先 v0 同步）。
7. **exFAT 注意**：Windows 无 `O_DIRECT`；普通读即可（page cache 与显式 LRU 并存，显式 LRU 更可控）。热层尽量放 C: NTFS。
8. **Prefill 策略**：T 个 token 命中几乎全部专家 → 按专家聚合（expert-major：每层把 T 个 token 按专家桶分组，一个专家只读一次、算完即丢）→ 单次 prefill 扫盘 ≤ 一层全量（W4 1.7GB/层）；先做逐层循环，再加缓存复用。
9. **精度**：BF16 主干；归约/softmax/RMSNorm/router 用 FP32（跟随 HF 实现）。

### 4.4 易错点 checklist（“不报错但算错”）

- [ ] `fla` 硬导入必须被 `fla_shim` 完整替换（6 类符号，含 `tensor_cache` 装饰器）
- [ ] **路由**：sigmoid → 加 `expert_bias`（只影响选择）→ group-limited topk（8 组取 4 组、再取 top-8）→ 权重归一化（`norm_topk_prob`）→ × `routed_scaling_factor 2.5`；router 计算 FP32；`expert_bias` 不参与权重
- [ ] **SwiGLU 截断**：`expert_swiglu_limit_list` / `share_expert_swiglu_limit_list` 逐层 >0 值必须照 config 套用
- [ ] **MLA RoPE 布局**：checkpoint `pair_interleaved` → runtime `half_split`，加载时转换（或全程用 interleave 实现并核对）
- [ ] **KDA 参数**：`short_conv_kernel_size 4`（含左右 conv 权重 `q/k/v_conv1d_right`）、`kda_safe_gate`、`kda_lower_bound -5.0`、`no_kda_lora`、`use_qk_norm`、`linear_silu`、`A_log`/`dt_bias` 保持 fp32
- [ ] **q_len 分支**：HF 里 `≤64` 用 recurrent、`>64` 用 chunk；`kda_ref` 一律 recurrent 顺序算，需与 HF 分支等价
- [ ] **共享专家**：独立 MLP，输出**直接相加**（不乘路由权重）
- [ ] **lm_head**：`tie_word_embeddings false`；`valid_vocab_size 157179` 之外/特殊 token 的处理
- [ ] **tokenizer / chat_template**：thinking 默认开；官方采样 temp 1.0 / top_p 0.95 / top_k 20；greedy 用 temp 0
- [ ] 忽略 `p_head.*` / `correction_head.*` / `model.visual.*` / `linear_proj.*`（AR 文本路径不用）
- [ ] MLA `gated_attention`（`head_wise`）门控 + `use_mla_nope false` + `rotary_dim 64`

---

## 5. 里程碑（v0.2）

> 工期为业余投入估算，含 AI 辅助；每个里程碑有验收，不通过不进下一阶段。

### M0 环境探针（0.5–1 天）
- [x] E: 项目目录、git 仓库、GitHub 仓库
- [ ] C: / E: 顺序读写 + 3.3MB 随机读测速（`probe/disk_speed.py`）
- [ ] ROCm 环境确认（ComfyUI venv：torch 2.13.0+rocm10.0.0，8060S）+ `probe/m0_probe.py` 输出（bf16 GEMM TFLOPS、M=1 GEMM 延迟）
- [ ] Triton / fla 可用性结论（当前初查：未装、Windows 无 PyPI 发行 → 预计纯 torch 路线）
- [ ] 下载 meta 小文件到 `weights/meta/`
- [ ] 路线 B 核对：llama.cpp `bailingmoe3` 源码是否覆盖 safe_gate / swiglu_limit / MLA gate / RoPE 布局（半天）
- **验收**：`docs/M0_REPORT.md`；**决策门**：KDA 快路径/Triton 可用 ⇒ 路线 A 快路径；不可用 ⇒ 路线 A 纯 torch（kda_ref）+ 评估路线 B

### M1 小模型自洽（2–3 天）
- `tiny.py` 缩小模型 + CPU FP32 跑 HF 原版 forward 得参考
- 写 `kda_ref.py` + `fla_shim.py`；`tiny` 用 shim 跑通并与原版逐元素对齐（max abs err < 1e-3）
- 若 fla 可用：kda_ref vs fla 对拍
- **验收**：单测全绿；tiny greedy 生成 20 token 可复现

### M2 权重结构核对与读取器（3–5 天）
- 下载 2 个分片（10.7+10.7GB）到 E:；解析 index 产出 `docs/KEYS.md`
- 实测按 (shard, offset) pread 单个专家（3.3MB 级）延迟与吞吐
- **验收**：`weight_map.py` 能按层列键、按 (层,专家) 读出形状正确的张量

### M3 全量 AR + router-first 流式（1–2 周）
- 下载全量 BF16 到 `weights/hf_bf16/`（约 233GiB，需数小时）
- 实现 router-first 逐层流式（算完即丢）：BF16 4.24GB/token（E: 约 4–5s/token）
- **硬门槛**：路线 C 云机导出 50 prompt 的 top-k 参考 logits 到 `bench/ref_logits/`
- **验收**：与参考 logits 逐位置 top-1 一致率 ≥90%；生成 10 个连贯 token

### M4 W4 g32 量化（1–2 周）
- `quantize.py` 逐 shard 流式产出 `weights/q4`（~75GB，放 C:）
- 反量化（先 torch）验证单层误差，再跑 50 样例
- **验收**：top-1 一致率 ≥90%（对参考 logits）、KL ≤0.15；单 token 耗时显著下降

### M5 专家 arena + LRU + 盘后端（2–3 周）
- v0：Python 调度 + 显式 LRU + pread；v1：第 2 个 token 前完成
- 统计命中率/盘读/tok/s；套用 4.3 的统一内存预算
- **验收**：≤40GB GPU 侧 + ≤16GB 主机；≥2 tok/s；均盘读 ≤0.50GB/token（目标 0.35）；命中 ≥60%；连续 200 token 不崩；512-token prompt TTFT ≤60s

### M6（可选）Self-Spec（2–4 周）
- 从 SGLang fork 搬 BD 起草（BiKDA 块内双向）、拒绝采样、TVCE、SOLDIFF
- **验收**：tpf ≥2.0；与 AR 分布一致
- **状态（2027-01-01）✅**：完成 BD 起草（BiKDA 块内双向 conv + 正反扫描、MLA 块内双向）+ 因果验证与状态快照提交 + 贪心/采样拒绝采样；**未做** TVCE/SOLDIFF 校正头（贪心 48/48 与 AR 一致、采样拒绝采样单测精确还原目标分布，已满足验收）。42 层 width=8 稳态 **5.83 tok/s**、tpf **2.12**、hit 93.3%、峰值 36.4GB → `docs/M6_REPORT.md`

### M7（可选）视觉塔 / OpenAI 兼容接口
- **状态（2027-01-01）🟡 接口部分 ✅**：`src/llada3_rocm/server.py` + `probe/m7_serve.py` 实现 OpenAI 兼容服务
  （`/v1/models`、`/v1/chat/completions` 普通/SSE 流式、`reasoning_content` thinking 拆分、stop、top_k/top_p、
  可选 self-spec 引擎；`tests/test_m7_server.py` 13 passed）。42 层实测：启动 ~20s；贪心 "capital of France"→`Paris`
  （冷 6.3s / 暖 1.33s）；thinking 正确分离 reasoning/content；self-spec 暖态 3.9 tok/s tpf 2.5。
  注：近并列（top-2 gap≈0）时 self-spec 贪心可能与 AR 分叉（数值噪声，非 bug）。
  → `docs/M7_REPORT.md`
  **视觉塔（M13，2027-01-01）✅**：`src/llada3_rocm/vision.py` 实现 27 层 ViT + merger + linear_proj（bf16，GPU 0.88GB，
  首次图像请求懒加载 ~1.8s），服务器支持 OpenAI `image_url`（data URL / http / 本地路径）→ 图像预处理 → 视觉编码 →
  图像 embedding 散射 → 3-D M-RoPE → AR 解码；对拍官方 HF 视觉塔 cos 0.99986（features）/0.99990（投影后）。
  实测 512×512 红圆+蓝方块图：300 token prompt（256 图像 token）、141 token 回答、45.7s，描述完全正确。
  → `docs/M13_REPORT.md`

### M8（后续）多轮前缀状态缓存
- **状态（2027-01-01）✅**：`src/llada3_rocm/prefix_cache.py`——深拷贝 `TrackedCache` 每层状态（KDA 递推
  `[1,32,128,128]` fp32 + 3 个短卷积状态；MLA KV `[1,32,T,192]/[1,32,T,128]`），按 token id 前缀做 LRU
  （`entries=4` / `min_prefix=32` / 1200MB 预算）。`server.py` 的 AR 与 self-spec 路径均接入：请求开始时
  找最长完全相等前缀并克隆恢复，只 prefill suffix；每轮 prompt 后与结束各存快照；`usage` 加
  `prompt_tokens_details.cached_tokens`，`/v1/status` 加 `prefix_cache`。42 层多轮实测 TTFT 4.4s→1.5s（~3×），
  4 条快照 380MB；`tests/test_m8_prefix_cache.py` 6 项，回归 35 passed → `docs/M8_REPORT.md`

### M15（优化）decode 性能优化 · 第一轮：KDA 35 层 CUDA Graph
- **状态（2027-01-01）✅**：`stream_model.py` 为 35 个 KDA 层各捕获单 token decode 图（静态 rec/conv 状态缓冲，
  replay 前后 copy-in/out；`LLADA3_NO_KDA_GRAPH=1` 可关；capture ~1.9s，图池 +~2.7GB）。等价性：42 层贪心 12 token +
  前缀快照换绑后 6 token 与 eager 逐 token 完全一致，回归 73 passed。性能：attn_kda 60.95→41.16ms（1.74→1.18ms/层）；
  504+128 **5.79→7.55 tok/s**（last50 8.01），短 prompt 200 token **5.43→6.28 tok/s**；DoD 仍全 PASS（hit 92.7%、
  0.078 GB/token、GPU 峰值 38.2GB）。追加 M15c：`_dec_splits` 2→4（miss 读盘并行度，稳态 5.96→6.21 tok/s @150 tok）、
  最终 504+128 **7.71 tok/s**（last50 8.08）、200 token **6.43 tok/s**；M15b hit/miss 重叠等价但实测略慢，保留 opt-in。
  已否决：GEMV 内核重写、splits 调参、arena 256 槽（OOM）、GEMV 合并。→ `docs/M15_REPORT.md`

### M16（运维）运行资产迁到 C 盘 · 脱离移动硬盘
- **状态（2027-01-02）✅**：运行时不再依赖 E 盘——
  - `q4` 67.95GB 在 `C:\LLaDA3-ROCm\q4`；`tools/extract_nonexpert.py` 从 E 的 24 个 BF16 shard
    抽出非路由专家部分 **8.17GB / 1243 tensor**（跳过 61,440 个 routed expert）→
    `C:\LLaDA3-ROCm\weights\nonexpert\{model.safetensors,model.safetensors.index.json}`；
    `meta` 18MB → `C:\LLaDA3-ROCm\weights\meta`（index 恢复为全量版）。
  - `ShardedWeights` 改为 **shard 目录自带 index 优先**（否则回退 meta），`stream_model.py` / `vision.py`
    的 `DEFAULT_META_DIR`、`DEFAULT_SHARD_DIR` 指向 C。项目（repo/worktrees/.pylib/cache/logs）拷至
    `C:\LLaDA3-ROCm`，`git worktree repair`。
  - 验证：`probe/m15_equiv.py` token 序列与 E 路径完全一致（ARGMAX 2211）；`pytest -q tests` **73 passed**。
  - C 盘清理（全部移动不删除，Steam 除外）：Ollama 非 huihui-35B 的 22 manifests + 69 blobs **155.45GB**
    → `E:\ollama-archive`（C 只留 `huihui-qwen3.5-35b-a3b-abliterated` 两标签 21.17GB，`tools/archive_ollama_except.py`）；
    Steam 卸载并删残 84GB；`.herdsman`→`D:\herdsman`；`ComfyUI\output`→`D:\comfyui-output`；
    `Trae-CN`→`D:\Trae-CN`；旧 `LLaDA`→`E:\old-llada`；`AI\h3-image`→`E:\h3-image`；
    ComfyUI/zimage 保留 C。代码 HEAD `aa43369`（origin/dev）。

### M18（优化）decode 性能优化 · 第二轮：KDA 之外的瓶颈
- **状态（2027-01-01）✅**：`m18_host_profile.py` 定位 host 分段（sync 40.3ms、load 51.9ms 为大头）后逐项压缩，
  默认开：W4 GEMV `block_k=64, num_warps=1`（`LLADA3_GEMV_CFG`，expert_graph 25.2→21.5–22.3ms）、
  **MLA 7 层整层 decode CUDA Graph**（`LLADA3_NO_MLA_GRAPH=1` 可关，静态 KV cap128 翻倍、additive mask、snapshot 视图，
  attn_mla 7.79→~5.5–6.0ms）、RMSNorm 单 Triton kernel 快路径（`LLADA3_NO_RMSNORM_FAST=1`）、
  lm_head int8 行级量化 GEMV（仅 M=1，`LLADA3_NO_LMHEAD_W8=1`，3.67→1.87ms/步；top1 10/10、meanabs 0.011）。
  决策为 opt-in 默认关（实测否决）：gate/shared 辅助图（`LLADA3_MLP_AUX_GRAPH`，40 层 tour 15.3ms 反而更慢）、
  g_idx pinned（`LLADA3_GIDX_PIN`）、expert tail 融合（`LLADA3_EXPERT_TAIL_FUSE`）。
  端到端：200 token **6.43→6.70–6.74 tok/s**；504+128 **7.71→8.33 tok/s**（last50 8.56，TTFT 13.13s，hit 93.3%，
  0.071 GB/token，gpu_peak 38.62GB，host_peak 14.56GB，7 项 DoD PASS）。等价性：`m15_equiv` token 序列一致
  （LAST_LOGIT_MAX 24.25）；`m18_mla_equiv` ON/OFF token 一致，prefill logits 逐位一致；`pytest` 73 passed。
  → `docs/M18_REPORT.md`

### M19（量化+优化）非对称 W4 g32 + KDA W8 投影 + detokenize 修复
- **状态（2027-01-02）✅**：① **非对称 W4 g32（`w4g32_asym`）**：per-group 4-bit 零点（两枚/字节打包），scale 做 LS 复算 + ×{0.97..1.03}
  网格搜索取 MSE 最小；真实权重 SQNR 20.25→**22.18 dB（+1.94）**，swiglu 代理误差 0.1732→**0.1355**，体积仅 **+2.78%**
  （expert 3.318→3.410MB，`q4/` 64→66GB；`q4_sym_m18` 保留为旧格式备份）。GEMV 核新增 `ZOFF/ZPB` constexpr、解包核 `_unpack_g32_asym_kernel`。
  ② **KDA W8 投影**：35 层 KDA 的 6 个大投影（210 个 nn.Linear）改 int8 行级 + `_W8Linear`/`gpu_w8_gemv_row`
  （`LLADA3_NO_KDA_W8=1` 可关；单 token 快路径，prefill/self-spec 回退）；基准 4096×2560 125→44.2µs；固定 token 流 A/B 122.4→109.0ms
  （8.17→9.17 tok/s，−11%）；显存 38.10→35.90GB。③ **detokenize**：新增 `stable_decode` 去掉字节未齐时末尾 U+FFFD
  （生僻字/上下标不再变 FFFD）。端到端 504+128 **8.33→9.27 tok/s**（last50 8.97，TTFT 13.13→**11.37s**，gpu_peak 37.18GB，
  host_peak 11.44GB，hit 92.1%，0.087 GB/token，7 项 DoD PASS）；`pytest` **75 passed**。→ `docs/M19_REPORT.md`

### M20+（后续优化 · 2027-01-02；v2 详细计划）
- **状态 🚧 M20 ✅ / M21 ✅（窗口 1 完成），下一步 M22–M23（窗口 2）**：从 M19 的 9.27 tok/s 出发，分阶段推进（详见 **[docs/ROADMAP_M20.md](ROADMAP_M20.md)** v2：含缺口检查、WBS、决策门）：
  ✅ **M20 基线/测量**：timeline 剖析、固定流基准 `m20_bench`（106.58ms / 9.38 tok/s，w12 104.30ms）、
  **Gate A** asym vs sym 42 题（41/42 vs 42/42）→ 回退 **sym 为默认**（`q4_sym_m18`，alloc 35.90GB）、
  **Gate B** coverage@256=89.8% < 95% → 不剪枝、路由画像（每层 ~498/512 活跃、单(prompt,层)并集 66.6，98% ≤208 槽）、
  `RuntimeConfig` + init 22.6s 分项 → `docs/M20_REPORT.md` / `docs/M20_QUALITY.md`；
  ✅ **M21 prefill/TTFT**：grouped W4 GEMM（免解包）+ 异步 H2D + 读盘/计算流水 + arena 分拆 + 行数分桶；
  504-token prefill 预热 **6.25→3.6–3.9s**（冷 9.98→8.5s）；前缀缓存 `--prefix-checkpoint-every 64`
  （同 prompt TTFT 2.41→0.54s，多轮 31.4→3.11s）；decode 不变 106.58ms / 9.38 tok/s；门禁 pytest 79 / m5_accept 7/7 / m15_equiv 2211
  → `docs/M21_REPORT.md`；→ M22 驻留与显存（非专家减重、prompt 自适应驻留、arena 208→256）→
  M23 **单 token 整步 HIP Graph**（layer body 重构 + miss 零权重占位/回退）→ M24 I/O 流水 →
  M25（可选，质量门禁）REAP 式 512→256 剪枝以支持全驻留 → M26 kernel 融合/M=8 GEMM/argmax 融合/并发 batch →
  M27 self-spec（多 token）接图与原生 BD 模式评估 → M28 发布与文档。
  目标阶梯：M22 10–11 / M23 13–15 / M26 18–25 / M27 30–50 tok/s（60 不作硬承诺）。
  社区工作调研与借鉴标注统一记在 **[docs/COMMUNITY_REFS.md](COMMUNITY_REFS.md)**（R1–R16；当前未复制任何第三方代码）。

---

## 6. 风险登记表（v0.2）

| 风险 | 等级 | 表现 | 缓解 |
|---|---|---|---|
| Windows ROCm 无 Triton / fla 装不上 | **高（已基本确认）** | 无 KDA 快路径、无反量化 GEMM | `kda_ref` + torch 反量化兜底；把“上 WSL2/Linux 拿 Triton”列为可选升级；路线 B 对冲 |
| 64GB 池不够同时放 arena + 主机缓存 + OS | 中 | 系统换页/变慢 | 4.3 预算表硬执行：GPU ≤40、主机 ≤16、余量 8 |
| C: 空间不够放 W4 75GB（现剩 113GB） | 中 | 无法放 NVMe | 清空间；或热层放 C:（按层热度切）、冷层放 E:；M0 先测 C: 读速 |
| T7 USB SSD 慢/掉盘/exFAT | 中 | 盘读成瓶颈 | E: 只放归档与冷层；测速后定；关键产物双份 |
| W4 量化质量崩（专家 768 维） | 中 | 输出退化/复读 | g32→g64、混精（KDA/MLA/emb 保 BF16/8bit）、GPTQ/imatrix 校准、必要时 W5/W8 |
| PyTorch 纯 torch KDA 慢 | 中 | prefill 慢（decode 便宜） | 首期 prompt ≤512；`kda_ref` 向量化；必要时上 WSL2 用 Triton |
| prefill 扫盘 75GB | 中 | TTFT 高 | expert-major 预填充（每专家只读一次）；限制 prompt；缓存复用 |
| 量化/流式与参考对不齐无法定位 | 中 | 返工 | M1 tiny 逐层对拍 + M3 云机参考 logits |
| 无 CUDA graph / 无 torch.compile（Windows ROCm） | 中 | Python 调度开销压 tok/s | 手写紧凑解码循环、预分配 buffer、减少小 kernel；先正确后加速 |
| WSL/双系统路径与 exFAT 兼容 | 低 | Linux 侧 exFAT 性能/兼容问题 | 需要时热层放 NTFS 分区或在 WSL 内建 ext4 镜像 |

---

## 7. 立即行动（M0 清单）

1. [x] `E:\LLaDA3-ROCm\{weights,cache,repo,bench,logs}` 建目录
2. [x] `E:\LLaDA3-ROCm\repo` git init + GitHub 仓库 `blackinkvc/llada3-rocm`
3. [ ] `probe/disk_speed.py` 测 C: 与 E:（1GB 顺序写/读 + 64×3.3MB 随机读）
4. [ ] `probe/m0_probe.py` 用 ComfyUI venv python 跑，输出 `logs/m0_probe.json` → `docs/M0_REPORT.md`
5. [ ] 下载 meta 文件到 `E:\LLaDA3-ROCm\weights\meta\`：config.json、configuration_llada3_moe_vl.py、modeling_llada3_moe_vl.py、generation_config.json、model.safetensors.index.json、tokenizer.json、tokenizer_config.json、chat_template.jinja、processing_*.py、image_processing_*.py、llada3_moe_vl_utils*.py、special_tokens_map.json、preprocessor_config.json、LICENSE、README.md
6. [ ] 跑一次 `fla-core` / `triton` 安装探针（`pip install --target` 到项目目录，不污染 ComfyUI venv；记录是否可安装/可导入）
7. [ ] 路线 B 核对（llama.cpp `bailingmoe3` 源码）+ 记录

---

## 8. 参考链接

- 模型：https://huggingface.co/inclusionAI/LLaDA3.0-Air-Preview
- 配置：https://huggingface.co/inclusionAI/LLaDA3.0-Air-Preview/raw/main/config.json
- HF 前向实现：https://huggingface.co/inclusionAI/LLaDA3.0-Air-Preview/blob/main/modeling_llada3_moe_vl.py
- 官方 SGLang fork：https://github.com/AsaHIXx/sglang/tree/asahi/llada3_moe
- SGLang Paged Experts 文档：https://docs.sglang.io/docs/advanced_features/paged_experts
- SGLang AMD GPU 说明：https://docs.sglang.io/docs/hardware-platforms/amd_gpu
- fla：https://github.com/fla-org/flash-linear-attention
- 底座 Ling-3.2-air：https://huggingface.co/inclusionAI/Ling-3.2-air
- 社区工作/借鉴清单（R1–R11）：[COMMUNITY_REFS.md](COMMUNITY_REFS.md)
- 后续优化路线 M20+：[ROADMAP_M20.md](ROADMAP_M20.md)
- 会话交接单（新窗口入口）：[HANDOFF.md](HANDOFF.md)
