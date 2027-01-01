# M19：量化质量（非对称 W4 g32）+ KDA W8 投影 + detokenize 修复

> 日期：2027-01-02
> 环境：Windows + ROCm（Radeon 8060S / gfx1151，64GB 统一内存，GPU 池 ~47GB），Python `C:\Users\pamphile\AI\ComfyUI\venv`
> 相关文件：`src/llada3_rocm/quant.py`、`src/llada3_rocm/stream_model.py`、`src/llada3_rocm/server.py`、
> `tools/requant_q4.py`、`probe/m19_*.py`、`tests/test_quant.py`、`tests/test_m5_resident.py`、`tests/test_m7_server.py`

M19 对应三条需求：① 把纯 W4 g32 量化做得更精细（对标 k-quant 给关键层提精度）；② 继续提高 decode tok/s；③ 修流式 detokenize 把生僻字/上下标输出成 U+FFFD 的 bug。

## 1. 量化：非对称 per-group（`w4g32_asym`）

### 1.1 动机核对

评测里说的「纯 W4 g32、输出层和 embedding 没留高精度保护」对我们只有一半成立：

| 部分 | 精度 | 说明 |
|---|---|---|
| 40 层 routed experts（512×3 矩阵） | **4-bit** | 占 W4 总量 66GB/69GB，是唯一被 4-bit 压缩的部分 |
| embedding / lm_head | bf16 / int8 行级 | embedding bf16 常驻；lm_head 自 M18 起 int8 行级量化（top1 10/10） |
| 首 2 层 dense + KDA/MLA 注意力 + shared expert + gate | bf16（KDA 大投影 M19 起 int8 行级） | 非专家包 5.6GB 全部常驻 GPU，未做 4-bit |

所以真正的质量损失来自 **routed experts 的 4-bit 对称 g32**。k-quant 的做法是给关键层/关键张量提 bit；我们受显存与盘读带宽约束不能给专家加 bit（+2 bit ≈ +50% 体积与 miss 读盘），
可在**不增加位宽、只加 0.4% 字节**的前提下改量化规则本身：把对称（零点固定 0）换成**非对称（带 per-group 零点）**。

### 1.2 格式

- 每 group=32 权重：无符号 4-bit 码 `q∈[0,15]`，`x ≈ (q − zp) × scale`。
- `zp` 为 4-bit 整数，两两打包进 1 字节（低 nibble 为偶数 group）；`scale` 仍 fp16。
  每行 `zmin` 字节数 = `ceil((cols/32)/2)`：768 列 40 字节、2560 列 12 字节；每专家 +92,160 字节。
- 量化求解：初值 `scale=(max−min)/15`、`zp=round(−min/scale)`，再做 1 轮最小二乘复算 scale，
  并在 `{0.97, 0.985, 1.0, 1.015, 1.03}` 上网格搜索取 MSE 最小（`pack_matrix_asym`，因 zp 已定，x 的均值偏移被吸收）。
- 记录布局：`packed → scales → zmin`；`expert_bytes` 3,317,760 → **3,409,920（+2.78%）**，`q4/` 64GB → **66GB**。
- `make_layout(fmt="w4g32_asym")` 写入 `meta.json:"format"`；旧 sym 布局字段与字节数不变（sym 兼容，`zpb=0` 走原核）。
- GPU 路径：解包 kernel `_unpack_g32_asym_kernel`；GEMV `_w4_gemv_kernel` 新增 `ZOFF`、`ZPB` constexpr（`ZPB>0` 走 `w=(q−z)*sc`）。
  实测 GPU 解包与 CPU `unpack_matrix_asym` 逐位一致；GEMV vs 解包后 F.linear maxdiff ≤ 0.0156。

### 1.3 质量（真实权重 L2 e0 / L20 e7 / L41 e511，gate+down）

| 方案 | 平均 SQNR ↑ | swiglu 代理误差 ↓ |
|---|---|---|
| 对称 g32（M5 起原格式） | 20.25 dB | 0.1732 |
| **非对称 g32（M19 采用）** | **22.18 dB（+1.94 dB）** | **0.1355（−22%）** |
| 对照：对称 g64 | 19.33 dB | — |
| 对照：对称 g32 + scale clip 搜索 | 21.20 dB | — |
| 对照：非对称 g16 | 23.74 dB | 未采纳（体积会到 g16 的 scales 翻倍，且 kernel/带宽改动大） |

选 g32 非对称的理由：+1.94 dB 的收益接近把组大小减半的一半，但只多 2.8% 体积（读盘带宽几乎不变）；同时保持 g32 的 kernel 结构与现有 packed arena 布局兼容。

### 1.4 重灌与替换

`tools/requant_q4.py --layers 2-41 --fmt w4g32_asym --force`（`--device cuda` 量化后写盘），40 层耗时 **737s（27 exp/s）**，
`C:\LLaDA3-ROCm\q4` 已替换为新格式（66GB）；旧 sym 备份在 `C:\LLaDA3-ROCm\q4_sym_m18`（64GB，可删以回收空间）。

## 2. 提速：KDA 35 层 6 个大投影改 int8 行级（KDA W8）

### 2.1 做法

- 35 个 KDA 层的 `q/k/v/f/g/o_proj` 共 **210 个 `nn.Linear`**，在 `materialize_nonexperts` 后、图捕获前用
  `quantize_w8_rowwise` 转为 int8 权重 + per-row fp32 scale，替换为 `_W8Linear`（`_install_kda_w8_projections`，耗时 0.04s）。
- 新增 Triton kernel `gpu_w8_gemv_row`（row-per-program，`BLOCK_K` 静态循环，最后 `sum(acc)*scale` 输出 bf16）。
  块配置：`rows>=k` 用 `(block_k=512, num_warps=2)`，否则 `(256, 4)`。
- 仅单 token decode（`x` cuda、bf16、`shape[-1]==k` 且 `numel()==k`）走 W8 GEMV；prefill / self-spec / vision 回退 `dequant→F.linear`。
  开关：`LLADA3_NO_KDA_W8=1`。
- 踩坑：快路径最初多加了 `not torch.is_grad_enabled()`，而初始化时图捕获在 grad 开启下调用，导致 630 次调用全走回退、
  泄漏 136 个 bf16 张量约 2.2GB → 显存峰值叠加后崩溃。去掉该条件后 fast 630 / fallback 0，显存 38.10→35.90GB（随后新 q4 下 36.66GB）。

### 2.2 算子基准（`probe/m19_kda_w8_bench.py`，冷读，14 矩阵轮转）

| 形状（out×in） | bf16 F.linear | W8 row GEMV | 带宽 |
|---|---|---|---|
| 4096×2560 | 125 µs | **44.2 µs**（bk512 nw2） | 237 GB/s |
| 2560×4096 | 143.6 µs | **57.6 µs**（bk256 nw4） | — |
| 32×2560 | ~48 µs | ~48 µs（无收益，未用） | — |

### 2.3 端到端

固定 token 流 A/B（`probe/m19_fixed_ab.py`：同一组已记录 token id 重放，消除贪心首 token 翻转带来的漂移；旧 sym q4）：

| 配置 | avg ms | tok/s | tail50 |
|---|---|---|---|
| OFF | 122.44 | 8.17 | 8.39 |
| **ON（KDA W8）** | **109.0** | **9.17** | — |

即约 −11%、+1.0 tok/s；GPU 队列 prof 中 `attn_kda` 42 → 30.25ms。
（机器状态波动大：新 q4 下同探针两次为 115.65ms/8.65 与 102.97ms/9.71、tail50 10.06。）

## 3. detokenize 修复（`server.py`）

- 根因：`Tokenizer` 是 BPE + ByteLevel，生僻字如「螯₈⁺₂」被拆成多个字节碎片 token。旧 `TextStreamer` 每步对累积 ids 做
  `decode`，字节未凑齐时末尾产生 U+FFFD，并被永久发出（M17 评测中 K1 两次各 17 个）。
- 修复：新增 `stable_decode(tokenizer, ids)`——decode 后把末尾的 U+FFFD `rstrip` 掉；多字节字符在字节补齐的下一步整字发出。
  `TextStreamer._flush` 改用它。
- 测试：`tests/test_m7_server.py` 新增 `_ByteTok` + `test_text_streamer_holds_back_split_utf8_char`（逐字节 push「螯₈⁺₂ ok」，
  断言 delta 不含 U+FFFD、拼回原文）。
- 真实服务验证：`/v1/chat/completions` stream=true 请求原样输出「螯₈⁺₂ HgS」，SSE 原始字节与 `reasoning_content` 中 U+FFFD 计数均为 **0**。

## 4. 端到端验收（`probe/m5_accept.py --new 128`，新 asym q4 + 全开 + KDA W8）

`_m19_accept_final.json`：

| 指标 | M18 | **M19** |
|---|---|---|
| 504+128 tok/s（127 步） | 8.33（120.1ms） | **9.27（avg 107.9ms，median 104.8，min 78.2，max 366.7）** |
| last50 | 8.56 | 8.97（111.4ms） |
| prefill 504 | 13.13s | **11.37s** |
| init | 22.2s | 22.8s |
| gpu_alloc / peak | 38.10 / 38.62GB | 37.05 / 37.18GB |
| host_peak | 14.56GB | 11.44GB |
| hit rate | 93.3% | 92.07% |
| GB/token | 0.071 | 0.087 |
| DoD 7 项 | PASS | 全 PASS（TTFT≤60s、≥2 tok/s、≤0.5/≤0.35 GB/tok、hit≥0.60、GPU≤40、host≤16） |

生成的短文开头从 M18 的 "Paris.\n\nThe preceding text..." 变为 "Paris. The runtime described in the passage is designed to run..."，
是量化格式变化导致贪心边界翻转（量化变了、logits 变化属预期），内容仍切题、无复读。

等价性 / 回归：
- 新 q4 + KDA W8：`probe/m15_equiv.py` 的 `TOKENS1 [13,198,32,3782,42669,198,33,5402,6778,198,34,5187]`、
  `TOKENS2 [264,5248,198,35,3516,354]`、`ARGMAX 2211`、`LAST_LOGIT_MAX 24.25` 与 M15/M18 完全一致——量化格式与 KDA W8
  在这组固定探针上没有改变任何贪心 token。
- 单测 `test_triton_unpack_matches_reference`（含 asym GPU=CPU 逐位）、`test_asym_pack_roundtrip_and_gain` 通过。
- `test_resident_q4_matches_streaming_q4`：resident 路径现在会做 KDA W8 而 streaming 不会，logits 最大差 0.828（token 一致）。
  该用例只验缓存策略，已在用例里 `LLADA3_NO_KDA_W8=1` 固定两边同为 bf16 投影，重新 **bit-exact 通过**。
- `pytest -q tests`：**75 passed**（247s）。

## 5. 开关与文件

| 项 | 默认 | 关闭方式 |
|---|---|---|
| 非对称 W4 g32（`q4/` 数据格式） | 开（`meta.json format=w4g32_asym`） | 旧 sym 备份 `q4_sym_m18` |
| KDA W8 投影（210 个） | 开 | `LLADA3_NO_KDA_W8=1` |
| detokenize 末尾 U+FFFD 回落 | 开（始终） | — |

新增工具/探针：`tools/requant_q4.py`、`probe/m19_kda_w8_bench.py`、`probe/m19_fixed_ab.py`。

## 6. 剩余瓶颈（约 108ms/步）

| 项 | 量级 | 说明 / 下一步 |
|---|---|---|
| moe_rest（host） | ~103 ms | Python 调度分散；需要每层整图或减少 sync |
| miss_host / 盘读等待 | ~52 ms（~51 miss/步仍） | hit 92% → 剩余 8% miss 读 0.087GB/token，已被计算部分掩盖 |
| attn_kda（35 层） | ~30 ms | KDA W8 后；图内仍有 6 GEMV + conv + recurrent，可考虑融合 |
| expert_graph | ~21.5 ms | 64:1 GEMV 配置 |
| lm_head + argmax | ~3.8 ms | 可融合 argmax 与 W8 |

下一步候选：① 每层 MoE 整图（把 gate/shared/expert 图合并成每层一张，减少 40 次 sync 与 host 调度）；② 对 KDA 内 projection 之外的
小算子（conv、gating）做融合；③ 若对质量还要再进一步，可评估非对称 g16（SQNR 再 +1.5 dB，代价是 scales/zmin 体积 +~15%）。
