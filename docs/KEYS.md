# KEYS.md — LLaDA3.0-Air-Preview 权重结构与键名（来自 index.json，2026-12-31）

> 来源：`weights/meta/model.safetensors.index.json`（62,683 张量 / 24 分片 / 232.6 GiB）
> 用途：`weight_map.py`、`expert_store.py`、加载器过滤规则的依据。**分片内的张量形状尚未读取**（M2 下载分片后补）。

## 1. 全局

```
model.word_embeddings.weight        # [157184, 2560]  (待 M2 确认形状)
model.norm.weight                   # [2560]
lm_head.weight                      # [157184, 2560]  (tie_word_embeddings=false)
model.layers.{0..41}.*              # 42 层
model.visual.*                      # 27 层 ViT（331 张量）      ← AR 文本路径忽略
linear_proj.{0,2}.{weight,bias}     # 视觉投影                    ← AR 文本路径忽略
p_head.{gate_up,norm,score}.weight  # SOLDIFF OrderPrior          ← AR 忽略
correction_head.*                   # TVCE 校正头（12 张量）      ← AR 忽略
```

## 2. 层类型分布（index 实测）

| 层号 | MLP | 注意力 |
|---|---|---|
| 0, 1 | dense：`mlp.{gate,up,down}_proj.weight` | KDA |
| 2–4, 6–9, 12–16, 18–22, 24–28, 30–34, 36–40（其余 35 个 MoE 层） | MoE | KDA |
| **5, 11, 17, 23, 29, 35, 41** | MoE | **Gated MLA** |

## 3. KDA 层（35 层；共 17 个 attention 键 + 2 norm）

```
model.layers.N.input_layernorm.weight
model.layers.N.post_attention_layernorm.weight
model.layers.N.attention.A_log            # fp32 保留
model.layers.N.attention.dt_bias          # fp32 保留
model.layers.N.attention.b_proj.weight    # beta
model.layers.N.attention.f_proj.weight    # forget gate
model.layers.N.attention.g_proj.weight    # output gate
model.layers.N.attention.q_proj.weight
model.layers.N.attention.k_proj.weight
model.layers.N.attention.v_proj.weight
model.layers.N.attention.o_proj.weight
model.layers.N.attention.o_norm.weight
model.layers.N.attention.q_conv1d.weight  / q_conv1d_right.weight
model.layers.N.attention.k_conv1d.weight  / k_conv1d_right.weight
model.layers.N.attention.v_conv1d.weight  / v_conv1d_right.weight
```

> 注意有 `*_conv1d` 与 `*_conv1d_right` 两套卷积权重（短卷积核 4，BiKDA 用），AR/BD 各用哪一套看 `modeling_llada3_moe_vl.py` 的 `LLaDA3MoeKimiDeltaAttention`。

## 4. Gated MLA 层（7 层；6 个 attention 键 + 2 norm）

```
model.layers.N.attention.q_proj.weight
model.layers.N.attention.kv_a_proj_with_mqa.weight
model.layers.N.attention.kv_a_layernorm.weight
model.layers.N.attention.kv_b_proj.weight
model.layers.N.attention.dense.weight       # 输出投影
model.layers.N.attention.g_proj.weight      # head-wise 门控（gated_attention）
```

## 5. MoE（40 层，每层 512 路由专家 + 1 共享专家）

```
model.layers.N.mlp.gate.weight                       # router [512, 2560]
model.layers.N.mlp.gate.expert_bias                  # [512]（只影响选择）
model.layers.N.mlp.shared_experts.{gate,up,down}_proj.weight
model.layers.N.mlp.experts.{0..511}.gate_proj.weight  # [768, 2560]
model.layers.N.mlp.experts.{0..511}.up_proj.weight    # [768, 2560]
model.layers.N.mlp.experts.{0..511}.down_proj.weight  # [2560, 768]
```

- 路由专家张量数：40 × 512 × 3 = **61,440**（其余张量 1,243 个）
- **每专家独立张量** → 直接按 (shard, offset) 读单个专家的 3 个张量

## 6. 体积速算

| 项 | BF16 | W4 g32（4.5bit） |
|---|---|---|
| 单个专家（5,898,240 参） | 11.8 MB | 3.32 MB |
| 全部路由专家（20,480 个，120.8B 参） | 225 GiB | 68.0 GB |
| 其余全部（~3.5B 参，含视觉/p_head/correction） | 7.0 GB | 7.0 GB（保 BF16） |
| 合计 | 232.6 GiB | ~75 GB |

## 7. 实测核对（2026-12-31，分片 1 真实 header + 读取器验证）

分片 1（`model-00001-of-00024.safetensors`，10.00 GiB，2336 张量：BF16×2315、F32×21）包含层 0–2 全部、层 3 的前 123 个专家，以及非层张量：

| 类别 | 张量数 | 体积 | 备注 |
|---|---|---|---|
| 层 0–3 路由专家 | 1903 | 6.97 GiB | 层 2 完整 512 专家 + 层 3 前 123 个（每人 3 张量） |
| `model.visual.*` | 329 | 0.77 GiB | ViT，AR 路径忽略（与 index 的 331 相差 2 个在别的分片） |
| 层 0–3 attention | 64 | 0.47 GiB | 每层 16 个键（KDA） |
| dense/共享专家/路由 | 11 | 0.19 GiB | 含层 2 的 gate/expert_bias/共享专家 |
| `lm_head.weight` / `model.word_embeddings.weight` | 各 1 | **804.8 MB** | BF16 `[157184, 2560]` |
| correction_head / p_head / linear_proj | 16 | 0.05 GiB | AR 忽略 |

**实测形状（与 config 完全一致）**：

```
layer 0/1 (dense KDA):
  attention.A_log             F32  [32]
  attention.dt_bias           F32  [4096]
  attention.b_proj.weight     BF16 [32, 2560]        # beta 低秩
  attention.f_proj.weight     BF16 [4096, 2560]
  attention.g_proj.weight     BF16 [4096, 2560]
  attention.q/k/v_proj.weight BF16 [4096, 2560]      # 4096 = 32 heads × 128
  attention.o_proj.weight     BF16 [2560, 4096]
  attention.o_norm.weight     BF16 [128]
  attention.{q,k,v}_conv1d.weight        BF16 [4096, 1, 4]
  attention.{q,k,v}_conv1d_right.weight  BF16 [4096, 1, 3]   ← HF AR modeling 不用（BiKDA 专用）
  mlp.{gate,up}_proj.weight   BF16 [6144, 2560];  mlp.down_proj.weight BF16 [2560, 6144]

layer 2 (MoE KDA):
  mlp.gate.weight             BF16 [512, 2560]       # router
  mlp.gate.expert_bias        F32  [512]
  mlp.shared_experts.{gate,up}_proj.weight BF16 [768, 2560]; down [2560, 768]
  mlp.experts.{0..511}.{gate,up}_proj.weight BF16 [768, 2560]  # 3.93 MB
  mlp.experts.{0..511}.down_proj.weight      BF16 [2560, 768]  # 3.93 MB
```

**读取器实测**（`src/llada3_rocm/weights.py`，E: 盘 exFAT，页缓存偏热）：
- 单个专家张量 3.93MB：读 1.6ms（热页缓存）；8 专家×3 张量 = 24 次读共 152ms（约 620 MB/s）
- 21MB 的 `q_proj`：7.5ms；805MB 的 embedding / lm_head：约 0.31s
- 数值 sanity：专家 `std≈0.028`，embedding `std≈0.019`，`lm_head std≈0.028`（bf16 正常范围）

> 结论：**每专家独立张量、单张量 seek 读**在真实 shard 上成立；`*_conv1d_right` 只在双向（BiKDA/BD）路径使用，HF 的 AR `modeling_llada3_moe_vl.py` 只加载 `{q,k,v}_conv1d`。

## 8. 分片 2 / 3 实测核对（2026-12-31 晚）

- **shard 2**（10.00GiB，2717 张量）：层 3 剩余 389 个专家（层 3 合计 512：shard 1 的 123 + shard 2 的 389）+ 层 3 norm/gate/shared + **层 4 完整**（KDA MoE，512 专家）。层 3/4 键结构与层 2 完全一致（KDA 16 键 + 2 norm + gate[512,2560] + expert_bias F32[512] + shared 3 张量 + 专家 512×3）。
- **shard 3**（10.00GiB，2710 张量）：层 4 最后 4 个专家 + **层 5（首个 Gated MLA）完整** + 层 6 前 376 个专家。

**层 5（MLA）实测形状（与 `LLaDA3MoeMultiLatentAttention` 完全对应，`use_qkv_bias=False` 无 bias）**：

```
layer 5 (MoE Gated MLA):
  attention.q_proj.weight               BF16 [6144, 2560]   # 32 heads × (128 nope + 64 rope)
  attention.kv_a_proj_with_mqa.weight   BF16 [576, 2560]    # kv_lora 512 + rope 64
  attention.kv_a_layernorm.weight       BF16 [512]          # RMSNorm over kv_lora
  attention.kv_b_proj.weight            BF16 [8192, 512]    # 32 heads × (128 k_nope + 128 v)
  attention.dense.weight                BF16 [2560, 4096]   # o_proj（命名为 dense）
  attention.g_proj.weight               BF16 [32, 2560]     # head_wise sigmoid gate
  （无 q_a/q_b/q_a_layernorm：q_lora_rank=None；无 A_log/dt_bias/conv1d：非 KDA）
```

MLA 层共 6 个 attention 键 + 2 norm + 与 MoE 层相同的 gate/shared/专家；层 5 张量总数 1549 = 512×3 + 4(mlp) + 2(norm) + 6(attn) + 1?（实为 512×3=1536 + gate 2 + shared 3 + norms 2 + attn 6 = 1549 ✓）。

## 9. 运行时开关（M20.5：`RuntimeConfig`）

> 定义在 `src/llada3_rocm/runtime_config.py`（单一开关表 `SWITCHES`），`StreamingLLaDA3.__init__` 开头一次性解析成
> `self.rc`（`RuntimeConfig`，frozen dataclass）；`stream_model.py` 不再散读 `os.environ`。环境变量仍完全兼容，
> 布尔值接受 `1/true/yes/on`。`RuntimeConfig.table()` 可重新生成本表。`rt.rc.diff_from_defaults()` 看本进程改了哪些开关。

| 字段 | 环境变量 | 默认 | 说明 |
|---|---|---|---|
| `lm_head_w8` | `LLADA3_NO_LMHEAD_W8` | 开（`=1` 关闭） | lm_head int8 行级 GEMV（M18c） |
| `kda_w8` | `LLADA3_NO_KDA_W8` | 开（`=1` 关闭） | KDA 6 个投影 int8 行级（M19） |
| `nonexpert_w8` | `LLADA3_NO_NONEXPERT_W8` | 开（`=1` 关闭） | dense L0–1 MLP + 40 个 shared expert int8 行级（M22.1） |
| `adaptive_residency` | `LLADA3_NO_ADAPTIVE_RESIDENCY` | 开（`=1` 关闭） | prompt 自适应驻留：新近度加权填槽 + 固定/弹性分区（M22.2） |
| `residency_fixed` | `LLADA3_RESIDENCY_FIXED` | `96` | 每层固定集专家数（decode 不淘汰；M22.2） |
| `residency_recent` | `LLADA3_RESIDENCY_RECENT` | `32` | 新近度权重覆盖的 prompt 末尾 token 数（M22.2） |
| `prefill_w4_gemm` | `LLADA3_NO_PREFILL_W4_GEMM` | 开（`=1` 关闭） | prefill 专家 grouped W4 GEMM（M21.2；关闭回退解包+linear） |
| `arena_split` | `LLADA3_NO_ARENA_SPLIT` | 开（`=1` 关闭） | packed arena 每层独立分配（M21.2b） |
| `rmsnorm_fast` | `LLADA3_NO_RMSNORM_FAST` | 开（`=1` 关闭） | 单 Triton kernel RMSNorm 快路径（M18） |
| `kda_graph` | `LLADA3_NO_KDA_GRAPH` | 开（`=1` 关闭） | 35 个 KDA 层逐层 decode 图（M15） |
| `mla_graph` | `LLADA3_NO_MLA_GRAPH` | 开（`=1` 关闭） | 7 个 MLA 层逐层 decode 图（M18b） |
| `mlp_aux_graph` | `LLADA3_MLP_AUX_GRAPH` | 关（`=1` 开启） | gate / shared expert 逐层图（M18a，opt-in） |
| `gidx_pin` | `LLADA3_GIDX_PIN` | 关（`=1` 开启） | 专家图 slot 索引 pinned 暂存（M18a，opt-in） |
| `miss_overlap` | `LLADA3_MISS_OVERLAP` | 关（`=1` 开启） | hit 专家 GEMV 与 miss 读盘重叠（M15b，opt-in） |
| `expert_tail_fuse` | `LLADA3_EXPERT_TAIL_FUSE` | 关（`=1` 开启） | 加权求和 + shared 融进专家图（M18a，opt-in） |
| `dec_splits` | `LLADA3_DEC_SPLITS` | `4` | decode miss 读盘每条记录的拆分份数 |
| `read_workers` | `LLADA3_READ_WORKERS` | `8` | q4 读盘线程池 worker 数 |
| `gemv_cfg` | `LLADA3_GEMV_CFG` | `64:1` | 专家图内 Triton W4 GEMV 配置 `block_k:num_warps` |

M21 新增的 prefill 相关开关（若存在）同样登记在 `runtime_config.py` 的 `SWITCHES` 里并在本表追加。
