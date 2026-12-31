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
