# M13：LLaDA3-Air 视觉塔（图像输入）实现报告

> 日期：2027-01-01
> 环境：Windows + ROCm（Radeon 8060S，64GB 统一内存），Python `C:\Users\pamphile\AI\ComfyUI\venv`
> 相关文件：`src/llada3_rocm/vision.py`（新增）、`src/llada3_rocm/stream_model.py`、`src/llada3_rocm/server.py`、
> `probe/m13_vision_check.py`、`tests/test_m13_vision.py`

## 1. 做了什么

按 checkpoint 的 `vision_config`（`qwen3_moe_vit`：27 层、hidden 1152、16 头、intermediate 4304、patch 16、
temporal_patch 2、spatial_merge 2、out 4608、pos_embed 2304×1152、`disable_merger_proj=True`、无 deepstack）
实现视觉塔并接入 OpenAI 兼容服务：

1. **图像预处理**（复刻 `image_processing_llada3_moe_vl.py`）
   - `smart_resize`（factor 32、min 4096、max 可配）；PIL BICUBIC 缩放 → 1/255 → CLIP mean/std 归一化 →
     复制成 2 帧 → patchify 成 `[P, 3*2*16*16=1536]`，`grid_thw = (1, H/16, W/16)`。
   - `image_token_count(grid) = T*H*W/4`（LLM 侧 token 数）。
2. **视觉编码器 `VisionTower`**（`vision.py`，bf16，GPU 0.88GB）
   - `patch_embed`：线性层等价 Conv3d（权重 reshape `[1152,1536]`）；
   - `fast_pos_embed_interpolate`：pos_embed 双线性插值（顺序与官方一致）；
   - 2D 视觉 RoPE（`rot_pos_emb`，head_dim 72 → 36 维频率拼接成 72 维）；
   - 27 × (LayerNorm → qkv → 16 头非因果注意力 → proj → 残差 → LayerNorm → GELU(tanh) MLP → 残差)；
     **注意力用显式 fp32 `matmul + softmax`**（ROCm 的 SDPA 在 seq_len=16 等小视觉形状上会报
     `hipErrorInvalidValue`，手写 fp32 数值更稳且实测很快）；
   - merger：对每个 patch token 做 LayerNorm(1152)，再 2×2 拼接成 4608（`disable_merger_proj=True` 无 fc）；
   - `linear_proj`：`Linear(4608→2560) → GELU → Linear(2560→2560)`。
   - 权重从 `E:/LLaDA3-ROCm/weights/hf_bf16/model-00001-of-00024.safetensors` 的 `model.visual.*` /
     `linear_proj.*`（333 个张量）读取，**懒加载**（首次图像请求，实测服务内 1.8s）。
3. **文本侧融合**
   - `expand_image_placeholders`：把模板输出的 `<|vision_start|><|image_pad|><|vision_end|>` 展开为
     `<|vision_start|>` + image_pad × `T*H*W/4` + `<|vision_end|>\n`（与官方 processor 一致）；
   - `compute_mrope_positions`：单序列版 `get_rope_index`，输出 `[3, T]`（T/H/W 三通道）与下一个文本位置；
     图像 token 走体对角线布局（`t+2*t_idx`、`h+t_idx-(H-1)//2`、`w+t_idx-(W-1)//2`），
     文本 token 三通道同值、从前面最大 T 坐标 +1 继续；
   - `StreamingLLaDA3.forward_step` 新增 `inputs_embeds=` 与 `position_ids=`（3-D M-RoPE）；
   - `ChatEngine._ar_tokens_mm`：prefill 用 `inputs_embeds` + M-RoPE，随后逐 token AR 解码（每步三通道同位置递增）。
4. **HTTP 服务（`server.py`）**
   - 支持 OpenAI 多模态 `content` 列表：`text` + `image_url`（`data:image/...;base64,...`、`http(s)`、
     本地路径；视频仍不支持 400）；
   - `image_url` → `load_image_from_source` → `preprocess_image` → `VisionTower` → embedding 散射到
     `<|image_pad|>` 位置；token 数与视觉输出数量不一致时 400；
   - 含图像的请求**强制 AR 引擎**、**跳过前缀缓存**（KV 依赖像素，token id 不含图像信息）；
   - 新增 CLI `--vision-max-pixels`（默认 `1_000_000`，官方上限 4,194,304 对应 ~4096 token 太慢）；
     单请求可用 `llada3.vision_max_pixels` 覆盖；
   - 请求体上限 32MB → 128MB（base64 图片）；`/v1/status` 增加 `vision` 字段。
   - **Cherry Studio 直接可用**：在对话里附图片即可（OpenAI 兼容 `image_url`）。

## 2. 正确性对拍（`probe/m13_vision_check.py`）

同一份预处理输入（64×64 + 96×64 两张图，共 40 patches / 10 个合并 token）分别跑本实现与官方
`LLaDA3MoeVisionModel` + `linear_proj`（同一 BF16 权重；官方注意力替换为同样的显式 fp32 注意力以绕开 ROCm SDPA）：

| 输出 | max_abs | mean_abs | rel_l2 | cosine |
|---|---|---|---|---|
| vision features `[10, 4608]` | 0.0781 | 0.00287 | 0.0167 | **0.999862** |
| 投影后 `[10, 2560]` | 0.0078 | 0.00092 | 0.0142 | **0.999900** |

差异来自 27 层 BF16 累积舍入（官方把 rope 后 q/k 转回 bf16 再算注意力，本实现全程 fp32 注意力），量级符合预期。

## 3. 端到端实测（42 层全量，`/v1/chat/completions`，thinking off，temperature 0.2）

| 测试 | prompt tokens | 生成 tokens | 墙钟 | 结果 |
|---|---|---|---|---|
| 512×512 白底红圆 + 右下蓝方块：问形状与颜色 | 300（256 图像 + 44 文本） | 141 | 45.7s | ✅ 正确：巨大红色圆形居中、蓝色正方形叠加在其右下角、纯白背景 |
| 512×512 淡黄底绿三角形：问背景/中间形状颜色 | 303（256 图像） | 11 | 7.9s | ✅ 正确：淡黄色背景、绿色三角形 |
| 256×256 深灰底黄圆（SSE 流式） | 97（64 图像） | 3 | 3.9s | ✅ 流式正常，回答「黄色圆形。」 |

- 首次图像请求懒加载视觉塔 ~1.8s（0.88GB）；预热后 256 图像 token 的 prefill 约数秒，解码仍 ~4.5 tok/s。
- 视觉塔常驻后整机 GPU 占用约 35.8GB，仍在 64GB 统一内存预算内。
- 已知限制：仅图像（无视频）；多轮带图每轮重新编码（前缀缓存对该请求关闭）；`selfspec` 引擎不支持图像请求
  （自动回退 AR）；图像分辨率由 `--vision-max-pixels` 控制（默认 100 万像素 ≈ 1000 token）。

## 4. 测试与回归

- `tests/test_m13_vision.py`（6 项）：`smart_resize`/预处理形状、占位展开、M-RoPE 位置（文本/图像/尾部/不匹配报错）、
  OpenAI 内容拆分与 nudge 跳过、HTTP `vision_max_pixels` 参数、带图模板渲染。
- `tests/test_m7_server.py` 原有“image 必须 400”断言改为断言模板占位；全套 `pytest tests/ -q` 结果见项目日志。

## 5. 复现

```bash
# 视觉塔对拍（需要 GPU；约 10s）
cd /e/LLaDA3-ROCm/worktrees/dev
PYTHONPATH=src /c/Users/pamphile/AI/ComfyUI/venv/Scripts/python.exe probe/m13_vision_check.py

# 服务启动后发图片请求（服务进程已在 18080 运行时）
cd /c/Users/pamphile/WorkBuddy/spaces/2026_12_05_18-28-08
python _m13_image_test.py circle "描述这张图片：图中有什么形状和颜色？" 160
```
