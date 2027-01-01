# M7 报告：OpenAI 兼容接口（文本，纯标准库）

> 日期：2027-01-01 ｜ 代码：`src/llada3_rocm/server.py`、`probe/m7_serve.py`、`tests/test_m7_server.py`
> 状态：**OpenAI 兼容 HTTP 服务 ✅**（文本 / 流式 SSE / thinking / stop / 贪心与采样 / 可选 self-spec 引擎）；**视觉塔未做**（图像输入返回 400）。

## 1. 做了什么

在 42 层流式运行时（M5 packed arena + 融合 GEMV + 每层 CUDA Graph + M6 self-spec）之上加了一层
OpenAI 兼容 HTTP 服务，让 Cherry Studio / OpenAI SDK / 任何 `base_url` 客户端可以直接对话。

**`src/llada3_rocm/server.py` 分两层：**

| 层 | 内容 |
|---|---|
| `ChatEngine`（模型侧） | 用模型自带 `chat_template.jinja`（jinja2 渲染，支持 `enable_thinking`、`tools` 文本透传、多轮 history）→ tokenize → token 流（AR 逐 token 或 M6 贪心 self-spec 每轮 `a+1` 个）；`TextStreamer` 把逐步解码的文本切成 OpenAI 风格 `reasoning_content`（`` 之前）+ `content` 增量；`stop` 字符串截断（含跨 token 前缀保持不泄漏）；采样 `pick_token`（temperature / top_k / top_p，`temp<=0` 或 `top_k=1` 为贪心）；引擎锁串行化（单请求模型）。 |
| `_Handler` / `make_server`（协议层） | 纯标准库 `ThreadingHTTPServer`：`GET /v1/models`、`GET /health`、`GET /v1/status`（stats 快照）、`POST /v1/chat/completions`（`stream=false` 普通 JSON；`stream=true` 时 SSE over chunked transfer，支持 `stream_options.include_usage`）；CORS 头；OpenAI 风格 400/404 错误体；客户端断开（BrokenPipe）时置 abort 标志提前停止生成。 |

**入口**：`probe/m7_serve.py`（等价于 `python -m llada3_rocm.server`，自动把 `src` 加进 `sys.path`）。

```powershell
cd E:\LLaDA3-ROCm\worktrees\dev
C:\Users\pamphile\AI\ComfyUI\venv\Scripts\python.exe probe\m7_serve.py --port 8080 --engine ar --thinking off
# 可选：--engine selfspec --width 8（仅贪心请求走 M6；非贪心自动回退 AR）
#       --thinking on（默认关闭，省时间；也可单请求 enable_thinking=true 覆盖）
#       --top-k 20 --top-p 0.95 --temperature 1.0（请求未给出时的默认采样参数）
```

服务先在 `stderr` 打印 `[serve] prebuilt ... expert graphs` / `[serve] init ...`，约 20s 后打印
`[serve] ready: http://127.0.0.1:8080/v1  model=llada3-air ...`。

**请求字段**：标准 `model / messages / stream / stream_options / max_tokens / max_completion_tokens /
temperature / top_p / stop / seed / tools / n(仅 1)`；扩展 `top_k`、`enable_thinking`（或
`chat_template_kwargs: {"enable_thinking": bool}`）、`llada3: {"engine": "ar"|"selfspec", "width": 8}`。
`usage` 里额外带 `tpf`（self-spec 的每 pass 生成 token 数）。角色 `developer` 自动映射为 `system`。

## 2. 实测（42 层，packed arena 208 槽/层，Windows ROCm gfx1151）

启动：`[serve] init ~20s`（含 42 层非专家物化 + 每层专家 CUDA Graph 预捕获），GPU 峰值 ~36GB。

| 场景 | 结果 |
|---|---|
| `GET /v1/models` / `/health` / `/v1/status` | 正常（`llada3-air`，stats 快照） |
| 贪心（`temperature=0`）"What is the capital of France? Answer in one word." | 冷首请求 6.32s → 输出 `Paris`（33+1 token，冷 arena 读盘 20.7GB）；第二个同请求 1.33s；**流式 == 非流式 逐字一致**，首 delta 1.17s |
| stop 字符串 | 提示 "Write the numbers 1 to 10 separated by spaces."，`stop=["5"]` → 输出 `'1 2 3 4 '` 在 5 之前截断 ✅ |
| `enable_thinking=true`（贪心）"What is 17 * 23? Think briefly, then answer." | 39 token / 9.89s：`reasoning_content='17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391'`，`content='391'`（`` 及之前全部进 reasoning，无标签泄漏）✅ |
| self-spec 引擎（`llada3.engine="selfspec"`，贪心）"List the first five prime numbers, separated by commas." | 暖态 23 token / 5.88s = **3.9 tok/s**，`tpf 2.50`；同题 AR 暖态 14 token / 3.88s = 3.6 tok/s |
| 采样（`temperature=0.6`，seed=1，默认 top_k 20 / top_p 0.95） | 正常返回，流式可用 |
| 错误路径 | `messages=[]` → HTTP 400 `{"error": {...}}`；未知路由 404 |

### 2.1 贪心 self-spec 与 AR 的“不一致”排查（重要，不是 bug）

同一道“列前五个质数”题，AR 贪心输出 `'2, 3, 5, 7, 11'`，self-spec 贪心输出
`'The first five prime numbers are 2, 3, 5, 7, and 11.'`。定位（`C:/LLaDA3-ROCm/m7_dbg.log`）：

```
ar step 0: amax=17  top3=[17, 678, 32] vals=[17.875, 17.875, 14.4375] gap=0.000000
selfspec rd0: verify0 amax=678 gap=0.125
```

首步 top-2（`17`="2" vs `678`="The"）在该量级 bf16 网格上**完全并列**（17.875 == 17.875，gap=0），
AR 的 32-token 整块 prefill 与 self-spec 的 31-token prefill + 8-token verify 块的 fp32 累加顺序不同，
舍入噪声（≤0.125）把 argmax 翻到了另一边。两个都是有效的“贪心”续写；随后从第二个 token 起序列自然分叉。
此前 M6 在 “The capital of France is” 上 48/48 完全一致（决断位 margin 大）。结论：

- self-spec 验证逻辑正确，但 **bf16 级别近并列时贪心结果可能与 AR 不同**；
- 因此服务端默认 `--engine ar`；`selfspec` 作为可选引擎（贪心请求有效，非贪心自动回退 AR，因拒绝采样路径不含 top_k/top_p 过滤）。

## 3. 测试

`tests/test_m7_server.py`（13 项，纯 python / 无需权重加载，`3.6s` 全过）：
- `pick_token`：贪心（temp≤0 或 top_k=1）、top_k 掩码、top_p 仅保留 nucleus；
- `split_thinking`：无标签提前保持、部分标签（`<`、`</th`）不泄漏、闭合标签后切分；
- `stop_cut` / `safe_len` / `TextStreamer`：stop 前缀扣留、命中 stop 截断、正常全量输出；
- `render_prompt`：thinking 开关的模板结尾（开=以 `<role>ASSISTANT</role>\n` 结尾，关=以 `...` 结尾）、多轮 + `developer→system` + content 列表扁平化、image_url 报 400 语义；
- HTTP 契约（假引擎 + 真 `ThreadingHTTPServer` 随机端口）：`/health`、`/v1/models`、非流式（content / reasoning_content / usage）、流式 SSE（chunked、`delta` 累积、finish_reason、include_usage 空 choices chunk、`[DONE]`）、错误码 400/404。

回归：`pytest tests/test_m7_server.py tests/test_m6_selfspec.py tests/test_m5_resident.py tests/test_quant.py -q`（见提交日志）。

## 4. 已知限制 / 后续方向

- **视觉塔未做**：图像/视频 content 直接 400；`tools` 仅按模板文本透传（不解析 `tool_calls` 结构化字段）。
- **单请求串行**：第二个并发请求会先收到 SSE `: queued` 注释后等待引擎锁（单卡 64GB 池放不下两份状态）。
- **每轮请求独立 prefill**：无前缀缓存（KDA 递推状态无法回卷），多轮长对话每轮都要重新 prefill（504-token 约 13s）；后续可做“按轮快照 KDA/MLA 状态 + 最长公共前缀复用”。
- **采样只有 temperature / top_k / top_p / seed**，无 repetition_penalty / logit_bias；self-spec 采样（拒绝采样）未接 top_k/top_p，服务端非贪心一律走 AR。
- **Cherry Studio 接入**：新增 provider（OpenAI 兼容），Base URL `http://127.0.0.1:8080/v1`，API Key 任意非空，模型 `llada3-air`；速度约 3.5–6 tok/s（自投机在决断 prompt 上 ~5.8），较长回答需要等；thinking 关闭时响应更快。
