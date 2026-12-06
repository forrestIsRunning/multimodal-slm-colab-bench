# Colab 多规模多模态模型双轨基准（<7B / 7B–21B / 24B–35B）

> **实验性质声明**：本报告共涵盖 **16 组真实端到端模型部署与评测实验**（12 组 `NVIDIA L4`、4 组 `Tesla T4`）。延迟（TTFT / TPOT）、并发吞吐（tok/s）、显存水位（MiB）与六维能力得分采集自 Google Colab 实测。六维目标样本量为 150 题，评分附 95% Bootstrap 置信区间（$B=1000$）。原始逐题日志保存在 [`results/`](./results/) 目录中可供复核。

---

## 1. 实验拓扑与 Colab 多实例并发编排架构

通过 `google-colab-cli` 的会话隔离在 Colab GPU 节点部署 SGLang / vLLM 并运行双轨评测。

```mermaid
flowchart TD
    orch["本地并发编排器"] --> bundle["六维冻结评测集"]
    bundle --> gpu0["NVIDIA L4"]
    gpu0 --> eval["双轨压测与评测"]
    bundle --> gpu1["Tesla T4"]
    gpu1 --> eval["双轨压测与评测"]
    orch --> q4bundle["149题评测包"]
    q4bundle --> q4["Qwen4 L4节点"]
    q4 --> eval
    eval --> out["帕累托科学报表"]
```

### 参数规模、GPU 与冻结评测包

- **实测规模分布**按总参数量统计为 `<7B` 1 组、`7B–21B` 12 组、`24B–35B` 3 组。
- **GPU 配置分布**为 12 组 `NVIDIA L4`、4 组 `Tesla T4`。同档 GPU 可以执行多组配置。
- **冻结评测包**的目标为 150 题，采用 `seed=42` 分层抽样，包含静态图片、6 帧视频序列、16kHz 单声道 WAV 音频及 `openai/whisper-tiny` 转写稿。

![Pareto Frontier](./assets/pareto_frontier.svg)

---

## 2. 参评模型矩阵与实测资源画像

| 实验 Run ID | 家族 | 模型 Checkpoint | 架构范式 (总参 / 激活) | 引擎 & 精度 | GPU 卡型 | 启动耗时 | 就绪 / 结束时显存 (MiB) |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `qwen4_35b_a3b_vllm_w4a16` | **Qwen** | `JRamirez-UAB/Qwen4-35B-A3B-GPTQ-W4A16-g64-MTP-32-48GB` | Hybrid GDN+QSA MoE + 20B Disk-Engram (35.0B / 3.0B) | `VLLM` · `W4A16-GPTQ` | L4 | 343.3s | 18858 / 19952 |
| `kimi_vl_a3b_vllm_fp8` | **Kimi** | `moonshotai/Kimi-VL-A3B-Thinking-2506` | Sparse MoE (16.4B / 2.8B Active) + MoonViT (16.41B / 2.8B) | `VLLM` · `FP8-Online` | L4 | 335.8s | 19246 / 19946 |
| `qwen35_9b_vllm_fp8` | **Qwen** | `RedHatAI/Qwen3.5-9B-FP8-dynamic` | Hybrid Gated-DeltaNet + Attention (9.65B / 9.65B) | `VLLM` · `FP8-Dynamic` | L4 | 120.2s | 18278 / 18952 |
| `qwen3_vl_8b_sglang_fp8` | **Qwen** | `Qwen/Qwen3-VL-8B-Instruct-FP8` | Dense Early-Fusion + RadixAttention (8.77B / 8.77B) | `SGLANG` · `FP8` | L4 | 47.6s | 19833 / 22218 |
| `qwen3_vl_8b_vllm_fp8` | **Qwen** | `Qwen/Qwen3-VL-8B-Instruct-FP8` | Dense Early-Fusion + DeepStack + MRoPE (8.77B / 8.77B) | `VLLM` · `FP8` | L4 | 250.5s | 17828 / 19450 |
| `qwen3_vl_4b_sglang_bf16` | **Qwen** | `Qwen/Qwen3-VL-4B-Instruct` | Dense · DeepStack + MRoPE (4.44B / 4.44B) | `SGLANG` · `BF16` | L4 | 50.1s | 19130 / 20970 |
| `qwen3_vl_8b_vllm_bf16` | **Qwen** | `Qwen/Qwen3-VL-8B-Instruct` | Dense Early-Fusion (Unquantized Baseline) (8.77B / 8.77B) | `VLLM` · `BF16` | L4 | 155.3s | 18572 / 20042 |
| `gemma4_12b_vllm_fp8` | **Gemma** | `RedHatAI/gemma-4-12B-it-FP8-Dynamic` | Unified Encoder-Free Omni (Img+Vid+Aud) (11.96B / 11.96B) | `VLLM` · `FP8-Dynamic` | L4 | 175.3s | 19088 / 19338 |
| `gemma4_26b_a4b_vllm_w4a16` | **Gemma** | `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` | Sparse MoE · shared and routed experts (25.81B / 3.8B) | `VLLM` · `W4A16-AWQ` | L4 | 338.1s | 19824 / 20208 |
| `mistral_small32_24b_vllm_w4a16` | **Mistral** | `jeffcookio/Mistral-Small-3.2-24B-Instruct-2506-awq-sym` | Dense · Pixtral vision encoder (24.01B / 24.01B) | `VLLM` · `W4A16-AWQ` | L4 | 145.3s | 20256 / 21420 |
| `minicpm_o26_8b_vllm_fp8` | **MiniCPM** | `openbmb/MiniCPM-o-2_6` | Omni End-to-End (Vision + Video + Audio) (8.1B / 8.1B) | `VLLM` · `BF16` | L4 | 100.2s | 19044 / 21468 |
| `gemma4_e4b_vllm_w4a16` | **Gemma** | `axteam/gemma-4-E4B-it-AWQ-4bit` | Dense omni with per-layer embeddings · 4.5B effective (8.0B / 4.5B) | `VLLM` · `W4A16-AWQ` | L4 | 165.3s | 19042 / 19564 |
| `glm46v_flash_vllm_w4a16_t4` | **GLM** | `cyankiwi/GLM-4.6V-Flash-AWQ-4bit` | Dense vision-language (10.29B / 10.29B) | `VLLM` · `W4A16-AWQ` | T4 | 97.8s | 11491 / 12733 |
| `minicpm_v45_8b_vllm_awq_t4` | **MiniCPM** | `openbmb/MiniCPM-V-4_5-AWQ` | Dense + 3D-Resampler 96x Video Compression (8.7B / 8.7B) | `VLLM` · `AWQ-INT4` | T4 | 255.9s | 11485 / 13381 |
| `qwen3_vl_8b_vllm_awq_t4` | **Qwen** | `OpenTensorLab/Qwen3-VL-8B-Instruct-W4A16-AutoRound-AWQ` | Dense Early-Fusion (T4 Free-Tier INT4) (8.77B / 8.77B) | `VLLM` · `AWQ-INT4` | T4 | 188.1s | 10915 / 12231 |
| `gemma4_e4b_vllm_w4a16_t4` | **Gemma** | `axteam/gemma-4-E4B-it-AWQ-4bit` | Dense omni with per-layer embeddings · 4.5B effective (8.0B / 4.5B) | `VLLM` · `W4A16-AWQ` | T4 | 190.7s | 12561 / 12653 |

---

## 3. Track A：系统推理性能实测（TTFT / TPOT / 并发吞吐）

表中 `—` 表示阶段缺失或无有效测量。

测试负载：统一走 `/v1/chat/completions` SSE 流式协议，输入 `768×768` 高频结构化图文（每次请求独立生成图像以规避假性缓存命中），统计客户端实测首字延迟 `TTFT`、每输出 Token 解码延迟 `TPOT` 及不同并发度（`c = 1, 4, 8, 16`）下的输出吞吐。

![Concurrency Scaling](./assets/concurrency_scaling.svg)

### 3.1 核心服务性能对比表

| 模型与引擎配置 | GPU | 单流 TTFT P50 / P95 (ms) | 单流 TPOT P50 (ms/tok) | c=1 吞吐 (tok/s) | c=4 吞吐 (tok/s) | c=8 吞吐 (tok/s) | c=16 吞吐 (tok/s) | 峰值请求率 (req/s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | L4 | 2606.9 / 2704.9 | 133.28 | 6.3 | 17.1 | 24.3 | 24.5 | 0.26 |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | L4 | 275.4 / 1365.3 | 14.97 | 50.4 | 110.7 | 154.1 | 202.9 | 2.11 |
| **Qwen3.5-9B (vLLM FP8 · L4)** | L4 | 300.2 / 306.3 | 46.19 | 20.5 | 69.9 | 116.8 | 176.3 | 1.84 |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | L4 | 282.9 / 286.1 | 38.95 | 24.1 | 78.2 | 123.0 | 176.2 | 1.83 |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | L4 | 338.4 / 340.9 | 33.85 | 27.0 | 84.6 | 131.2 | 181.4 | 1.89 |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | L4 | 175.8 / 179.1 | 33.23 | 28.8 | 93.4 | 156.8 | 229.2 | 2.39 |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | L4 | 304.7 / 307.8 | 61.26 | 15.7 | 52.5 | 90.0 | 109.1 | 1.14 |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | L4 | 162.6 / 165.9 | 59.15 | 16.6 | 57.0 | 111.6 | 180.6 | 1.88 |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | L4 | 343.7 / 351.2 | 79.66 | 12.1 | 40.1 | 80.9 | 80.9 | 0.84 |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | L4 | 1069.0 / 1073.6 | 53.02 | 15.7 | 37.6 | 53.8 | 53.4 | 0.58 |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | L4 | 361.6 / 367.4 | 56.81 | 16.7 | 56.9 | 97.1 | 151.5 | 1.58 |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | L4 | 235.8 / 241.0 | 79.35 | 12.3 | 47.0 | 88.8 | 89.0 | 0.93 |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | T4 | 1380.5 / 1426.7 | 79.32 | 11.0 | 31.2 | 41.5 | 41.5 | 0.43 |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | T4 | 732.4 / 752.8 | 65.33 | 13.9 | 42.7 | 63.5 | — | 0.67 |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | T4 | 953.1 / 955.5 | 61.06 | 14.3 | 41.5 | 57.9 | — | 0.60 |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | T4 | 429.4 / 461.1 | 93.68 | 10.4 | 29.7 | 64.7 | 67.6 | 0.70 |

### 3.2 视觉分辨率预算与多轮前缀缓存（Prefix Cache / RadixAttention）消融实测

![Ablation Speedup](./assets/ablation_speedup.svg)

| 模型与引擎配置 | 384p TTFT P50 (ms) | 768p TTFT P50 (ms) | 1280p TTFT P50 (ms) | 1024p 首轮冷启动 TTFT (ms) | 第 2–4 轮缓存命中 TTFT (ms) | 缓存加速比 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | 3836.8 | 9357.3 | 18718.3 | 4155.1 | 1243.2 | **3.34×** |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | 326.8 | 955.7 | — | 447.2 | 103.8 | **4.31×** |
| **Qwen3.5-9B (vLLM FP8 · L4)** | 312.1 | 917.5 | 2004.6 | 468.4 | 200.6 | **2.34×** |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | 306.4 | 1066.3 | 4406.4 | 574.4 | 120.6 | **4.76×** |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | 388.4 | 1257.0 | 2866.2 | 603.2 | 100.8 | **5.98×** |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | 236.2 | 584.2 | 1693.9 | 340.4 | 88.1 | **3.86×** |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | 358.6 | 1081.3 | 2161.7 | 543.8 | 146.3 | **3.72×** |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | 424.5 | 426.6 | 472.1 | 174.0 | 136.1 | **1.28×** |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | 782.3 | 695.4 | 969.6 | 350.7 | 173.4 | **2.02×** |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | 1272.5 | 4133.1 | 5724.5 | 1776.1 | 145.9 | **12.18×** |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | 213.8 | 1113.7 | 2127.1 | 470.4 | 125.0 | **3.76×** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | 504.1 | 504.0 | 524.4 | 246.8 | 174.1 | **1.42×** |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | 1330.0 | 5424.9 | 21681.5 | 3190.0 | 167.3 | **19.07×** |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | 625.2 | 2639.5 | 5723.6 | 1058.3 | 140.9 | **7.51×** |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | 1144.8 | 3426.8 | 8948.8 | 1965.4 | 248.9 | **7.89×** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | 1355.9 | 1413.0 | 1411.2 | 433.4 | 186.0 | **2.33×** |

---

## 4. Track B：统一六维多模态能力评测（含视频理解、原生音频、GUI 屏幕定位）

评测目标为 **150 道冻结题目**（每维度 25 题）。统一温度 `temperature=0.0`，报告均值与 `[95% Bootstrap CI]`。
1. **跨学科综合推理 (`MMMU`)**：`MMMU/MMMU` 验证集（计算机、数学、物理、生物、经济、电子工程原理图与多选推理）。
2. **视觉数学思维链 (`MathVista`)**：`AI4Math/MathVista` (`testmini`，几何证明、函数曲线与数值计算)。
3. **高密度文字与图表 (`OCRBench`)**：`echo840/OCRBench`（自然场景文字、财报票据 KIE、手写与公式识别）。
4. **GUI 屏幕元素定位 (`ScreenSpot` — 必测 Agent 项)**：`rootsautomation/ScreenSpot`（Windows/macOS/Web/iOS/Android 真实截图，同时考察 **Icon 图标控件** 与 **Text 文本按钮** 的归一化 `[0,1000]` 点击坐标落框率 `Point-in-BBox`）。
5. **多帧时序视频理解 (`TaskMeAnything-VideoQA` — 必测视频项)**：`weikaih/TaskMeAnything-v1-videoqa-2024`（真实内嵌 MP4 视频均匀抽帧时序推理，覆盖人物并发动作识别、空间位移方向、3D 旋转与动态关系变化）。
6. **音频多模态理解 (`MMAU + VoiceBench` — 必测音频项)**：`gamma-lab-umd/MMAU-test-mini`（声学事件、音乐结构与副语言推理）+ `hlt-lab/voicebench`（语音 STEM 问答）。原生支持 `input_audio` 的全模态模型（如 `Gemma-4-12B-it`、`MiniCPM-o-2.6`）直接端到端输入 16kHz WAV 波形；仅视觉语言架构的模型记原生得分为 `0.0% (N/A)`，并在 4.3 节单独列出 `Whisper-tiny + VLM` 级联流水线对照分。

- **Qwen4-35B-A3B (vLLM W4A16 · L4)** 使用 149 题评测包修订版（MMMU 24 题）。与原始 150 题归档相比，共有 20 条同 ID 的 MMMU 清单记录和 25 个同名媒体文件内容不同。图表保留该组实测结果，能力分数仅供描述性比较，逐题配对比较限于同一归档。
- **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** 为 T4 兼容性实验。原生音频编码器遇到 BF16/FP16 类型不匹配，随后 ASR 级联请求也未成功。该行保留已测服务性能与视觉得分。

![6-Dim Capability](./assets/capability_6dim_grouped.svg)

### 4.1 六维能力总榜（Accuracy % 及 95% Bootstrap 置信区间）

| 模型与引擎配置 | MMMU | MathVista | OCRBench | GUI 屏幕定位 | 视频时序理解 | 原生音频理解 | **五维视觉+视频+GUI均分** | **六维全模态均分** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | 50.0% `[33,71]` | 68.0% `[52,84]` | 92.0% `[80,100]` | 96.0% `[88,100]` | 88.0% `[76,100]` | 0.0% *(非原生)* | **78.80%** | **65.67%** |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | 48.0% `[28,68]` | 76.0% `[60,92]` | 88.0% `[72,100]` | 92.0% `[80,100]` | 56.0% `[36,76]` | 0.0% *(非原生)* | **72.00%** | **60.00%** |
| **Qwen3.5-9B (vLLM FP8 · L4)** | 40.0% `[20,60]` | 60.0% `[44,80]` | 96.0% `[88,100]` | 92.0% `[80,100]` | 68.0% `[48,84]` | 0.0% *(非原生)* | **71.20%** | **59.33%** |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | 48.0% `[28,68]` | 60.0% `[40,80]` | 92.0% `[80,100]` | 92.0% `[80,100]` | 64.0% `[44,80]` | 0.0% *(非原生)* | **71.20%** | **59.33%** |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | 40.0% `[24,60]` | 56.0% `[36,76]` | 84.0% `[68,96]` | 92.0% `[80,100]` | 68.0% `[48,84]` | 0.0% *(非原生)* | **68.00%** | **56.67%** |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | 32.0% `[16,52]` | 64.0% `[44,84]` | 88.0% `[76,100]` | 92.0% `[80,100]` | 60.0% `[40,80]` | 0.0% *(非原生)* | **67.20%** | **56.00%** |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | 40.0% `[20,60]` | 56.0% `[36,76]` | 88.0% `[76,100]` | 92.0% `[80,100]` | 56.0% `[36,76]` | 0.0% *(非原生)* | **66.40%** | **55.33%** |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | 64.0% `[48,84]` | 56.0% `[36,76]` | 72.0% `[52,88]` | 72.0% `[52,92]` | 64.0% `[44,80]` | 76.0% `[60,92]` | **65.60%** | **67.33%** |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | 52.0% `[32,72]` | 52.0% `[32,72]` | 76.0% `[60,92]` | 68.0% `[48,84]` | 64.0% `[44,84]` | 0.0% *(非原生)* | **62.40%** | **52.00%** |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | 52.0% `[32,72]` | 64.0% `[44,84]` | 84.0% `[68,96]` | 36.0% `[20,56]` | 36.0% `[16,56]` | 0.0% *(非原生)* | **54.40%** | **45.33%** |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | 36.0% `[20,56]` | 68.0% `[48,84]` | 84.0% `[68,96]` | 24.0% `[8,40]` | 52.0% `[32,72]` | 72.0% `[56,88]` | **52.80%** | **56.00%** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | 44.0% `[24,64]` | 60.0% `[40,76]` | 80.0% `[64,96]` | 4.0% `[0,12]` | 48.0% `[28,68]` | 48.0% `[28,68]` | **47.20%** | **47.33%** |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | 44.0% `[28,64]` | 68.0% `[52,88]` | 84.0% `[68,96]` | 88.0% `[72,100]` | 76.0% `[60,92]` | 0.0% *(非原生)* | **72.00%** | **60.00%** |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | 40.0% `[20,60]` | 56.0% `[36,76]` | 84.0% `[68,96]` | 76.0% `[56,92]` | 76.0% `[56,92]` | 0.0% *(非原生)* | **66.40%** | **55.33%** |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | 40.0% `[20,60]` | 52.0% `[32,72]` | 88.0% `[76,100]` | 92.0% `[80,100]` | 52.0% `[32,72]` | 0.0% *(非原生)* | **64.80%** | **54.00%** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | 48.0% `[28,68]` | 44.0% `[28,64]` | 76.0% `[60,92]` | 4.0% `[0,12]` | 48.0% `[28,68]` | 0.0% *(非原生)* | **44.00%** | **36.67%** |

### 4.2 必测专项深潜 A：GUI 屏幕元素定位细粒度拆解（Icon 图标 vs. Text 文本 & 归一化中心误差）

| 模型与引擎配置 | 总体命中率 (Point-in-BBox) | Text 文本组件命中率 | Icon 图标控件命中率 | 预测点距真值中心平均 L2 误差 (归一化屏幕占比) | 平均生成 Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | **96.0%** | 100.0% | 92.3% | 0.0145 (~1.5% 屏宽) | 265.1 |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0187 (~1.9% 屏宽) | 72.1 |
| **Qwen3.5-9B (vLLM FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0442 (~4.4% 屏宽) | 35.1 |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0414 (~4.1% 屏宽) | 23.6 |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0448 (~4.5% 屏宽) | 23.5 |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | **92.0%** | 100.0% | 84.6% | 0.0629 (~6.3% 屏宽) | 22.7 |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0446 (~4.5% 屏宽) | 23.6 |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | **72.0%** | 91.7% | 53.9% | 0.1106 (~11.1% 屏宽) | 21.5 |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | **68.0%** | 83.3% | 53.9% | 0.1227 (~12.3% 屏宽) | 21.7 |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | **36.0%** | 41.7% | 30.8% | 0.1531 (~15.3% 屏宽) | 38.9 |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | **24.0%** | 8.3% | 38.5% | 0.2602 (~26.0% 屏宽) | 53.7 |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | **4.0%** | 0.0% | 7.7% | 0.6576 (~65.8% 屏宽) | 41.8 |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | **88.0%** | 100.0% | 76.9% | 0.0604 (~6.0% 屏宽) | 25.0 |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | **76.0%** | 83.3% | 69.2% | 0.1283 (~12.8% 屏宽) | 19.3 |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | **92.0%** | 91.7% | 92.3% | 0.0440 (~4.4% 屏宽) | 23.8 |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | **4.0%** | 0.0% | 7.7% | 0.6272 (~62.7% 屏宽) | 39.4 |

### 4.3 必测专项深潜 B：音频多模态范式对比（原生端到端 Omni vs. `Whisper + VLM` 级联转写）

| 模型配置 | 音频接入模式 | 原生 `input_audio` 得分 | `Whisper-tiny` 级联转写得分 | 架构洞察 |
| :--- | :--- | ---: | ---: | :--- |
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(原生音频不可用)* | 88.0% `[76,100]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(原生音频不可用)* | 80.0% `[64,96]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Qwen3.5-9B (vLLM FP8 · L4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(原生音频不可用)* | 60.0% `[40,80]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | 部署未提供可用的原生音频评测 | 0.0% *(接口返回时的分数 24.0%)* | — | 音频请求返回了文本，原生分以模型模态声明和探测结果为准 |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(原生音频不可用)* | 64.0% `[44,80]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | 部署未提供可用的原生音频评测 | 0.0% *(接口返回时的分数 12.0%)* | 56.0% `[36,76]` | 音频请求返回了文本，原生分以模型模态声明和探测结果为准 |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(原生音频不可用)* | 60.0% `[40,80]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | **原生端到端音频编码器** | **76.0%** `[60,92]` | — | 直接感知声学事件、乐器、说话人特征与语音语义，零外部 ASR 级联损耗 |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(原生音频不可用)* | 60.0% `[40,76]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(原生音频不可用)* | 48.0% `[32,68]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | **原生端到端音频编码器** | **72.0%** `[56,88]` | — | 直接感知声学事件、乐器、说话人特征与语音语义，零外部 ASR 级联损耗 |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | **原生端到端音频编码器** | **48.0%** `[28,68]` | — | 直接感知声学事件、乐器、说话人特征与语音语义，零外部 ASR 级联损耗 |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(原生音频不可用)* | 56.0% `[36,76]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(原生音频不可用)* | 44.0% `[24,64]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(原生音频不可用)* | 72.0% `[52,88]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | 声明支持原生音频 | 0.0%（0/25 成功） | 0.0%（0/25 成功） | 原生音频请求失败 |

---

## 5. 核心科学发现与工程选型建议

1. **150 题基准的能力得分**
   - **五维视觉+视频+GUI 最高分为 `72.00%`**，配置为 `Kimi-VL-A3B-16B (vLLM FP8 · L4)`、`GLM-4.6V-Flash (vllm W4A16-AWQ · T4)`。
   - **六维全模态（含原生音频）最高分为 `67.33%`**，配置为 `Gemma-4-12B-it (vLLM FP8 · L4)`。

2. **稀疏 MoE 与 3D-Resampler 实测**
   - **稀疏 MoE 架构红利（`Kimi-VL-A3B-16B`，16.4B 总参 / 2.8B 激活）**：单流解码延迟低至 **`14.97 ms/tok`**（比同卡 8B–12B Dense 模型快 `2.6×–3.8×`），c=16 并发吞吐冲上 **`202.9 tok/s`**，`MathVista` 得分为 `76.0%`。其原生高分辨率 `MoonViT` 在 `1280×1280` 无裁剪输入下视觉 Token 突破 `8,192` 上限（且个别超高分辨率截图达 `2,070` 视觉嵌入 Token 触及 vLLM 默认 `2,048` 编码器缓存预算），生产部署建议配置 `--max-model-len 16384` 或约束输入边长 `<=1024p`；
   - **高倍率视觉压缩红利（`MiniCPM-V-4.5-8B` 3D-Resampler）**：即使在免费档 `T4 AWQ-INT4` 下，凭借 3D-Resampler 对多帧时序特征的高保真融合，仍在 `TaskMeAnything` 多帧视频理解上取得 **`76.0%`**，同时在 `ScreenSpot` GUI 定位上达 **`76.0%`**（五维均分 **`66.40%`**）。

3. **同卡同权重推理引擎对决（`SGLang` vs. `vLLM` on `Qwen3-VL-8B-FP8` · L4）**：
   - 峰值并发输出吞吐：`vLLM` 达到 **`181.4 tok/s` (c=16)**，`SGLang` 达到 **`176.2 tok/s` (c=16)**；
   - 多轮看图热轮首字延迟（Turns 2–4 Warm P50 TTFT）：`vLLM APC` 为 **`100.8 ms`**，`SGLang RadixAttention` 为 **`120.6 ms`**。两组五维能力均分分别为 `68.00%` 和 `71.20%`。该 SGLang 配置接收了音频请求，原生音频分仍按模型声明计为不可用。

4. **量化精度与 Colab 跨档位硬件消融（`BF16` vs `L4 FP8` vs `T4 AWQ-INT4`）**：
   - 在 `L4 (sm_89)` 上将 `Qwen3-VL-8B` 从 `BF16` 切换至原生 `FP8 + FP8 KV Cache`，峰值吞吐从 `109.1` 提升至 **`181.4 tok/s`（`1.66×`）**，五维精度为 `66.40%` → `68.00%`；
   - 跨档位对比免费档 `T4 AWQ-INT4 (float16)`（峰值 `57.9 tok/s`，五维 `64.80%`），`L4 FP8` 提供 **`3.13×` 吞吐加速**，而 `T4 AWQ-INT4` 仍保留了可观的离线跑分可用性（精度差 `+3.20` 个百分点）。

5. **视觉分辨率与多轮前缀缓存**
   - 分辨率由 `1280×1280` 降至 `768×768` 时，15 组具备完整对照的配置平均首字延迟变化为 **`-44.0%`**。
   - 在 `1024×1024` 多轮评测中，首轮与第 2–4 轮首字延迟的最大比值为 **`19.07×`**（`GLM-4.6V-Flash (vllm W4A16-AWQ · T4)`）。

6. **GUI 屏幕元素定位**
   - 最佳 GUI 定位模型为 **`Kimi-VL-A3B-16B (vLLM FP8 · L4)`（总命中率 `92.0%`，Text 控件 `91.7%` vs Icon 图标 `92.3%`，归一化中心 L2 误差 `0.0187`）**。

7. **`Qwen4-35B-A3B` 的双轨实测**
   - **`Qwen4-35B-A3B (vLLM W4A16 · L4)`**：结束时显存为 **`19952 MiB`**，单流首字延迟 `2606.9 ms`、单流 TPOT `133.28 ms/tok`、并发峰值吞吐 **`24.5 tok/s` (c=16)**，五维视觉+视频+GUI 均分达 **`78.80%`**（MMMU `50.0%` / MathVista `68.0%` / OCRBench `92.0%` / GUI 定位 `96.0%` / 视频理解 `88.0%`）。MMMU 有效返回 13/24 题。

---

## 6. 一键复现指南

复跑本次多规模实验需要保留的原始 150 题归档 `eval_bundle.tar.gz`。归档 SHA-256 为 `6a94f04d75d70b29332728bee7bc13e9cab282e5e96b2fed434ab5441b92090a`。`scripts/build_bundle_remote.py` 可用于构建新评测包。重新构建产生新的归档版本，复跑前应记录新版本及其校验值。

```bash
# 1. 本地运行单元测试验证评分器、GUI 坐标解析器、流式指标计算与 Mermaid 门禁
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. 将同一份原始归档与源码复制到每个已分配的 Colab 节点
tar -czf /tmp/mm-colab-src.tar.gz src
colab upload -s l4 eval_bundle.tar.gz /content/eval_bundle.tar.gz
colab upload -s l4 /tmp/mm-colab-src.tar.gz /content/src_pkg.tar.gz
colab exec -s l4 -f scripts/unpack_remote.py

# 3. 安装对应引擎，各节点使用一个 --worker 参数
colab exec -s l4 -f scripts/setup_sglang_venv.py --timeout 0
PYTHONPATH=src python3 scripts/run_multiscale_experiments.py --worker l4=qwen3_vl_4b_sglang_bf16
# Gemma 4 E4B 的 T4 配置在 vLLM 0.34.0 上还需应用注意力内核设置
colab exec -s t4 -f scripts/setup_vllm_node.py --timeout 0
colab exec -s t4 -f scripts/setup_gemma4_t4_attention.py
# 已收齐产物后，释放本轮 Colab 会话并核对
colab stop --all
colab sessions

# 4. 从 results/*.json 自动重绘全部 SVG 图表、REPORT.md 与 README.md
PYTHONPATH=src python3 scripts/generate_report.py
```
