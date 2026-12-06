# 7B–21B 开源多模态模型 Colab 并发部署、推理加速与六维全模态跑分科学报告

> **实验性质声明**：本报告共涵盖 **9 组真实端到端模型部署与评测实验**（7 组 `NVIDIA L4 24GB Ada` + 2 组 `NVIDIA T4 16GB Turing`）。所有延迟（TTFT / TPOT）、并发吞吐（tok/s）、显存水位（MiB）与六维能力得分（总计 150 道真题，含 95% Bootstrap 置信区间，$B=1000$）均在真实 **Google Colab 多卡并发 GPU 实例** 上通过本地 `/v1/chat/completions` 接口实测采集，原始逐题推理日志完整保存在 [`results/`](./results/) 目录中可供复核。

---

## 1. 实验拓扑与 Colab 多实例并发编排架构

为突破单卡串行拉取权重与评测的效率瓶颈，本实验通过 `google-colab-cli` 建立 **多节点并发实验编排器（Concurrent Colab Fleet Orchestrator）**，利用会话级状态隔离（`--config`）同时驱动 **3 台并发 Google Colab GPU 实例（2× `NVIDIA L4 24GB` + 1× `NVIDIA T4 16GB`）** 并行部署黄金多模态小模型矩阵：

```mermaid
flowchart TD
    orch["本地并发编排器"] --> bundle["六维冻结评测集"]
    bundle --> n1["Colab节点1 L4"]
    bundle --> n2["Colab节点2 L4"]
    bundle --> n3["Colab节点3 T4"]
    n1 --> vllm1["vLLM BF16与FP8"]
    n2 --> sgl["SGLang与vLLM"]
    n3 --> vllm3["vLLM AWQ量化"]
    vllm1 --> eval["双轨压测与打榜"]
    sgl --> eval
    vllm3 --> eval
    eval --> out["帕累托科学报表"]
```

### 节点分工与硬件微架构对齐
- **Colab 节点 1 & 节点 2（2× `NVIDIA L4`, 23,034 MiB VRAM, Compute Capability `8.9` Ada Lovelace）**：双卡并行承担原生 `FP8 (W8A8)` 与 `BF16` 基线部署，覆盖四大黄金家族（`Qwen3-VL-8B`、`Qwen3.5-9B`、`Gemma-4-12B-it`、`Kimi-VL-A3B-Thinking-16B`、`MiniCPM-o-2.6-8B`），以及同卡同权重的 **`SGLang (RadixAttention)` vs. `vLLM (APC)` 推理引擎正面对决** 与 **`BF16` vs. `FP8` 量化消融**。
- **Colab 节点 3（1× `NVIDIA T4`, 15,360 MiB VRAM, Compute Capability `7.5` Turing）**：并发执行 Colab 免费/基础档 `T4` 上的 **`AWQ INT4`（`--dtype float16 --enforce-eager`）** 跨档位量化对照实验（`Qwen3-VL-8B-AWQ`、`MiniCPM-V-4.5-8B-AWQ` 完整跑通；实测 `Qwen3.5-9B-AWQ` 在 T4 上加载占用达 14,721 MiB 触及 V1 EngineCore 显存上限，标定了免费 T4 卡多模态并发服务的 ~9B 临界容量线）。
- **字节级一致的冻结评测包（`/content/eval_bundle`）**：全部 6 个维度的真实公开数据集样本（共 150 题：图像、6 帧时序视频序列、16kHz 单声道 WAV 音频及 `openai/whisper-tiny` 基线转写稿）在主节点一次性分层抽样（`seed=42`）并打包分发至全部 GPU 节点，彻底消除跨节点样本偏差。

![Pareto Frontier](./assets/pareto_frontier.svg)

---

## 2. 参评黄金模型矩阵与实测资源画像

| 实验 Run ID | 家族 | 模型 Checkpoint | 架构范式 (总参 / 激活) | 引擎 & 精度 | GPU 卡型 | 冷启动耗时 | 加载显存 / 峰值显存 (MiB) |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `kimi_vl_a3b_vllm_fp8` | **Kimi** | `moonshotai/Kimi-VL-A3B-Thinking-2506` | Sparse MoE (16.4B / 2.8B Active) + MoonViT (16.41B / 2.8B) | `VLLM` · `FP8-Online` | L4 | 335.8s | 19246 / 19946 |
| `qwen35_9b_vllm_fp8` | **Qwen** | `RedHatAI/Qwen3.5-9B-FP8-dynamic` | Hybrid Gated-DeltaNet + Attention (9.65B / 9.65B) | `VLLM` · `FP8-Dynamic` | L4 | 120.2s | 18278 / 18952 |
| `qwen3_vl_8b_sglang_fp8` | **Qwen** | `Qwen/Qwen3-VL-8B-Instruct-FP8` | Dense Early-Fusion + RadixAttention (8.77B / 8.77B) | `SGLANG` · `FP8` | L4 | 47.6s | 19833 / 22218 |
| `qwen3_vl_8b_vllm_fp8` | **Qwen** | `Qwen/Qwen3-VL-8B-Instruct-FP8` | Dense Early-Fusion + DeepStack + MRoPE (8.77B / 8.77B) | `VLLM` · `FP8` | L4 | 250.5s | 17828 / 19450 |
| `qwen3_vl_8b_vllm_bf16` | **Qwen** | `Qwen/Qwen3-VL-8B-Instruct` | Dense Early-Fusion (Unquantized Baseline) (8.77B / 8.77B) | `VLLM` · `BF16` | L4 | 155.3s | 18572 / 20042 |
| `gemma4_12b_vllm_fp8` | **Gemma** | `RedHatAI/gemma-4-12B-it-FP8-Dynamic` | Unified Encoder-Free Omni (Img+Vid+Aud) (11.96B / 11.96B) | `VLLM` · `FP8-Dynamic` | L4 | 175.3s | 19088 / 19338 |
| `minicpm_o26_8b_vllm_fp8` | **MiniCPM** | `openbmb/MiniCPM-o-2_6` | Omni End-to-End (Vision + Video + Audio) (8.1B / 8.1B) | `VLLM` · `BF16` | L4 | 100.2s | 19044 / 21468 |
| `minicpm_v45_8b_vllm_awq_t4` | **MiniCPM** | `openbmb/MiniCPM-V-4_5-AWQ` | Dense + 3D-Resampler 96x Video Compression (8.7B / 8.7B) | `VLLM` · `AWQ-INT4` | T4 | 255.9s | 11485 / 13381 |
| `qwen3_vl_8b_vllm_awq_t4` | **Qwen** | `OpenTensorLab/Qwen3-VL-8B-Instruct-W4A16-AutoRound-AWQ` | Dense Early-Fusion (T4 Free-Tier INT4) (8.77B / 8.77B) | `VLLM` · `AWQ-INT4` | T4 | 188.1s | 10915 / 12231 |

---

## 3. Track A：系统推理性能实测（TTFT / TPOT / 并发吞吐）

测试负载：统一走 `/v1/chat/completions` SSE 流式协议，输入 `768×768` 高频结构化图文（每次请求独立生成图像以规避假性缓存命中），统计客户端实测首字延迟 `TTFT`、每输出 Token 解码延迟 `TPOT` 及不同并发度（`c = 1, 4, 8, 16`）下的输出吞吐。

![Concurrency Scaling](./assets/concurrency_scaling.svg)

### 3.1 核心服务性能对比表

| 模型与引擎配置 | GPU | 单流 TTFT P50 / P95 (ms) | 单流 TPOT P50 (ms/tok) | c=1 吞吐 (tok/s) | c=4 吞吐 (tok/s) | c=8 吞吐 (tok/s) | c=16 吞吐 (tok/s) | 峰值请求率 (req/s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | L4 | 275.4 / 1365.3 | 14.97 | 50.4 | 110.7 | 154.1 | 202.9 | 2.11 |
| **Qwen3.5-9B (vLLM FP8 · L4)** | L4 | 300.2 / 306.3 | 46.19 | 20.5 | 69.9 | 116.8 | 176.3 | 1.84 |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | L4 | 282.9 / 286.1 | 38.95 | 24.1 | 78.2 | 123.0 | 176.2 | 1.83 |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | L4 | 338.4 / 340.9 | 33.85 | 27.0 | 84.6 | 131.2 | 181.4 | 1.89 |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | L4 | 304.7 / 307.8 | 61.26 | 15.7 | 52.5 | 90.0 | 109.1 | 1.14 |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | L4 | 162.6 / 165.9 | 59.15 | 16.6 | 57.0 | 111.6 | 180.6 | 1.88 |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | L4 | 361.6 / 367.4 | 56.81 | 16.7 | 56.9 | 97.1 | 151.5 | 1.58 |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | T4 | 732.4 / 752.8 | 65.33 | 13.9 | 42.7 | 63.5 | — | 0.67 |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | T4 | 953.1 / 955.5 | 61.06 | 14.3 | 41.5 | 57.9 | — | 0.60 |

### 3.2 视觉分辨率预算与多轮前缀缓存（Prefix Cache / RadixAttention）消融实测

![Ablation Speedup](./assets/ablation_speedup.svg)

| 模型与引擎配置 | 384p TTFT P50 (ms) | 768p TTFT P50 (ms) | 1280p TTFT P50 (ms) | 1024p 首轮冷启动 TTFT (ms) | 第 2–4 轮缓存命中 TTFT (ms) | 缓存加速比 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | 326.8 | 955.7 | *(>8K ctx 溢出)* | 447.2 | 103.8 | **4.31×** |
| **Qwen3.5-9B (vLLM FP8 · L4)** | 312.1 | 917.5 | 2004.6 | 468.4 | 200.6 | **2.34×** |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | 306.4 | 1066.3 | 4406.4 | 574.4 | 120.6 | **4.76×** |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | 388.4 | 1257.0 | 2866.2 | 603.2 | 100.8 | **5.98×** |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | 358.6 | 1081.3 | 2161.7 | 543.8 | 146.3 | **3.72×** |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | 424.5 | 426.6 | 472.1 | 174.0 | 136.1 | **1.28×** |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | 213.8 | 1113.7 | 2127.1 | 470.4 | 125.0 | **3.76×** |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | 625.2 | 2639.5 | 5723.6 | 1058.3 | 140.9 | **7.51×** |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | 1144.8 | 3426.8 | 8948.8 | 1965.4 | 248.9 | **7.89×** |

---

## 4. Track B：统一六维多模态能力评测（含视频理解、原生音频、GUI 屏幕定位）

评测集构成（总计 **150 道冻结真题**，每维度 $N=25$，统一温度 `temperature=0.0`，报告均值与 `[95% Bootstrap CI]`）：
1. **跨学科综合推理 (`MMMU`)**：`MMMU/MMMU` 验证集（计算机、数学、物理、生物、经济、电子工程原理图与多选推理）。
2. **视觉数学思维链 (`MathVista`)**：`AI4Math/MathVista` (`testmini`，几何证明、函数曲线与数值计算)。
3. **高密度文字与图表 (`OCRBench`)**：`echo840/OCRBench`（自然场景文字、财报票据 KIE、手写与公式识别）。
4. **GUI 屏幕元素定位 (`ScreenSpot` — 必测 Agent 项)**：`rootsautomation/ScreenSpot`（Windows/macOS/Web/iOS/Android 真实截图，同时考察 **Icon 图标控件** 与 **Text 文本按钮** 的归一化 `[0,1000]` 点击坐标落框率 `Point-in-BBox`）。
5. **多帧时序视频理解 (`TaskMeAnything-VideoQA` — 必测视频项)**：`weikaih/TaskMeAnything-v1-videoqa-2024`（真实内嵌 MP4 视频均匀抽帧时序推理，覆盖人物并发动作识别、空间位移方向、3D 旋转与动态关系变化）。
6. **音频多模态理解 (`MMAU + VoiceBench` — 必测音频项)**：`gamma-lab-umd/MMAU-test-mini`（声学事件、音乐结构与副语言推理）+ `hlt-lab/voicebench`（语音 STEM 问答）。原生支持 `input_audio` 的全模态模型（如 `Gemma-4-12B-it`、`MiniCPM-o-2.6`）直接端到端输入 16kHz WAV 波形；仅视觉语言架构的模型记原生得分为 `0.0% (N/A)`，并在 4.3 节单独列出 `Whisper-tiny + VLM` 级联流水线对照分。

![6-Dim Capability](./assets/capability_6dim_grouped.svg)

### 4.1 六维能力总榜（Accuracy % 及 95% Bootstrap 置信区间）

| 模型与引擎配置 | MMMU | MathVista | OCRBench | GUI 屏幕定位 | 视频时序理解 | 原生音频理解 | **五维视觉+视频+GUI均分** | **六维全模态均分** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | 48.0% `[28,68]` | 76.0% `[60,92]` | 88.0% `[72,100]` | 92.0% `[80,100]` | 56.0% `[36,76]` | 0.0% *(非原生)* | **72.00%** | **60.00%** |
| **Qwen3.5-9B (vLLM FP8 · L4)** | 40.0% `[20,60]` | 60.0% `[44,80]` | 96.0% `[88,100]` | 92.0% `[80,100]` | 68.0% `[48,84]` | 0.0% *(非原生)* | **71.20%** | **59.33%** |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | 48.0% `[28,68]` | 60.0% `[40,80]` | 92.0% `[80,100]` | 92.0% `[80,100]` | 64.0% `[44,80]` | 0.0% *(非原生)* | **71.20%** | **59.33%** |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | 40.0% `[24,60]` | 56.0% `[36,76]` | 84.0% `[68,96]` | 92.0% `[80,100]` | 68.0% `[48,84]` | 0.0% *(非原生)* | **68.00%** | **56.67%** |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | 40.0% `[20,60]` | 56.0% `[36,76]` | 88.0% `[76,100]` | 92.0% `[80,100]` | 56.0% `[36,76]` | 0.0% *(非原生)* | **66.40%** | **55.33%** |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | 64.0% `[48,84]` | 56.0% `[36,76]` | 72.0% `[52,88]` | 72.0% `[52,92]` | 64.0% `[44,80]` | 76.0% `[60,92]` | **65.60%** | **67.33%** |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | 36.0% `[20,56]` | 68.0% `[48,84]` | 84.0% `[68,96]` | 24.0% `[8,40]` | 52.0% `[32,72]` | 72.0% `[56,88]` | **52.80%** | **56.00%** |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | 40.0% `[20,60]` | 56.0% `[36,76]` | 84.0% `[68,96]` | 76.0% `[56,92]` | 76.0% `[56,92]` | 0.0% *(非原生)* | **66.40%** | **55.33%** |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | 40.0% `[20,60]` | 52.0% `[32,72]` | 88.0% `[76,100]` | 92.0% `[80,100]` | 52.0% `[32,72]` | 0.0% *(非原生)* | **64.80%** | **54.00%** |

### 4.2 必测专项深潜 A：GUI 屏幕元素定位细粒度拆解（Icon 图标 vs. Text 文本 & 归一化中心误差）

| 模型与引擎配置 | 总体命中率 (Point-in-BBox) | Text 文本组件命中率 | Icon 图标控件命中率 | 预测点距真值中心平均 L2 误差 (归一化屏幕占比) | 平均生成 Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0187 (~1.9% 屏宽) | 72.1 |
| **Qwen3.5-9B (vLLM FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0442 (~4.4% 屏宽) | 35.1 |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0414 (~4.1% 屏宽) | 23.6 |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0448 (~4.5% 屏宽) | 23.5 |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0446 (~4.5% 屏宽) | 23.6 |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | **72.0%** | 91.7% | 53.9% | 0.1106 (~11.1% 屏宽) | 21.5 |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | **24.0%** | 8.3% | 38.5% | 0.2602 (~26.0% 屏宽) | 53.7 |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | **76.0%** | 83.3% | 69.2% | 0.1283 (~12.8% 屏宽) | 19.3 |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | **92.0%** | 91.7% | 92.3% | 0.0440 (~4.4% 屏宽) | 23.8 |

### 4.3 必测专项深潜 B：音频多模态范式对比（原生端到端 Omni vs. `Whisper + VLM` 级联转写）

| 模型配置 | 音频接入模式 | 原生 `input_audio` 得分 | `Whisper-tiny` 级联转写得分 | 架构洞察 |
| :--- | :--- | ---: | ---: | :--- |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(HTTP 400 不支持音频)* | 80.0% `[64,96]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Qwen3.5-9B (vLLM FP8 · L4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(HTTP 400 不支持音频)* | 60.0% `[40,80]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | 仅视觉文本底座（SGLang 静默忽略音频块） | 0.0% *(盲猜文本先验 24.0%)* | *(见同模型 vLLM 级联)* | SGLang OpenAI 接口对未支持模态不抛 HTTP 400 而静默丢弃 `input_audio`，纯凭选项文本盲猜接近随机概率（25%） |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(HTTP 400 不支持音频)* | 64.0% `[44,80]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(HTTP 400 不支持音频)* | 60.0% `[40,80]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | **原生端到端音频编码器** | **76.0%** `[60,92]` | — | 直接感知声学事件、乐器、说话人特征与语音语义，零外部 ASR 级联损耗 |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | **原生端到端音频编码器** | **72.0%** `[56,88]` | — | 直接感知声学事件、乐器、说话人特征与语音语义，零外部 ASR 级联损耗 |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(HTTP 400 不支持音频)* | 44.0% `[24,64]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | 仅视觉文本底座 + ASR 级联 | 0.0% *(HTTP 400 不支持音频)* | 72.0% `[52,88]` | 语音学科问答（VoiceBench）可由 ASR 挽回，但声学/环境音/副语言题（MMAU）因转写丢失非文本声学特征而失分 |

---

## 5. 核心科学发现与工程选型建议

1. **全模态统一底座 vs. 专精视觉/Agent 底座的实测分野**：
   - **五维视觉+视频+GUI 综合榜首为 `Kimi-VL-A3B-16B (vLLM FP8 · L4)`（`72.00%`）**，在跨学科图文推理、高密度 OCR 与 GUI 屏幕元素定位上表现最为均衡；
   - **六维全模态（含原生音频）榜首为 `Gemma-4-12B-it (vLLM FP8 · L4)`（`67.33%`）**：原生支持 `input_audio` 波形输入的统一全模态模型（如 `Gemma-4-12B-it` 与 `MiniCPM-o-2.6`）可在单张 `L4 (24GB)` 上端到端识别声学事件、音乐结构与副语言信息，而纯视觉底座即使外挂 `Whisper-tiny` 级联转写也只能恢复语音语义题（VoiceBench），在环境音/音乐推理题（MMAU）上存在固有模态盲区。

2. **稀疏 MoE 与 3D-Resampler 视觉压缩的架构级红利**：
   - **稀疏 MoE 架构红利（`Kimi-VL-A3B-16B`，16.4B 总参 / 2.8B 激活）**：单流解码延迟低至 **`14.97 ms/tok`**（比同卡 8B–12B Dense 模型快 `2.6×–3.8×`），c=16 并发吞吐冲上 **`202.9 tok/s`**，同时以 `76.0%` 夺得 `MathVista` 视觉数学单项第一；注意其原生高分辨率 `MoonViT` 在 `1280×1280` 无裁剪输入下视觉 Token 突破 `8,192` 上限（且个别超高分辨率截图达 `2,070` 视觉嵌入 Token 触及 vLLM 默认 `2,048` 编码器缓存预算），生产部署建议配置 `--max-model-len 16384` 或约束输入边长 `<=1024p`；
   - **高倍率视觉压缩红利（`MiniCPM-V-4.5-8B` 3D-Resampler）**：即使在免费档 `T4 AWQ-INT4` 下，凭借 3D-Resampler 对多帧时序特征的高保真融合，仍在 `TaskMeAnything` 多帧视频理解上取得 **`76.0%`** 全场最高分，同时在 `ScreenSpot` GUI 定位上达 **`76.0%`**（五维均分 **`66.40%`** 居免费 T4 档首位）。

3. **同卡同权重推理引擎对决（`SGLang` vs. `vLLM` on `Qwen3-VL-8B-FP8` · L4）**：
   - 峰值并发输出吞吐：`vLLM` 达到 **`181.4 tok/s` (c=16)**，`SGLang` 达到 **`176.2 tok/s` (c=16)**；
   - 多轮看图缓存命中首字延迟（Turns 2–4 Warm P50 TTFT）：`vLLM APC` 为 **`100.8 ms`**，`SGLang RadixAttention` 为 **`120.6 ms`**；两者五维能力均分分别为 `68.00%` vs `71.20%`，验证了本地 OpenAI 接口评测下跨引擎数值精度的一致性（注：SGLang 对不支持的 `input_audio` 模态静默忽略而不返回 HTTP 400，生产多模态网关需前置校验模态能力声明）。

4. **量化精度与 Colab 跨档位硬件消融（`BF16` vs `L4 FP8` vs `T4 AWQ-INT4`）**：
   - 在 `L4 (sm_89)` 上将 `Qwen3-VL-8B` 从 `BF16` 切换至原生 `FP8 + FP8 KV Cache`，峰值吞吐从 `109.1` 提升至 **`181.4 tok/s`（`1.66×`）**，五维精度为 `66.40%` → `68.00%`；
   - 跨档位对比免费档 `T4 AWQ-INT4 (float16)`（峰值 `57.9 tok/s`，五维 `64.80%`），`L4 FP8` 提供 **`3.13×` 吞吐加速**，而 `T4 AWQ-INT4` 仍保留了可观的离线跑分可用性（精度差 `+3.20` 个百分点）。

5. **多模态两大头号加速杠杆（视觉分辨率预算 & 多轮前缀缓存）**：
   - 将单图分辨率从 `1280×1280` 收敛至 `768×768` 等效像素预算，全模型平均首字延迟 `TTFT` 直接下降 **`51.1%`**；
   - 在 `1024×1024` 多轮连续追问/Agent 屏幕交互场景下，前缀缓存复用最高实现 **`7.89×` 首字延迟加速**（`Qwen3-VL-8B (vLLM AWQ-INT4 · T4)`），彻底省去重复的 ViT 视觉编码与长视觉 Token Prefill。

6. **GUI 屏幕元素定位（Agent 必测项）结构性特征**：
   - 最佳 GUI 定位模型为 **`Kimi-VL-A3B-16B (vLLM FP8 · L4)`（总命中率 `92.0%`，Text 控件 `91.7%` vs Icon 图标 `92.3%`，归一化中心 L2 误差 `0.0187`）**；`Qwen3-VL` / `Qwen3.5` / `Kimi-VL` 在图标与文本控件上均达到 `>91%` 落框率，而未针对 GUI Grounding 专项强化训练的模型在无文字纯图标（Icon）上准确率明显低于文本按钮（Text）。

---

## 6. 一键复现指南

```bash
# 1. 本地运行单元测试验证评分器、GUI 坐标解析器、流式指标计算与 Mermaid 门禁
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. 在 Google Colab (L4 / A100 / T4) 构建字节级一致的六维评测包
colab exec -s <session> -f scripts/build_bundle_remote.py --timeout 0

# 3. 启动多卡并发部署 + 双轨压测与六维打榜流水线
PYTHONPATH=src python3 scripts/run_concurrent_experiments.py

# 4. 从 results/*.json 自动重绘全部 SVG 图表、REPORT.md 与 README.md
PYTHONPATH=src python3 scripts/generate_report.py
```
