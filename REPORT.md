# Multi-Scale Multimodal Benchmark on Colab (<7B / 7B–21B / 24B–35B)

> **Experimental Scope**: This report covers **22 end-to-end model deployments and evaluations** (2 × `NVIDIA A100-SXM4-40GB`, 14 × `NVIDIA L4`, 6 × `Tesla T4`) executed on live Google Colab GPUs. Serving latency (`TTFT` / `TPOT`), concurrent throughput (`tok/s`), VRAM footprints (`MiB`), and 6-dimension capability scores (150 target items with 95% Bootstrap CIs, $B=1000$) were measured via local `/v1/chat/completions` endpoints. Raw per-item inference logs are archived under [`results/`](./results/).

---

## 1. Experimental Topology & Concurrent Colab Orchestration

Models are deployed across isolated Colab GPU sessions via `google-colab-cli` running SGLang / vLLM, followed by unified dual-track benchmarking.

```mermaid
flowchart TD
    orch["Local Orchestrator"] --> bundle["6-Dim Eval Bundle"]
    bundle --> gpu0["A100-SXM4-40GB"]
    gpu0 --> eval["Dual-Track Bench"]
    bundle --> gpu1["L4"]
    gpu1 --> eval["Dual-Track Bench"]
    bundle --> gpu2["T4"]
    gpu2 --> eval["Dual-Track Bench"]
    orch --> q4bundle["149-Item Bundle"]
    q4bundle --> q4["Qwen4 L4 Node"]
    q4 --> eval
    eval --> out["Pareto Report"]
```

### Parameter Scales, GPUs & Frozen Evaluation Bundle

- **Parameter Scale Coverage**: `<7B` (3 runs), `7B–21B` (16 runs), `24B–35B` (3 runs).
- **GPU Fleet Distribution**: 2 × `NVIDIA A100-SXM4-40GB`, 14 × `NVIDIA L4`, 6 × `Tesla T4` (multiple model runs may be scheduled sequentially per GPU tier).
- **Frozen Evaluation Bundle**: 150 stratified items (`seed=42`) spanning static images, 6-frame temporal video sequences, 16kHz mono WAV audio clips, and `openai/whisper-tiny` ASR transcripts.

![Pareto Frontier](./assets/pareto_frontier.svg)

---

## 2. Evaluated Model Matrix & Measured Resource Footprint

| Run ID | Family | Model Checkpoint | Architecture (Total / Active) | Engine & Precision | GPU | Cold Start | Ready / Peak VRAM (MiB) |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `molmo2_8b_vllm_bf16` | **Molmo2** | `allenai/Molmo2-8B` | Dense Pointing & Spatio-Temporal (Qwen3-8B + SigLIP2) (9.0B / 9.0B) | `VLLM` · `BF16` | A100-SXM4-40GB | 175.4s | 21026 / 24518 |
| `ui_tars_15_7b_vllm_bf16` | **UI-TARS** | `ByteDance-Seed/UI-TARS-1.5-7B` | GUI Agent Specialist (Qwen2.5-VL RL) (8.29B / 8.29B) | `VLLM` · `BF16` | A100-SXM4-40GB | 308.1s | 35054 / 36402 |
| `qwen4_35b_a3b_vllm_w4a16` | **Qwen** | `JRamirez-UAB/Qwen4-35B-A3B-GPTQ-W4A16-g64-MTP-32-48GB` | Hybrid GDN+QSA MoE + 20B Disk-Engram (35.0B / 3.0B) | `VLLM` · `W4A16-GPTQ` | L4 | 343.3s | 18858 / 19952 |
| `kimi_vl_a3b_vllm_fp8` | **Kimi** | `moonshotai/Kimi-VL-A3B-Thinking-2506` | Sparse MoE (16.4B / 2.8B Active) + MoonViT (16.41B / 2.8B) | `VLLM` · `FP8-Online` | L4 | 335.8s | 19246 / 19946 |
| `qwen35_9b_vllm_fp8` | **Qwen** | `RedHatAI/Qwen3.5-9B-FP8-dynamic` | Hybrid Gated-DeltaNet + Attention (9.65B / 9.65B) | `VLLM` · `FP8-Dynamic` | L4 | 120.2s | 18278 / 18952 |
| `qwen3_vl_8b_sglang_fp8` | **Qwen** | `Qwen/Qwen3-VL-8B-Instruct-FP8` | Dense Early-Fusion + RadixAttention (8.77B / 8.77B) | `SGLANG` · `FP8` | L4 | 47.6s | 19833 / 22218 |
| `qwen3_vl_8b_vllm_fp8` | **Qwen** | `Qwen/Qwen3-VL-8B-Instruct-FP8` | Dense Early-Fusion + DeepStack + MRoPE (8.77B / 8.77B) | `VLLM` · `FP8` | L4 | 250.5s | 17828 / 19450 |
| `qwen3_vl_4b_sglang_bf16` | **Qwen** | `Qwen/Qwen3-VL-4B-Instruct` | Dense · DeepStack + MRoPE (4.44B / 4.44B) | `SGLANG` · `BF16` | L4 | 50.1s | 19130 / 20970 |
| `qwen3_vl_8b_vllm_bf16` | **Qwen** | `Qwen/Qwen3-VL-8B-Instruct` | Dense Early-Fusion (Unquantized Baseline) (8.77B / 8.77B) | `VLLM` · `BF16` | L4 | 155.3s | 18572 / 20042 |
| `gemma4_12b_vllm_fp8` | **Gemma** | `RedHatAI/gemma-4-12B-it-FP8-Dynamic` | Unified Encoder-Free Omni (Img+Vid+Aud) (11.96B / 11.96B) | `VLLM` · `FP8-Dynamic` | L4 | 175.3s | 19088 / 19338 |
| `gemma4_26b_a4b_vllm_w4a16` | **Gemma** | `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` | Sparse MoE · shared and routed experts (25.81B / 3.8B) | `VLLM` · `W4A16-AWQ` | L4 | 338.1s | 19824 / 20208 |
| `step3_vl_10b_vllm_fp8` | **StepFun** | `stepfun-ai/Step3-VL-10B-FP8` | Dense · Perception Encoder + Qwen3-8B + PaCoRe (10.0B / 10.0B) | `VLLM` · `FP8` | L4 | 320.6s | 18298 / 21666 |
| `nemotron_nano_12b_v2_vl_fp8` | **Nemotron** | `nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-FP8` | Hybrid Mamba-2 + Transformer VL (12.6B / 12.6B) | `VLLM` · `FP8-ModelOpt` | L4 | 400.8s | 19620 / 21156 |
| `mistral_small32_24b_vllm_w4a16` | **Mistral** | `jeffcookio/Mistral-Small-3.2-24B-Instruct-2506-awq-sym` | Dense · Pixtral vision encoder (24.01B / 24.01B) | `VLLM` · `W4A16-AWQ` | L4 | 145.3s | 20256 / 21420 |
| `minicpm_o26_8b_vllm_fp8` | **MiniCPM** | `openbmb/MiniCPM-o-2_6` | Omni End-to-End (Vision + Video + Audio) (8.1B / 8.1B) | `VLLM` · `BF16` | L4 | 100.2s | 19044 / 21468 |
| `gemma4_e4b_vllm_w4a16` | **Gemma** | `axteam/gemma-4-E4B-it-AWQ-4bit` | Dense omni with per-layer embeddings · 4.5B effective (8.0B / 4.5B) | `VLLM` · `W4A16-AWQ` | L4 | 165.3s | 19042 / 19564 |
| `glm46v_flash_vllm_w4a16_t4` | **GLM** | `cyankiwi/GLM-4.6V-Flash-AWQ-4bit` | Dense vision-language (10.29B / 10.29B) | `VLLM` · `W4A16-AWQ` | T4 | 97.8s | 11491 / 12733 |
| `minicpm_v45_8b_vllm_awq_t4` | **MiniCPM** | `openbmb/MiniCPM-V-4_5-AWQ` | Dense + 3D-Resampler 96x Video Compression (8.7B / 8.7B) | `VLLM` · `AWQ-INT4` | T4 | 255.9s | 11485 / 13381 |
| `qwen3_vl_8b_vllm_awq_t4` | **Qwen** | `OpenTensorLab/Qwen3-VL-8B-Instruct-W4A16-AutoRound-AWQ` | Dense Early-Fusion (T4 Free-Tier INT4) (8.77B / 8.77B) | `VLLM` · `AWQ-INT4` | T4 | 188.1s | 10915 / 12231 |
| `gemma4_e4b_vllm_w4a16_t4` | **Gemma** | `axteam/gemma-4-E4B-it-AWQ-4bit` | Dense omni with per-layer embeddings · 4.5B effective (8.0B / 4.5B) | `VLLM` · `W4A16-AWQ` | T4 | 190.7s | 12561 / 12653 |
| `phi4_multimodal_vllm_fp16` | **Phi** | `microsoft/Phi-4-multimodal-instruct` | Mixture-of-LoRAs Omni (Img + Native Audio) (5.6B / 3.8B) | `VLLM` · `FP16` | T4 | 326.1s | 12813 / 13745 |
| `deepseek_vl2_tiny_vllm_fp16` | **DeepSeek** | `deepseek-ai/deepseek-vl2-tiny` | Sparse MoE (3.4B / 1.0B Active) + MLA (3.4B / 1.0B) | `VLLM` · `FP16` | T4 | 253.5s | 13187 / 13539 |

---

## 3. Track A: Serving Performance (TTFT / TPOT / Concurrent Throughput)

`—` indicates a missing or uncompleted stage.

Workload: unified `/v1/chat/completions` SSE streaming protocol with unique `768×768` structured image-text inputs (generated per request to prevent spurious cache hits), measuring client-side `TTFT`, per-token decode latency `TPOT`, and output throughput across concurrency levels `c = 1, 4, 8, 16`.

![Concurrency Scaling](./assets/concurrency_scaling.svg)

### 3.1 Core Serving Performance Comparison

| Model & Engine Config | GPU | c=1 TTFT P50 / P95 (ms) | c=1 TPOT P50 (ms/tok) | c=1 (tok/s) | c=4 (tok/s) | c=8 (tok/s) | c=16 (tok/s) | Peak Req Rate (req/s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Molmo2-8B (vllm BF16 · A100)** | A100-SXM4-40GB | 176.1 / 178.3 | 44.20 | 21.5 | 63.4 | 135.8 | 143.0 | 2.21 |
| **UI-TARS-1.5-7B (vllm BF16 · A100)** | A100-SXM4-40GB | 121.7 / 204.0 | 31.87 | 30.1 | 103.7 | 188.0 | 192.5 | 2.58 |
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | L4 | 2606.9 / 2704.9 | 133.28 | 6.3 | 17.1 | 24.3 | 24.5 | 0.26 |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | L4 | 275.4 / 1365.3 | 14.97 | 50.4 | 110.7 | 154.1 | 202.9 | 2.11 |
| **Qwen3.5-9B (vLLM FP8 · L4)** | L4 | 300.2 / 306.3 | 46.19 | 20.5 | 69.9 | 116.8 | 176.3 | 1.84 |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | L4 | 282.9 / 286.1 | 38.95 | 24.1 | 78.2 | 123.0 | 176.2 | 1.83 |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | L4 | 338.4 / 340.9 | 33.85 | 27.0 | 84.6 | 131.2 | 181.4 | 1.89 |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | L4 | 175.8 / 179.1 | 33.23 | 28.8 | 93.4 | 156.8 | 229.2 | 2.39 |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | L4 | 304.7 / 307.8 | 61.26 | 15.7 | 52.5 | 90.0 | 109.1 | 1.14 |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | L4 | 162.6 / 165.9 | 59.15 | 16.6 | 57.0 | 111.6 | 180.6 | 1.88 |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | L4 | 343.7 / 351.2 | 79.66 | 12.1 | 40.1 | 80.9 | 80.9 | 0.84 |
| **Step3-VL-10B-FP8 (vllm FP8 · L4)** | L4 | 1159.8 / 1173.3 | 40.85 | 19.1 | 43.9 | 54.7 | 54.2 | 0.57 |
| **NVIDIA-Nemotron-Nano-12B-v2-VL-FP8 (vllm FP8-ModelOpt · L4)** | L4 | 676.0 / 708.6 | 56.02 | 16.0 | 46.0 | 65.4 | 66.8 | 0.70 |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | L4 | 1069.0 / 1073.6 | 53.02 | 15.7 | 37.6 | 53.8 | 53.4 | 0.58 |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | L4 | 361.6 / 367.4 | 56.81 | 16.7 | 56.9 | 97.1 | 151.5 | 1.58 |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | L4 | 235.8 / 241.0 | 79.35 | 12.3 | 47.0 | 88.8 | 89.0 | 0.93 |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | T4 | 1380.5 / 1426.7 | 79.32 | 11.0 | 31.2 | 41.5 | 41.5 | 0.43 |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | T4 | 732.4 / 752.8 | 65.33 | 13.9 | 42.7 | 63.5 | — | 0.67 |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | T4 | 953.1 / 955.5 | 61.06 | 14.3 | 41.5 | 57.9 | — | 0.60 |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | T4 | 429.4 / 461.1 | 93.68 | 10.4 | 29.7 | 64.7 | 67.6 | 0.70 |
| **Phi-4-multimodal-instruct (vllm FP16 · T4)** | T4 | 1333.1 / 1369.3 | 71.65 | 11.8 | 32.9 | 31.0 | 30.2 | 0.34 |
| **deepseek-vl2-tiny (vllm FP16 · T4)** | T4 | 10839.5 / 11020.6 | 73.60 | 4.0 | 4.8 | 4.2 | 4.1 | 0.08 |

### 3.2 Visual Resolution Budgeting & Multi-Turn Prefix Cache Ablations

![Ablation Speedup](./assets/ablation_speedup.svg)

| Model & Engine Config | 384p TTFT P50 (ms) | 768p TTFT P50 (ms) | 1280p TTFT P50 (ms) | 1024p Cold Turn-1 TTFT (ms) | Turns 2–4 Cached TTFT (ms) | Cache Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Molmo2-8B (vllm BF16 · A100)** | 269.7 | 254.9 | 241.3 | — | — | **—** |
| **UI-TARS-1.5-7B (vllm BF16 · A100)** | 161.7 | 232.7 | 385.0 | 186.8 | 76.6 | **2.44×** |
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | 3836.8 | 9357.3 | 18718.3 | 4155.1 | 1243.2 | **3.34×** |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | 326.8 | 955.7 | — | 447.2 | 103.8 | **4.31×** |
| **Qwen3.5-9B (vLLM FP8 · L4)** | 312.1 | 917.5 | 2004.6 | 468.4 | 200.6 | **2.34×** |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | 306.4 | 1066.3 | 4406.4 | 574.4 | 120.6 | **4.76×** |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | 388.4 | 1257.0 | 2866.2 | 603.2 | 100.8 | **5.98×** |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | 236.2 | 584.2 | 1693.9 | 340.4 | 88.1 | **3.86×** |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | 358.6 | 1081.3 | 2161.7 | 543.8 | 146.3 | **3.72×** |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | 424.5 | 426.6 | 472.1 | 174.0 | 136.1 | **1.28×** |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | 782.3 | 695.4 | 969.6 | 350.7 | 173.4 | **2.02×** |
| **Step3-VL-10B-FP8 (vllm FP8 · L4)** | 1789.8 | 5085.0 | 9488.2 | 1289.2 | 93.3 | **13.82×** |
| **NVIDIA-Nemotron-Nano-12B-v2-VL-FP8 (vllm FP8-ModelOpt · L4)** | 417.3 | 1267.5 | 2510.0 | 726.8 | 542.1 | **1.34×** |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | 1272.5 | 4133.1 | 5724.5 | 1776.1 | 145.9 | **12.18×** |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | 213.8 | 1113.7 | 2127.1 | 470.4 | 125.0 | **3.76×** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | 504.1 | 504.0 | 524.4 | 246.8 | 174.1 | **1.42×** |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | 1330.0 | 5424.9 | 21681.5 | 3190.0 | 167.3 | **19.07×** |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | 625.2 | 2639.5 | 5723.6 | 1058.3 | 140.9 | **7.51×** |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | 1144.8 | 3426.8 | 8948.8 | 1965.4 | 248.9 | **7.89×** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | 1355.9 | 1413.0 | 1411.2 | 433.4 | 186.0 | **2.33×** |
| **Phi-4-multimodal-instruct (vllm FP16 · T4)** | 769.7 | 2324.3 | 10074.2 | 3749.6 | 240.3 | **15.60×** |
| **deepseek-vl2-tiny (vllm FP16 · T4)** | 10410.4 | 21695.2 | 38118.4 | 19013.5 | 640.2 | **29.70×** |

---

## 4. Track B: Unified 6-Dimension Multimodal Capability Evaluation

Target benchmark: **150 frozen items** (25 items per dimension), evaluated deterministically at `temperature=0.0` with `[95% Bootstrap CI]` bounds.
1. **College-Level STEM & Humanities (`MMMU`)**: `MMMU/MMMU` validation split (diagrams, schematics, and multi-step multiple-choice reasoning across CS, math, physics, biology, economics, and EE).
2. **Visual Mathematical Reasoning (`MathVista`)**: `AI4Math/MathVista` (`testmini`: geometry proofs, function plots, and numeric calculation).
3. **Dense OCR & Charts (`OCRBench`)**: `echo840/OCRBench` (scene text, document KIE, handwritten text, and mathematical formulas).
4. **GUI Screen Element Grounding (`ScreenSpot` — Mandatory Agent Metric)**: `rootsautomation/ScreenSpot` (Windows/macOS/Web/iOS/Android screenshots evaluating `Point-in-BBox` hit rate on `[0,1000]` normalized coordinates across **Icon** and **Text** widgets).
5. **Multi-Frame Temporal Video QA (`TaskMeAnything-VideoQA` — Mandatory Video Metric)**: `weikaih/TaskMeAnything-v1-videoqa-2024` (6 uniformly sampled frames from real embedded MP4 clips testing concurrent actions, spatial motion, 3D rotation, and dynamic object relations).
6. **Audio Multimodal Understanding (`MMAU + VoiceBench` — Mandatory Audio Metric)**: `gamma-lab-umd/MMAU-test-mini` (acoustic events, music structure, paralinguistics) + `hlt-lab/voicebench` (spoken STEM QA). Native `input_audio` omni models (`Gemma-4-12B-it`, `Gemma-4-E4B-it`, `MiniCPM-o-2.6`) receive 16kHz WAV waveforms end-to-end; vision-only models score `0.0% (N/A)` natively and are benchmarked with `Whisper-tiny + VLM` cascade in Section 4.3.

- **Qwen4-35B-A3B (vLLM W4A16 · L4)** used the 149-item bundle revision (24 MMMU items). Compared with the original 150-item archive, 20 MMMU manifest entries sharing the same IDs and 25 same-named media files differ. Charts retain this measured run, while capability scores are presented for descriptive reference only; item-level paired comparisons are restricted to the identical archive.
- **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** is a T4 compatibility diagnostic run. Its native audio encoder hit a BF16/FP16 dtype mismatch on Turing SM75, and subsequent ASR-cascade requests also failed. This row retains its measured serving performance and vision capability scores.

![6-Dim Capability](./assets/capability_6dim_grouped.svg)

### 4.1 6-Dimension Capability Leaderboard (Accuracy % & 95% Bootstrap CI)

| Model & Engine Config | MMMU | MathVista | OCRBench | GUI Grounding | Video Temporal | Native Audio | **5-Dim Vision+Video+GUI Avg** | **6-Dim Full Omni Avg** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Molmo2-8B (vllm BF16 · A100)** | 52.0% `[32,72]` | 56.0% `[36,76]` | 92.0% `[80,100]` | 92.0% `[80,100]` | 80.0% `[64,92]` | 0.0% *(N/A)* | **74.40%** | **62.00%** |
| **UI-TARS-1.5-7B (vllm BF16 · A100)** | 48.0% `[28,68]` | 60.0% `[40,80]` | 80.0% `[64,96]` | 32.0% `[16,52]` | 44.0% `[24,64]` | 0.0% *(N/A)* | **52.80%** | **44.00%** |
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | 50.0% `[33,71]` | 68.0% `[52,84]` | 92.0% `[80,100]` | 96.0% `[88,100]` | 88.0% `[76,100]` | 0.0% *(N/A)* | **78.80%** | **65.67%** |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | 48.0% `[28,68]` | 76.0% `[60,92]` | 88.0% `[72,100]` | 92.0% `[80,100]` | 56.0% `[36,76]` | 0.0% *(N/A)* | **72.00%** | **60.00%** |
| **Qwen3.5-9B (vLLM FP8 · L4)** | 40.0% `[20,60]` | 60.0% `[44,80]` | 96.0% `[88,100]` | 92.0% `[80,100]` | 68.0% `[48,84]` | 0.0% *(N/A)* | **71.20%** | **59.33%** |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | 48.0% `[28,68]` | 60.0% `[40,80]` | 92.0% `[80,100]` | 92.0% `[80,100]` | 64.0% `[44,80]` | 0.0% *(N/A)* | **71.20%** | **59.33%** |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | 40.0% `[24,60]` | 56.0% `[36,76]` | 84.0% `[68,96]` | 92.0% `[80,100]` | 68.0% `[48,84]` | 0.0% *(N/A)* | **68.00%** | **56.67%** |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | 32.0% `[16,52]` | 64.0% `[44,84]` | 88.0% `[76,100]` | 92.0% `[80,100]` | 60.0% `[40,80]` | 0.0% *(N/A)* | **67.20%** | **56.00%** |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | 40.0% `[20,60]` | 56.0% `[36,76]` | 88.0% `[76,100]` | 92.0% `[80,100]` | 56.0% `[36,76]` | 0.0% *(N/A)* | **66.40%** | **55.33%** |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | 64.0% `[48,84]` | 56.0% `[36,76]` | 72.0% `[52,88]` | 72.0% `[52,92]` | 64.0% `[44,80]` | 76.0% `[60,92]` | **65.60%** | **67.33%** |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | 52.0% `[32,72]` | 52.0% `[32,72]` | 76.0% `[60,92]` | 68.0% `[48,84]` | 64.0% `[44,84]` | 0.0% *(N/A)* | **62.40%** | **52.00%** |
| **Step3-VL-10B-FP8 (vllm FP8 · L4)** | 40.0% `[24,60]` | 44.0% `[24,64]` | 92.0% `[80,100]` | 76.0% `[60,92]` | 56.0% `[36,76]` | 0.0% *(N/A)* | **61.60%** | **51.33%** |
| **NVIDIA-Nemotron-Nano-12B-v2-VL-FP8 (vllm FP8-ModelOpt · L4)** | 44.0% `[24,64]` | 68.0% `[48,88]` | 84.0% `[68,96]` | 36.0% `[20,56]` | 60.0% `[40,76]` | 0.0% *(N/A)* | **58.40%** | **48.67%** |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | 52.0% `[32,72]` | 64.0% `[44,84]` | 84.0% `[68,96]` | 36.0% `[20,56]` | 36.0% `[16,56]` | 0.0% *(N/A)* | **54.40%** | **45.33%** |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | 36.0% `[20,56]` | 68.0% `[48,84]` | 84.0% `[68,96]` | 24.0% `[8,40]` | 52.0% `[32,72]` | 72.0% `[56,88]` | **52.80%** | **56.00%** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | 44.0% `[24,64]` | 60.0% `[40,76]` | 80.0% `[64,96]` | 4.0% `[0,12]` | 48.0% `[28,68]` | 48.0% `[28,68]` | **47.20%** | **47.33%** |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | 44.0% `[28,64]` | 68.0% `[52,88]` | 84.0% `[68,96]` | 88.0% `[72,100]` | 76.0% `[60,92]` | 0.0% *(N/A)* | **72.00%** | **60.00%** |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | 40.0% `[20,60]` | 56.0% `[36,76]` | 84.0% `[68,96]` | 76.0% `[56,92]` | 76.0% `[56,92]` | 0.0% *(N/A)* | **66.40%** | **55.33%** |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | 40.0% `[20,60]` | 52.0% `[32,72]` | 88.0% `[76,100]` | 92.0% `[80,100]` | 52.0% `[32,72]` | 0.0% *(N/A)* | **64.80%** | **54.00%** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | 48.0% `[28,68]` | 44.0% `[28,64]` | 76.0% `[60,92]` | 4.0% `[0,12]` | 48.0% `[28,68]` | 0.0% *(N/A)* | **44.00%** | **36.67%** |
| **Phi-4-multimodal-instruct (vllm FP16 · T4)** | 32.0% `[16,52]` | 40.0% `[20,60]` | 60.0% `[40,80]` | 0.0% `[0,0]` | 16.0% `[4,32]` | 36.0% `[16,52]` | **29.60%** | **30.67%** |
| **deepseek-vl2-tiny (vllm FP16 · T4)** | 8.0% `[0,20]` | 32.0% `[16,52]` | 48.0% `[32,68]` | 0.0% `[0,0]` | 0.0% `[0,0]` | 0.0% *(N/A)* | **17.60%** | **14.67%** |

### 4.2 Deep Dive A: GUI Screen Grounding Breakdown (Icon vs. Text & Center L2 Error)

| Model & Engine Config | Overall Hit Rate (Point-in-BBox) | Text Widget Hit Rate | Icon Widget Hit Rate | Mean Center L2 Error (Normalized Screen) | Avg Output Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Molmo2-8B (vllm BF16 · A100)** | **92.0%** | 91.7% | 92.3% | 0.0538 (~5.4% screen) | 16.0 |
| **UI-TARS-1.5-7B (vllm BF16 · A100)** | **32.0%** | 41.7% | 23.1% | 0.2311 (~23.1% screen) | 23.9 |
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | **96.0%** | 100.0% | 92.3% | 0.0145 (~1.5% screen) | 265.1 |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0187 (~1.9% screen) | 72.1 |
| **Qwen3.5-9B (vLLM FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0442 (~4.4% screen) | 35.1 |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0414 (~4.1% screen) | 23.6 |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0448 (~4.5% screen) | 23.5 |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | **92.0%** | 100.0% | 84.6% | 0.0629 (~6.3% screen) | 22.7 |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | **92.0%** | 91.7% | 92.3% | 0.0446 (~4.5% screen) | 23.6 |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | **72.0%** | 91.7% | 53.9% | 0.1106 (~11.1% screen) | 21.5 |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | **68.0%** | 83.3% | 53.9% | 0.1227 (~12.3% screen) | 21.7 |
| **Step3-VL-10B-FP8 (vllm FP8 · L4)** | **76.0%** | 75.0% | 76.9% | 0.1127 (~11.3% screen) | 139.0 |
| **NVIDIA-Nemotron-Nano-12B-v2-VL-FP8 (vllm FP8-ModelOpt · L4)** | **36.0%** | 41.7% | 30.8% | 0.1522 (~15.2% screen) | 57.1 |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | **36.0%** | 41.7% | 30.8% | 0.1531 (~15.3% screen) | 38.9 |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | **24.0%** | 8.3% | 38.5% | 0.2602 (~26.0% screen) | 53.7 |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | **4.0%** | 0.0% | 7.7% | 0.6576 (~65.8% screen) | 41.8 |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | **88.0%** | 100.0% | 76.9% | 0.0604 (~6.0% screen) | 25.0 |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | **76.0%** | 83.3% | 69.2% | 0.1283 (~12.8% screen) | 19.3 |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | **92.0%** | 91.7% | 92.3% | 0.0440 (~4.4% screen) | 23.8 |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | **4.0%** | 0.0% | 7.7% | 0.6272 (~62.7% screen) | 39.4 |
| **Phi-4-multimodal-instruct (vllm FP16 · T4)** | **0.0%** | 0.0% | 0.0% | 0.4471 (~44.7% screen) | 18.0 |
| **deepseek-vl2-tiny (vllm FP16 · T4)** | **0.0%** | 0.0% | 0.0% | — | 8.3 |

### 4.3 Deep Dive B: Audio Multimodality Paradigm (Native Omni vs. `Whisper + VLM` Cascade)

| Model Config | Audio Mode | Native `input_audio` Score | `Whisper-tiny` Cascade Score | Architectural Insight |
| :--- | :--- | ---: | ---: | :--- |
| **Molmo2-8B (vllm BF16 · A100)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 80.0% `[64,96]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **UI-TARS-1.5-7B (vllm BF16 · A100)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 64.0% `[44,84]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 88.0% `[76,100]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 80.0% `[64,96]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **Qwen3.5-9B (vLLM FP8 · L4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 60.0% `[40,80]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | Vision-Only (Silent Audio Drop) | 0.0% *(text-only blind guess 24.0%)* | — | Server accepted audio payload without HTTP 400; native score remains N/A per model modality support |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 64.0% `[44,80]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | Vision-Only (Silent Audio Drop) | 0.0% *(text-only blind guess 12.0%)* | 56.0% `[36,76]` | Server accepted audio payload without HTTP 400; native score remains N/A per model modality support |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 60.0% `[40,80]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | **Native End-to-End Audio Encoder** | **76.0%** `[60,92]` | — | Directly perceives acoustic events, instruments, speaker traits, and speech semantics without ASR bottleneck |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 60.0% `[40,76]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **Step3-VL-10B-FP8 (vllm FP8 · L4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 44.0% `[24,64]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **NVIDIA-Nemotron-Nano-12B-v2-VL-FP8 (vllm FP8-ModelOpt · L4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 56.0% `[36,76]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 48.0% `[32,68]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | **Native End-to-End Audio Encoder** | **72.0%** `[56,88]` | — | Directly perceives acoustic events, instruments, speaker traits, and speech semantics without ASR bottleneck |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | **Native End-to-End Audio Encoder** | **48.0%** `[28,68]` | — | Directly perceives acoustic events, instruments, speaker traits, and speech semantics without ASR bottleneck |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 56.0% `[36,76]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 44.0% `[24,64]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 72.0% `[52,88]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | Declared Native Audio | 0.0% (0/25 ok) | 0.0% (0/25 ok) | Native audio requests failed on target hardware |
| **Phi-4-multimodal-instruct (vllm FP16 · T4)** | **Native End-to-End Audio Encoder** | **36.0%** `[16,52]` | — | Directly perceives acoustic events, instruments, speaker traits, and speech semantics without ASR bottleneck |
| **deepseek-vl2-tiny (vllm FP16 · T4)** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | 20.0% `[4,36]` | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |

---

## 5. Key Scientific Findings & Engineering Recommendations

1. **Capability Leaders on the Frozen 150-Item Benchmark**
   - **Highest 5-dim (Vision + Video + GUI) average: `74.40%`**, achieved by `Molmo2-8B (vllm BF16 · A100)`.
   - **Highest 6-dim full omni-modal average (including native audio): `67.33%`**, achieved by `Gemma-4-12B-it (vLLM FP8 · L4)`.

2. **Sparse MoE & 3D-Resampler Architectural Findings**
   - **Sparse MoE Dividend (`Kimi-VL-A3B-16B`, 16.4B total / 2.8B active)**: single-stream decode latency drops to **`14.97 ms/tok`** (`2.6×–3.8×` faster than 8B–12B dense models on the same L4 GPU), c=16 concurrent throughput reaches **`202.9 tok/s`**, and `MathVista` scores `76.0%`. Note that uncropped `1280×1280` inputs via native-resolution `MoonViT` exceed the `8,192`-token context ceiling (and ultra-high-res screenshots can emit `2,070` vision embedding tokens against vLLM's default `2,048` encoder cache budget); production deployments should set `--max-model-len 16384` or cap longest image side at `<=1024p`;
   - **High-Ratio Vision Token Compression (`MiniCPM-V-4.5-8B` 3D-Resampler)**: even on a free-tier `T4 AWQ-INT4` node, 3D-Resampler temporal fusion achieves **`76.0%`** on `TaskMeAnything` multi-frame video QA and **`76.0%`** on `ScreenSpot` GUI grounding (`66.40%` 5-dim avg).

3. **Same-GPU Same-Checkpoint Engine Comparison (`SGLang` vs. `vLLM` on `Qwen3-VL-8B-FP8` · L4)**:
   - Peak concurrent output throughput: `vLLM` reaches **`181.4 tok/s` (c=16)** vs. `SGLang` at **`176.2 tok/s` (c=16)**;
   - Warm multi-turn image cache latency (Turns 2–4 Warm P50 TTFT): `vLLM APC` records **`100.8 ms`** vs. `SGLang RadixAttention` at **`120.6 ms`**, with 5-dim capability scores of `68.00%` vs. `71.20%`. Note that this SGLang build accepted audio payloads without raising HTTP 400, so native audio remains scored as unavailable per model modality support.

4. **Quantization Precision & Cross-Tier Hardware Ablation (`BF16` vs. `L4 FP8` vs. `T4 AWQ-INT4`)**:
   - Switching `Qwen3-VL-8B` on `L4 (sm_89)` from `BF16` to native `FP8 + FP8 KV Cache` raises peak throughput from `109.1` to **`181.4 tok/s` (`1.66×`)**, with 5-dim accuracy shifting from `66.40%` to `68.00%`;
   - Comparing against free-tier `T4 AWQ-INT4 (float16)` (`57.9 tok/s` peak, `64.80%` 5-dim), `L4 FP8` delivers a **`3.13×` throughput speedup** while `T4 AWQ-INT4` preserves solid offline evaluation fidelity (`+3.20` pp delta).

5. **Visual Resolution Budgeting & Multi-Turn Prefix Caching**
   - Reducing input resolution from `1280×1280` to `768×768` across 21 complete configurations yields an average P50 TTFT change of **`-43.3%`**.
   - On `1024×1024` multi-turn queries, prefix-cache reuse reaches a peak cold-vs-warm TTFT speedup of **`29.70×`** (`deepseek-vl2-tiny (vllm FP16 · T4)`).

6. **GUI Screen Element Grounding (Agent Dimension)**
   - Top GUI grounding run on the 150-item archive: **`Molmo2-8B (vllm BF16 · A100)` (`92.0%` overall Point-in-BBox, Text `91.7%` vs. Icon `92.3%`, mean normalized center L2 error `0.0538`)**.

7. **`Qwen4-35B-A3B` Dual-Track Measurement**
   - **`Qwen4-35B-A3B (vLLM W4A16 · L4)`**: peak VRAM **`19952 MiB`**, c=1 P50 TTFT `2606.9 ms`, c=1 TPOT `133.28 ms/tok`, peak throughput **`24.5 tok/s` (c=16)**, and 5-dim Vision+Video+GUI average **`78.80%`** (MMMU `50.0%` / MathVista `68.0%` / OCRBench `92.0%` / GUI `96.0%` / Video `88.0%`) (MMMU valid responses: 13/24).

---

## 6. Reproduction Guide

Reproducing the exact paired multi-scale benchmark requires the frozen 150-item archive `eval_bundle.tar.gz` (SHA-256: `6a94f04d75d70b29332728bee7bc13e9cab282e5e96b2fed434ab5441b92090a`). Running `scripts/build_bundle_remote.py` creates a fresh bundle revision; record the new manifest checksum before comparing runs.

```bash
# 1. Run local unit tests (scoring, GUI coordinate parsing, SSE metrics, SVG geometry, Mermaid gate)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. Upload the identical frozen archive and source package to each allocated Colab node
tar -czf /tmp/mm-colab-src.tar.gz src
colab upload -s l4 eval_bundle.tar.gz /content/eval_bundle.tar.gz
colab upload -s l4 /tmp/mm-colab-src.tar.gz /content/src_pkg.tar.gz
colab exec -s l4 -f scripts/unpack_remote.py

# 3. Provision inference engine and execute one --worker assignment per node
colab exec -s l4 -f scripts/setup_sglang_venv.py --timeout 0
PYTHONPATH=src python3 scripts/run_multiscale_experiments.py --worker l4=qwen3_vl_4b_sglang_bf16
# For Gemma 4 E4B on T4 with vLLM 0.34.0, also apply the SM75 attention patch
colab exec -s t4 -f scripts/setup_vllm_node.py --timeout 0
colab exec -s t4 -f scripts/setup_gemma4_t4_attention.py
# Release all Colab sessions once artifacts are downloaded and verify cleanup
colab stop --all
colab sessions

# 4. Regenerate all SVG charts, REPORT.md, and README.md from results/*.json
PYTHONPATH=src python3 scripts/generate_report.py
```
