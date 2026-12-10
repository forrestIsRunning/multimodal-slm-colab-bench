# Multi-Scale Multimodal Colab Benchmark (<7B / 7B–21B / 24B–35B)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/forrestIsRunning/multimodal-slm-colab-bench/blob/main/notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

Empirical multi-scale benchmark of open-source multimodal models on Google Colab using SGLang / vLLM, comparing serving throughput/latency and 6-dimension multimodal capabilities. See the full [Scientific Report](./REPORT.md) for methodology, confidence intervals, and ablations.

## V2 Uncapped & Throughput-Optimized Highlights

V2 reran the frozen 150-item evaluation with 2,048–3,072 output-token budgets and profiled serving through 32 concurrent requests. Score changes below compare the archived V1 and V2 runs. [V2 scientific report](./REPORT_V2.md)

- **Step3-VL-10B** led the V2 cohort with a **77.60%** five-dimension average across vision, video, and GUI tasks, up **16.00 percentage points** from V1.
- **Phi-4-multimodal** moved from T4 to L4 as video accuracy rose from **16% to 44%** and native audio accuracy rose from **36% to 52%**.
- The five-dimension average rose **6.40 points** for **Nemotron-Nano-12B** and **5.60 points** for **MiniCPM-V-4.5**. **Qwen3.5-9B** gained **4.80 points** on L4, matching the **76.00%** achieved by Molmo2-8B on A100.
- **Gemma-4-12B** improved native audio accuracy from **76% to 96%** and led the V2 six-dimension ranking at **71.33%**.
- **Qwen3-VL-4B** matched **Qwen3-VL-8B** on five-dimension accuracy at **71.20%**. On L4, the 4B model peaked at **336.5 tok/s** and the 8B model peaked at **221.9 tok/s**.
- The **Qwen3-VL-8B** L4 ablation peaked at **101.3 → 127.7 → 219.7 → 218.4 tok/s** across eager execution, CUDA graphs, CUDA graphs with 64 sequences and FP8 KV cache, and the same setup with chunked prefill. The eager run measured **101.0 tok/s** at concurrency 32.

![V2 accuracy and throughput Pareto frontier](./assets/v2_pareto_frontier.svg)

![V2 Qwen3-VL-8B throughput ablation](./assets/v2_throughput_ablation.svg)

## Highlights

- **Live Colab Coverage**: 2 × `NVIDIA A100-SXM4-40GB`, 14 × `NVIDIA L4`, 6 × `Tesla T4` (22 end-to-end runs). Raw summaries and per-item logs are stored in [`results/`](./results/).
- **Track A — Serving Acceleration Ablations**: Unified SSE streaming measurements of `TTFT (P50/P95/P99)`, `TPOT`, `c=1..16` concurrency scaling, **`SGLang` vs. `vLLM` engine comparisons**, **`BF16` vs. `FP8` vs. `AWQ/GPTQ INT4` quantization**, **`384p/768p/1280p` resolution budgeting**, and **multi-turn prefix caching (`RadixAttention` / `APC`)**.
- **Track B — Unified 6-Dimension Evaluation (150 frozen items + 95% Bootstrap CI)**:
  1. `MMMU` (College-level STEM & humanities diagrams)
  2. `MathVista` (Visual mathematical reasoning)
  3. `OCRBench` (Dense OCR, document KIE & charts)
  4. **`ScreenSpot` (GUI Screen Element Grounding — Mandatory Agent Metric: Icon vs. Text Point-in-BBox + Center L2 Error)**
  5. **`TaskMeAnything-VideoQA` (Multi-frame temporal video understanding — Mandatory Video Metric)**
  6. **`MMAU + VoiceBench` (Native end-to-end audio understanding vs. `Whisper-tiny + VLM` cascade — Mandatory Audio Metric)**

## Leaderboard Overview

- **Qwen4-35B-A3B (vLLM W4A16 · L4)** used the 149-item bundle revision (24 MMMU items). Compared with the original 150-item archive, 20 MMMU manifest entries sharing the same IDs and 25 same-named media files differ. Charts retain this measured run, while capability scores are presented for descriptive reference only; item-level paired comparisons are restricted to the identical archive.
- **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** is a T4 compatibility diagnostic run. Its native audio encoder hit a BF16/FP16 dtype mismatch on Turing SM75, and subsequent ASR-cascade requests also failed. This row retains its measured serving performance and vision capability scores.

![Pareto Frontier](./assets/pareto_frontier.svg)

| Model & Engine Config | GPU | Peak Throughput (tok/s) | c=1 TTFT P50 (ms) | GUI Grounding | Video Temporal | Native Audio | **5-Dim Vision+Video+GUI Avg** | **6-Dim Full Omni Avg** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Molmo2-8B (vllm BF16 · A100)** | A100-SXM4-40GB | `143.0` (c=16) | `176.1` | 92.0% | 80.0% | 0.0% *(N/A)* | **74.40%** | **62.00%** |
| **UI-TARS-1.5-7B (vllm BF16 · A100)** | A100-SXM4-40GB | `192.5` (c=16) | `121.7` | 32.0% | 44.0% | 0.0% *(N/A)* | **52.80%** | **44.00%** |
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | L4 | `24.5` (c=16) | `2606.9` | 96.0% | 88.0% | 0.0% *(N/A)* | **78.80%** | **65.67%** |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | L4 | `202.9` (c=16) | `275.4` | 92.0% | 56.0% | 0.0% *(N/A)* | **72.00%** | **60.00%** |
| **Qwen3.5-9B (vLLM FP8 · L4)** | L4 | `176.3` (c=16) | `300.2` | 92.0% | 68.0% | 0.0% *(N/A)* | **71.20%** | **59.33%** |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | L4 | `176.2` (c=16) | `282.9` | 92.0% | 64.0% | 0.0% *(N/A)* | **71.20%** | **59.33%** |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | L4 | `181.4` (c=16) | `338.4` | 92.0% | 68.0% | 0.0% *(N/A)* | **68.00%** | **56.67%** |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | L4 | `229.2` (c=16) | `175.8` | 92.0% | 60.0% | 0.0% *(N/A)* | **67.20%** | **56.00%** |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | L4 | `109.1` (c=16) | `304.7` | 92.0% | 56.0% | 0.0% *(N/A)* | **66.40%** | **55.33%** |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | L4 | `180.6` (c=16) | `162.6` | 72.0% | 64.0% | 76.0% | **65.60%** | **67.33%** |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | L4 | `80.9` (c=16) | `343.7` | 68.0% | 64.0% | 0.0% *(N/A)* | **62.40%** | **52.00%** |
| **Step3-VL-10B-FP8 (vllm FP8 · L4)** | L4 | `54.7` (c=8) | `1159.8` | 76.0% | 56.0% | 0.0% *(N/A)* | **61.60%** | **51.33%** |
| **NVIDIA-Nemotron-Nano-12B-v2-VL-FP8 (vllm FP8-ModelOpt · L4)** | L4 | `66.8` (c=16) | `676.0` | 36.0% | 60.0% | 0.0% *(N/A)* | **58.40%** | **48.67%** |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | L4 | `53.8` (c=8) | `1069.0` | 36.0% | 36.0% | 0.0% *(N/A)* | **54.40%** | **45.33%** |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | L4 | `151.5` (c=16) | `361.6` | 24.0% | 52.0% | 72.0% | **52.80%** | **56.00%** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | L4 | `89.0` (c=16) | `235.8` | 4.0% | 48.0% | 48.0% | **47.20%** | **47.33%** |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | T4 | `41.5` (c=8) | `1380.5` | 88.0% | 76.0% | 0.0% *(N/A)* | **72.00%** | **60.00%** |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | T4 | `63.5` (c=8) | `732.4` | 76.0% | 76.0% | 0.0% *(N/A)* | **66.40%** | **55.33%** |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | T4 | `57.9` (c=8) | `953.1` | 92.0% | 52.0% | 0.0% *(N/A)* | **64.80%** | **54.00%** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | T4 | `67.6` (c=16) | `429.4` | 4.0% | 48.0% | 0.0% *(N/A)* | **44.00%** | **36.67%** |
| **Phi-4-multimodal-instruct (vllm FP16 · T4)** | T4 | `32.9` (c=4) | `1333.1` | 0.0% | 16.0% | 36.0% | **29.60%** | **30.67%** |
| **deepseek-vl2-tiny (vllm FP16 · T4)** | T4 | `4.8` (c=4) | `10839.5` | 0.0% | 0.0% | 0.0% *(N/A)* | **17.60%** | **14.67%** |

![6-Dim Capability](./assets/capability_6dim_grouped.svg)

![Concurrency Scaling](./assets/concurrency_scaling.svg)

![Ablation Speedup](./assets/ablation_speedup.svg)

## Colab GPU Hardware Profiles & Model Capacity Guide

Understanding the compute, memory bandwidth, and precision constraints of each Google Colab GPU tier is essential for interpreting serving throughput (`tok/s`), decode latency (`TPOT`), and quantization choices:

| GPU Tier | Arch (SM) | VRAM & Memory Type | Memory Bandwidth | FP16 / BF16 Tensor TFLOPS | FP8 Tensor TFLOPS | TDP | Practical Single-GPU Multimodal Capacity |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Tesla T4** | Turing (`sm_75`) | `16 GB` GDDR6 | `300 GB/s` | `65` *(FP16 only, no native BF16)* | *Not Supported* | `70W` | `<4B` in FP16 (`~7 GB`), or **`7B–10B` in W4A16 AWQ/GPTQ INT4** (`~11–13 GB` peak; `~9B–10B` is the KV-cache ceiling) |
| **NVIDIA L4** | Ada Lovelace (`sm_89`) | `24 GB` GDDR6 | `300 GB/s` | `121` (242 sparse) | **`242`** (485 sparse) | `72W` | **`7B–10B` in BF16/FP8**, **`12B–26B` in FP8 or W4A16-AWQ** (`~18–21 GB` peak), and up to `35B-A3B` W4A16 with disk/CPU offload |
| **NVIDIA A100** | Ampere (`sm_80`) | `40 GB` HBM2 / `80 GB` HBM2e | `1,555` / `2,039 GB/s` | `312` (624 sparse) | *Not Supported* | `400W` | **40 GB**: `14B–16B` BF16 or `30B–35B` W4A16; **80 GB**: `30B–38B` BF16 or `70B–109B` MoE in W4A16 (use Marlin INT4/INT8, not FP8) |
| **NVIDIA H100** | Hopper (`sm_90`) | `80 GB` HBM3 (SXM) / HBM2e (PCIe) | `3,350` / `2,000 GB/s` | `989` (1,979 sparse, SXM) | **`1,979`** (3,958 sparse, SXM) | `700W` | **`27B–38B` in BF16/FP8**, and **`70B–109B` MoE** (e.g., `Llama-4-Scout`, `GLM-4.5V`) in native FP8/INT4 at high concurrency |

- **Why Memory Bandwidth Governs Decode Speed (`TPOT`)**: Autoregressive token generation is predominantly memory-bandwidth-bound. Because `T4` and `L4` share `300 GB/s` GDDR6 bandwidth, dense `8B–12B` models saturate around `~55–65 ms/tok` single-stream `TPOT`, whereas **sparse MoE models** (e.g., `Kimi-VL-A3B` with only `2.8B` active weights read per token) cut decode latency down to `~15 ms/tok`.
- **Hardware Precision Matching**: Enable **native `FP8` (`W8A8`)** on `L4` (`sm_89`) and `H100` (`sm_90`) for `1.6×+` throughput gains; on `T4` (`sm_75`) force `--dtype float16 --enforce-eager` with `AWQ/GPTQ W4A16`; on `A100` (`sm_80`) stick to `BF16` or `W4A16/W8A16` Marlin kernels since Ampere lacks native FP8 Tensor Cores.
- **Quick VRAM Sizing Formula**: $\text{VRAM}_{\text{total}} \approx \text{Weights} + \text{ViT/Audio Encoders and Activations (1-3 GB)} + \text{KV Cache (2-8 GB)}$. Capping image resolution (`<=768p–1024p`) and context length (`8192`) is the fastest way to fit larger multimodal checkpoints cleanly on `16 GB`–`24 GB` Colab GPUs.

## Repository Structure

- [`REPORT.md`](./REPORT.md): Complete scientific benchmark report (methodology, serving/capability tables, 95% CIs, and engineering recommendations)
- [`src/mm_colab_bench/`](./src/mm_colab_bench/): Core evaluation framework (`datasets.py`, `perf_bench.py`, `evaluator.py`, `scoring.py`, `runner.py`, `orchestrator.py`, `report_gen.py`)
- [`scripts/`](./scripts/): Multi-node Colab orchestrators and remote node setup/batch scripts
- [`notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb`](./notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb): Standalone Colab reproduction notebook
- [`results/`](./results/): Measured `<run_id>.json` summaries and `<run_id>_items.jsonl` per-item outputs
- [`tests/`](./tests/): Unit tests for scoring, GUI coordinate parsing, SSE metrics, SVG geometry, and report generation

## Quick Reproduction

```bash
pip install -e .
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/generate_report.py
```
