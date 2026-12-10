# Multimodal Colab Benchmark V2

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

V2 reruns **13 multimodal models** on Colab T4, L4, and A100 GPUs with **2,048–3,072 output tokens** for capability evaluation. Serving tests scale to **32 concurrent requests** and include **4 throughput ablations** of Qwen3-VL-8B FP8 on L4. [V2 scientific report](./REPORT.md)

## V2 Leaderboard

**5-Dim** averages MMMU STEM, MathVista, OCR and charts, GUI grounding, and video. **6-Dim** also includes native audio, counting unsupported audio as zero in the average and showing a dash in the Native Audio column. `c=32` throughput uses the same concurrency for every run. Peak throughput is the highest observed value across the sweep. TTFT is median time to first token at `c=1`.

| Rank | Model | GPU / precision | 5-Dim | 6-Dim | c=32 (tok/s) | Peak (tok/s) | c=1 TTFT P50 (ms) | GUI | Video | Native Audio |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | [Step3-VL-10B](./results_v2/v2_step3_vl_10b_l4_fp8.json) | L4 / FP8 | **77.60%** | **64.67%** | 63.8 | 63.8 (c=32) | 1307.3 | 80% | 80% | — |
| 2 | [Molmo2-8B](./results_v2/v2_molmo2_8b_a100_bf16.json) | A100 / BF16 | **76.00%** | **63.33%** | 478.8 | 478.8 (c=32) | 153.8 | 92% | 80% | — |
| 3 | [Qwen3.5-9B](./results_v2/v2_qwen35_9b_l4_fp8.json) | L4 / FP8-Dynamic | **76.00%** | **63.33%** | 234.8 | 234.8 (c=32) | 238.2 | 92% | 72% | — |
| 4 | [GLM-4.6V-Flash](./results_v2/v2_glm46v_flash_t4_awq.json) | T4 / W4A16-AWQ | **73.60%** | **61.33%** | 56.5 | 56.5 (c=32) | 1168.6 | 88% | 76% | — |
| 5 | [Kimi-VL-A3B](./results_v2/v2_kimi_vl_a3b_l4_fp8.json) | L4 / FP8-Online | **72.00%** | **60.00%** | 267.4 | 267.4 (c=32) | 267.0 | 96% | 56% | — |
| 6 | [MiniCPM-V-4.5](./results_v2/v2_minicpm_v45_8b_t4_awq.json) | T4 / AWQ-INT4 | **72.00%** | **60.00%** | 88.2 | 89.0 (c=16) | 706.8 | 80% | 76% | — |
| 7 | [Qwen3-VL-4B](./results_v2/v2_qwen3_vl_4b_l4_bf16.json) | L4 / BF16 | **71.20%** | **59.33%** | 336.5 | 336.5 (c=32) | 169.0 | 92% | 60% | — |
| 8 | [Qwen3-VL-8B](./results_v2/v2_qwen3_vl_8b_l4_fp8.json) | L4 / FP8 | **71.20%** | **59.33%** | 221.9 | 221.9 (c=32) | 332.2 | 92% | 64% | — |
| 9 | [Gemma-4-12B](./results_v2/v2_gemma4_12b_l4_fp8.json) | L4 / FP8-Dynamic | **66.40%** | **71.33%** | 295.7 | 295.7 (c=32) | 152.9 | 68% | 64% | 96% |
| 10 | [Nemotron-Nano-12B-VL](./results_v2/v2_nemotron_nano_12b_l4_fp8.json) | L4 / FP8-ModelOpt | **64.80%** | **54.00%** | 84.3 | 84.3 (c=32) | 614.3 | 44% | 68% | — |
| 11 | [UI-TARS-1.5-7B](./results_v2/v2_ui_tars_15_7b_a100_bf16.json) | A100 / BF16 | **53.60%** | **44.67%** | 598.1 | 598.1 (c=32) | 140.2 | 32% | 44% | — |
| 12 | [MiniCPM-o-2.6](./results_v2/v2_minicpm_o26_8b_l4_bf16.json) | L4 / BF16 | **52.80%** | **56.00%** | 160.8 | 160.8 (c=32) | 344.2 | 20% | 56% | 72% |
| 13 | [Phi-4-multimodal](./results_v2/v2_phi4_multimodal_l4_fp16.json) | L4 / FP16 | **39.20%** | **41.33%** | 162.3 | 162.3 (c=32) | 357.4 | 8% | 44% | 52% |

![V2 5-Dim accuracy versus c=32 throughput Pareto frontier](./assets/v2_pareto_frontier.svg)

## V1 to V2 Capability Changes

The paired results compare the V1 baseline, nominally capped at 512 output tokens, with the larger V2 budgets. The report details configuration changes, 95% confidence intervals, and remaining length stops. [Paired results](./REPORT.md#table-2-paired-v1-vs-v2-capability-uplift)

![V1 to V2 changes in 5-Dim and 6-Dim scores](./assets/v2_v1_uplift.svg)

## Qwen3-VL-8B FP8 Throughput on L4

The four configurations measure eager mode, CUDA Graphs, a higher sequence cap with FP8 KV cache, and chunked prefill. [Throughput ablation](./REPORT.md#table-3-qwen3-vl-8b-fp8-on-l4-throughput-ablation)

![Qwen3-VL-8B FP8 throughput ablations on L4](./assets/v2_throughput_ablation.svg)

## Colab GPU Hardware Profiles & Model Capacity Guide

Understanding the compute, memory bandwidth, and precision constraints of each Google Colab GPU tier is essential for interpreting serving throughput (`tok/s`), decode latency (`TPOT`), and quantization choices.

| GPU Tier | Arch (SM) | VRAM & Memory Type | Memory Bandwidth | FP16 / BF16 Tensor TFLOPS | FP8 Tensor TFLOPS | TDP | Practical Single-GPU Multimodal Capacity |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Tesla T4** | Turing (`sm_75`) | `16 GB` GDDR6 | `320 GB/s` | `65` *(FP16 only, no native BF16)* | *Not Supported* | `70W` | `<4B` in FP16 (`~7 GB`), or **`7B–10B` in W4A16 AWQ/GPTQ INT4** (`~11–13 GB` peak; `~9B–10B` is the KV-cache ceiling) |
| **NVIDIA L4** | Ada Lovelace (`sm_89`) | `24 GB` GDDR6 | `300 GB/s` | `121` (242 sparse) | **`242`** (485 sparse) | `72W` | **`7B–10B` in BF16 or FP8**, **`12B`-class in FP8** or **`26B`-class in W4A16-AWQ**, and up to `35B-A3B` W4A16 with disk/CPU offload |
| **NVIDIA A100 SXM** | Ampere (`sm_80`) | `40 GB` HBM2 / `80 GB` HBM2e | `1,555` / `2,039 GB/s` | `312` (624 sparse) | *Not Supported* | `400W` | **40 GB**: `14B–16B` BF16 or `30B–35B` W4A16; **80 GB**: `30B–38B` BF16 or `70B–109B` MoE in W4A16 (use Marlin INT4/INT8, not FP8) |
| **NVIDIA H100 SXM** | Hopper (`sm_90`) | `80 GB` HBM3 | `3,350 GB/s` | `989` (1,979 sparse) | **`1,979`** (3,958 sparse) | `700W` | **`27B–38B` in BF16 or FP8** and **`70B–109B` MoE in INT4**, subject to context and KV cache size |

NVIDIA specifications cover the hardware columns. The capacity ranges are estimates. [T4 and L4](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=40) · [A100 SXM](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf#page=1) · [H100 SXM](https://www.nvidia.com/en-us/data-center/h100/)

- **Memory bandwidth and decode speed (`TPOT`).** Single-stream decoding often depends on memory bandwidth and the amount of model weights read per token. Activating fewer expert weights per token can reduce memory traffic for sparse MoE models.
- **Hardware precision matching.** L4 and H100 have native FP8 Tensor Cores. The V2 T4 runs use FP16 activations, 4-bit AWQ weights, and eager execution. A100 provides native BF16. Weight-only INT4 and INT8 kernels can reduce its weight memory footprint.
- **Quick VRAM Sizing Formula** estimates peak memory as $\text{VRAM}_{\text{total}} \approx \text{Weights} + \text{Encoder and activation memory} + \text{KV cache}$. Allow roughly 1–3 GB for vision and audio encoders and activations, and 2–8 GB for the KV cache. Capping image resolution (`<=768p–1024p`) and context length (`8192`) is the fastest way to fit larger multimodal checkpoints cleanly on `16 GB`–`24 GB` Colab GPUs.

## Repository Structure

- [`REPORT.md`](./REPORT.md) is the current V2 scientific report with methodology, 95% confidence intervals, and full results.
- [`results_v2/`](./results_v2/) contains the measured V2 run summaries and per-item logs.
- [`results/`](./results/) archives the historical V1 runs, including the nominal 512-token baseline and its exceptions.
- [`src/mm_colab_bench/`](./src/mm_colab_bench/) contains the evaluation and serving benchmark framework.
- [`scripts/`](./scripts/) contains Colab setup, experiment orchestration, and report generation.
- The standalone Colab notebook runs a V1 example and writes its results and report to `/content/bench-run/`. [Notebook](./notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/forrestIsRunning/multimodal-slm-colab-bench/blob/main/notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb)
- [`tests/`](./tests/) covers scoring, serving metrics, charts, and report generation.

## Quick Reproduction

Regenerate the report, README, and charts from the archived measurements and run the local tests. For Colab reruns, follow the [V2 reproduction guide](./REPORT.md#reproduce).

```bash
PYTHONPATH=src python3 scripts/generate_report.py
python3 -m pip install -e .
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
