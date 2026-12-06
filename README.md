# Multi-Scale Multimodal Colab Benchmark (<7B / 7B–21B / 24B–35B)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/forrestIsRunning/multimodal-slm-colab-bench/blob/main/notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

Empirical multi-scale benchmark of open-source multimodal models on Google Colab using SGLang / vLLM, comparing serving throughput/latency and 6-dimension multimodal capabilities. See the full [Scientific Report](./REPORT.md) for methodology, confidence intervals, and ablations.

## Highlights

- **Live Colab Coverage**: 12 × `NVIDIA L4`, 4 × `Tesla T4` (16 end-to-end runs). Raw summaries and per-item logs are stored in [`results/`](./results/).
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
| **Qwen4-35B-A3B (vLLM W4A16 · L4)** | L4 | `24.5` (c=16) | `2606.9` | 96.0% | 88.0% | 0.0% *(N/A)* | **78.80%** | **65.67%** |
| **Kimi-VL-A3B-16B (vLLM FP8 · L4)** | L4 | `202.9` (c=16) | `275.4` | 92.0% | 56.0% | 0.0% *(N/A)* | **72.00%** | **60.00%** |
| **Qwen3.5-9B (vLLM FP8 · L4)** | L4 | `176.3` (c=16) | `300.2` | 92.0% | 68.0% | 0.0% *(N/A)* | **71.20%** | **59.33%** |
| **Qwen3-VL-8B (SGLang FP8 · L4)** | L4 | `176.2` (c=16) | `282.9` | 92.0% | 64.0% | 0.0% *(N/A)* | **71.20%** | **59.33%** |
| **Qwen3-VL-8B (vLLM FP8 · L4)** | L4 | `181.4` (c=16) | `338.4` | 92.0% | 68.0% | 0.0% *(N/A)* | **68.00%** | **56.67%** |
| **Qwen3-VL-4B-Instruct (sglang BF16 · L4)** | L4 | `229.2` (c=16) | `175.8` | 92.0% | 60.0% | 0.0% *(N/A)* | **67.20%** | **56.00%** |
| **Qwen3-VL-8B (vLLM BF16 · L4)** | L4 | `109.1` (c=16) | `304.7` | 92.0% | 56.0% | 0.0% *(N/A)* | **66.40%** | **55.33%** |
| **Gemma-4-12B-it (vLLM FP8 · L4)** | L4 | `180.6` (c=16) | `162.6` | 72.0% | 64.0% | 76.0% | **65.60%** | **67.33%** |
| **gemma-4-26B-A4B-it (vllm W4A16-AWQ · L4)** | L4 | `80.9` (c=16) | `343.7` | 68.0% | 64.0% | 0.0% *(N/A)* | **62.40%** | **52.00%** |
| **Mistral-Small-3.2-24B-Instruct-2506 (vllm W4A16-AWQ · L4)** | L4 | `53.8` (c=8) | `1069.0` | 36.0% | 36.0% | 0.0% *(N/A)* | **54.40%** | **45.33%** |
| **MiniCPM-o-2.6-8B (vLLM BF16 · L4)** | L4 | `151.5` (c=16) | `361.6` | 24.0% | 52.0% | 72.0% | **52.80%** | **56.00%** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · L4)** | L4 | `89.0` (c=16) | `235.8` | 4.0% | 48.0% | 48.0% | **47.20%** | **47.33%** |
| **GLM-4.6V-Flash (vllm W4A16-AWQ · T4)** | T4 | `41.5` (c=8) | `1380.5` | 88.0% | 76.0% | 0.0% *(N/A)* | **72.00%** | **60.00%** |
| **MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)** | T4 | `63.5` (c=8) | `732.4` | 76.0% | 76.0% | 0.0% *(N/A)* | **66.40%** | **55.33%** |
| **Qwen3-VL-8B (vLLM AWQ-INT4 · T4)** | T4 | `57.9` (c=8) | `953.1` | 92.0% | 52.0% | 0.0% *(N/A)* | **64.80%** | **54.00%** |
| **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** | T4 | `67.6` (c=16) | `429.4` | 4.0% | 48.0% | 0.0% *(N/A)* | **44.00%** | **36.67%** |

![6-Dim Capability](./assets/capability_6dim_grouped.svg)

![Concurrency Scaling](./assets/concurrency_scaling.svg)

![Ablation Speedup](./assets/ablation_speedup.svg)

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
