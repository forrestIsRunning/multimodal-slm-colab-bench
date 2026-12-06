# Multi-Scale Multimodal Colab Benchmark (<7B / 7B–21B / 24B–35B)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/forrestIsRunning/multimodal-slm-colab-bench/blob/main/notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

在 Google Colab 上实测开源多模态模型，使用 SGLang / vLLM 比较服务性能与六维能力。完整方法与数据表见 [科学报告](./REPORT.md)。

## 核心特性

- **Colab 实测配置**覆盖 12 组 `NVIDIA L4`、4 组 `Tesla T4`。原始汇总与逐题输出保存在 [results](./results/)。
- **推理加速正交消融（Track A）**：统一 SSE 流式接口实测 `TTFT (P50/P95/P99)`、`TPOT`、`c=1..16` 并发吞吐，涵盖 **`SGLang` vs. `vLLM` 引擎对决**、**`BF16` vs. `FP8` vs. `AWQ-INT4` 量化对比**、**`384p/768p/1280p` 视觉分辨率预算** 与 **多轮看图前缀缓存复用（RadixAttention / APC）**。
- **统一六维全模态评测（Track B，150 题冻结基准 + 95% Bootstrap CI）**：
  1. `MMMU`（跨学科大学原理图推理）
  2. `MathVista`（视觉数学与几何思维链）
  3. `OCRBench`（高密度文档、票据 KIE 与图表识别）
  4. **`ScreenSpot`（GUI 屏幕元素定位 — 必测 Agent 项：Icon vs Text 落框率 + 中心 L2 误差）**
  5. **`TaskMeAnything-VideoQA`（多帧时序视频动作与空间关系推理 — 必测视频项）**
  6. **`MMAU + VoiceBench`（原生端到端音频理解 vs `Whisper-tiny + VLM` 级联对照 — 必测音频项）**

## 实测总览榜单

- **Qwen4-35B-A3B (vLLM W4A16 · L4)** 使用 149 题评测包修订版（MMMU 24 题）。与原始 150 题归档相比，共有 20 条同 ID 的 MMMU 清单记录和 25 个同名媒体文件内容不同。图表保留该组实测结果，能力分数仅供描述性比较，逐题配对比较限于同一归档。
- **gemma-4-E4B-it (vllm W4A16-AWQ · T4)** 为 T4 兼容性实验。原生音频编码器遇到 BF16/FP16 类型不匹配，随后 ASR 级联请求也未成功。该行保留已测服务性能与视觉得分。

![Pareto Frontier](./assets/pareto_frontier.svg)

| 模型与引擎配置 | GPU | 峰值输出吞吐 (tok/s) | 单流 TTFT P50 (ms) | GUI 屏幕定位 | 视频时序理解 | 原生音频理解 | **五维视觉+视频+GUI均分** | **六维全模态均分** |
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

## 仓库目录结构

- [`REPORT.md`](./REPORT.md)：完整科学评测报告（实验方法论、全量性能/能力子表、置信区间与选型结论）
- [`src/mm_colab_bench/`](./src/mm_colab_bench/)：核心评测框架（`datasets.py`, `perf_bench.py`, `evaluator.py`, `scoring.py`, `runner.py`, `orchestrator.py`, `report_gen.py`）
- [`scripts/`](./scripts/)：Colab 多卡并发编排器与远端单节点批处理脚本
- [`notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb`](./notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb)：Colab 单机一键复现实验 Notebook
- [`results/`](./results/)：实测产出的全部 `<run_id>.json` 汇总与 `<run_id>_items.jsonl` 逐题原始输出日志
- [`tests/`](./tests/)：评分器、坐标尺度自适应解析器、流式指标统计与报表生成单元测试

## 快速复现

```bash
pip install -e .
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/generate_report.py
```
