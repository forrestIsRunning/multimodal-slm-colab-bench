# V2 Multimodal Capability & Serving Report

V2 contains **13 capability reruns with serving measurements** and **4 serving-only ablations** on Colab T4, L4 and A100 GPUs. The ablations have empty item logs because they ran Track A only. The V1 archive retains all 22 historical run summaries and per-item logs. [V2 results](./results_v2/) · [V1 results archive](./results/)

- **Step3-VL-10B** leads 5-Dim at **77.60% (+16.00 pp)**. Its MMMU score rose 40% → 64% and MathVista rose 44% → 72%.
- **Phi-4-multimodal** improved on video (**16% → 44%**) and native audio (**36% → 52%**). This pair also moved from T4 to L4.
- **Nemotron-Nano-12B-VL** gained **+6.40 pp** and **MiniCPM-V-4.5** gained **+5.60 pp** on 5-Dim. **Qwen3.5-9B** gained **+4.80 pp**, matching A100 Molmo2-8B at **76.00%** from an L4.
- **Gemma-4-12B** improved native audio (**76% → 96%**) and leads 6-Dim at **71.33%**.
- **Qwen3-VL-4B** matches the 8B configuration at **71.20%** on 5-Dim and reaches **336.5 tok/s** on L4 at `c=32`.

## Experimental methodology

- **Track B capability.** V2 relaxes the nominal V1 512-token generation cap to **2,048 tokens** for most models and **3,072** for Step3-VL-10B and Kimi-VL-A3B. Table 2 records V1 exceptions and server configuration changes. The frozen V2 bundle evaluates 25 items per dimension, with a separate ASR cascade for unsupported native audio.
- **Length accounting.** The evaluator records the server's `finish_reason` per item. Each dimension's `length_truncated_count` counts explicit `finish_reason=length` events. The larger budgets still permit length stops. Truncation and correctness are recorded independently.
- **Track A serving.** The concurrency sweep uses synthetic 768×768 image prompts with up to 96 output tokens at `c=1, 4, 8, 16, 32`. V2 full runs raise the nominal V1 vLLM `--max-num-seqs` cap from 8 to **16, 32 or 64**. CUDA Graphs are allowed on the L4 and A100 full runs. The two T4 configurations explicitly keep eager mode. Track A uses its own token budget.
- **GPU memory.** `vram_peak_mib` is the maximum observed device memory use across server-ready, Track A stage and end-of-run samples. These are sampled measurements in MiB. A transient allocation between samples may exceed the observed maximum. [Runner](./src/mm_colab_bench/runner.py) · [Evaluator](./src/mm_colab_bench/evaluator.py)

```mermaid
flowchart TD
    setup["V2 Engine Config"] --> serve["Track A Serving"]
    setup --> capability["Track B Capability"]
    setup --> ablation["L4 Ablation"]
    serve --> sweep["Concurrency 1 to 32"]
    capability --> bundle["Frozen 150 Items"]
    bundle --> score["Scores and Length"]
    ablation --> sweep
    sweep --> archive["V2 JSON Archive"]
    score --> archive
    history["V1 JSON Archive"] --> compare["Paired V1 vs V2"]
    archive --> compare
```

## Table 1. V2 capability leaderboard

Ranks follow 5-Dim macro accuracy, with 6-Dim as the score tiebreaker. 5-Dim equally weights MMMU STEM, MathVista, OCR/chart, GUI grounding and video. 6-Dim adds native audio with equal weight. For models without native audio, the audio contribution is fixed at 0 and the table shows a dash in the audio column. ASR cascade scores are excluded from both averages.

The 95% confidence intervals are percentile intervals from 10,000 bootstrap replicates with seed 42. Each replicate resamples items with replacement separately within each dimension and averages the resulting dimension scores. These intervals describe item-level uncertainty within a run. The truncation total includes any ASR cascade items, shown separately in the final column.

| Rank | V2 model | GPU / precision | 5-Dim | 95% CI | 6-Dim | 95% CI | MMMU | MathVista | OCR | GUI | Video | Native audio | `length_truncated_count` | Of which ASR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | [Step3-VL-10B](./results_v2/v2_step3_vl_10b_l4_fp8.json) | L4 / FP8 | **77.60%** | 70.40–84.80% | **64.67%** | 58.67–70.67% | 64% | 72% | 92% | 80% | 80% | — | 27 | 12 |
| 2 | [Molmo2-8B](./results_v2/v2_molmo2_8b_a100_bf16.json) | A100 / BF16 | **76.00%** | 68.80–83.20% | **63.33%** | 57.33–69.33% | 56% | 60% | 92% | 92% | 80% | — | 0 | 0 |
| 3 | [Qwen3.5-9B](./results_v2/v2_qwen35_9b_l4_fp8.json) | L4 / FP8-Dynamic | **76.00%** | 68.80–83.20% | **63.33%** | 57.33–69.33% | 52% | 68% | 96% | 92% | 72% | — | 5 | 0 |
| 4 | [GLM-4.6V-Flash](./results_v2/v2_glm46v_flash_t4_awq.json) | T4 / W4A16-AWQ | **73.60%** | 65.60–80.80% | **61.33%** | 54.67–67.33% | 52% | 68% | 84% | 88% | 76% | — | 2 | 1 |
| 5 | [Kimi-VL-A3B](./results_v2/v2_kimi_vl_a3b_l4_fp8.json) | L4 / FP8-Online | **72.00%** | 64.80–79.20% | **60.00%** | 54.00–66.00% | 40% | 76% | 92% | 96% | 56% | — | 6 | 0 |
| 6 | [MiniCPM-V-4.5](./results_v2/v2_minicpm_v45_8b_t4_awq.json) | T4 / AWQ-INT4 | **72.00%** | 64.00–79.20% | **60.00%** | 53.33–66.00% | 56% | 64% | 84% | 80% | 76% | — | 14 | 4 |
| 7 | [Qwen3-VL-4B](./results_v2/v2_qwen3_vl_4b_l4_bf16.json) | L4 / BF16 | **71.20%** | 63.20–78.40% | **59.33%** | 52.67–65.33% | 52% | 64% | 88% | 92% | 60% | — | 15 | 2 |
| 8 | [Qwen3-VL-8B](./results_v2/v2_qwen3_vl_8b_l4_fp8.json) | L4 / FP8 | **71.20%** | 63.20–78.40% | **59.33%** | 52.67–65.33% | 48% | 68% | 84% | 92% | 64% | — | 10 | 2 |
| 9 | [Gemma-4-12B](./results_v2/v2_gemma4_12b_l4_fp8.json) | L4 / FP8-Dynamic | **66.40%** | 58.40–74.40% | **71.33%** | 64.00–78.00% | 64% | 64% | 72% | 68% | 64% | 96% | 4 | 0 |
| 10 | [Nemotron-Nano-12B-VL](./results_v2/v2_nemotron_nano_12b_l4_fp8.json) | L4 / FP8-ModelOpt | **64.80%** | 56.80–72.80% | **54.00%** | 47.33–60.67% | 60% | 68% | 84% | 44% | 68% | — | 0 | 0 |
| 11 | [UI-TARS-1.5-7B](./results_v2/v2_ui_tars_15_7b_a100_bf16.json) | A100 / BF16 | **53.60%** | 45.60–61.60% | **44.67%** | 38.00–51.33% | 48% | 64% | 80% | 32% | 44% | — | 3 | 1 |
| 12 | [MiniCPM-o-2.6](./results_v2/v2_minicpm_o26_8b_l4_bf16.json) | L4 / BF16 | **52.80%** | 44.80–60.80% | **56.00%** | 48.67–63.33% | 36% | 68% | 84% | 20% | 56% | 72% | 2 | 0 |
| 13 | [Phi-4-multimodal](./results_v2/v2_phi4_multimodal_l4_fp16.json) | L4 / FP16 | **39.20%** | 31.20–47.20% | **41.33%** | 34.00–48.67% | 44% | 36% | 64% | 8% | 44% | 52% | 3 | 0 |

## Table 2. Paired V1 vs V2 capability uplift

The pairings match model and precision. V1 is nominally `512 tok / seq8`, while V2 uses `2048–3072 tok / seq16–64`. The table uses the archived limits, with a dash where the V1 sequence cap was unspecified. V1 Kimi used 1,536 tokens and V1 Gemma used 1,024. Changes in serving configuration and the noted hardware and engine transitions mean these deltas describe whole-run differences. Item IDs, dimensions and subtasks match across all 13 pairs. Seven pairs have matching bundle hashes. The other six V1 runs lack the hashes needed to verify exact media bytes. Deltas are percentage points and use the archived scores at their published precision.

| Model | V1 archive | Eval token limit | Sequence cap | 5-Dim V1 → V2 | Δ 5-Dim | 6-Dim V1 → V2 | Δ 6-Dim | Pair notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Step3-VL-10B | [`step3_vl_10b_vllm_fp8`](./results/step3_vl_10b_vllm_fp8.json) | 512 → 3072 | 8 → 32 | 61.60% → 77.60% | **+16.00 pp** | 51.33% → 64.67% | +13.34 pp | — |
| Molmo2-8B | [`molmo2_8b_vllm_bf16`](./results/molmo2_8b_vllm_bf16.json) | 512 → 2048 | 8 → 32 | 74.40% → 76.00% | **+1.60 pp** | 62.00% → 63.33% | +1.33 pp | — |
| Qwen3.5-9B | [`qwen35_9b_vllm_fp8`](./results/qwen35_9b_vllm_fp8.json) | 512 → 2048 | — → 32 | 71.20% → 76.00% | **+4.80 pp** | 59.33% → 63.33% | +4.00 pp | V1 bundle hashes absent |
| GLM-4.6V-Flash | [`glm46v_flash_vllm_w4a16_t4`](./results/glm46v_flash_vllm_w4a16_t4.json) | 512 → 2048 | 8 → 16 | 72.00% → 73.60% | **+1.60 pp** | 60.00% → 61.33% | +1.33 pp | — |
| Kimi-VL-A3B | [`kimi_vl_a3b_vllm_fp8`](./results/kimi_vl_a3b_vllm_fp8.json) | 1536 → 3072 | — → 32 | 72.00% → 72.00% | **+0.00 pp** | 60.00% → 60.00% | +0.00 pp | V1 bundle hashes absent |
| MiniCPM-V-4.5 | [`minicpm_v45_8b_vllm_awq_t4`](./results/minicpm_v45_8b_vllm_awq_t4.json) | 512 → 2048 | 8 → 16 | 66.40% → 72.00% | **+5.60 pp** | 55.33% → 60.00% | +4.67 pp | V1 bundle hashes absent |
| Qwen3-VL-4B | [`qwen3_vl_4b_sglang_bf16`](./results/qwen3_vl_4b_sglang_bf16.json) | 512 → 2048 | — → 64 | 67.20% → 71.20% | **+4.00 pp** | 56.00% → 59.33% | +3.33 pp | sglang → vllm |
| Qwen3-VL-8B | [`qwen3_vl_8b_vllm_fp8`](./results/qwen3_vl_8b_vllm_fp8.json) | 512 → 2048 | — → 64 | 68.00% → 71.20% | **+3.20 pp** | 56.67% → 59.33% | +2.66 pp | V1 bundle hashes absent |
| Gemma-4-12B | [`gemma4_12b_vllm_fp8`](./results/gemma4_12b_vllm_fp8.json) | 1024 → 2048 | — → 32 | 65.60% → 66.40% | **+0.80 pp** | 67.33% → 71.33% | +4.00 pp | V1 bundle hashes absent |
| Nemotron-Nano-12B-VL | [`nemotron_nano_12b_v2_vl_fp8`](./results/nemotron_nano_12b_v2_vl_fp8.json) | 512 → 2048 | 8 → 32 | 58.40% → 64.80% | **+6.40 pp** | 48.67% → 54.00% | +5.33 pp | — |
| UI-TARS-1.5-7B | [`ui_tars_15_7b_vllm_bf16`](./results/ui_tars_15_7b_vllm_bf16.json) | 512 → 2048 | 8 → 32 | 52.80% → 53.60% | **+0.80 pp** | 44.00% → 44.67% | +0.67 pp | — |
| MiniCPM-o-2.6 | [`minicpm_o26_8b_vllm_fp8`](./results/minicpm_o26_8b_vllm_fp8.json) | 512 → 2048 | — → 16 | 52.80% → 52.80% | **+0.00 pp** | 56.00% → 56.00% | +0.00 pp | V1 bundle hashes absent |
| Phi-4-multimodal | [`phi4_multimodal_vllm_fp16`](./results/phi4_multimodal_vllm_fp16.json) | 512 → 2048 | 4 → 16 | 29.60% → 39.20% | **+9.60 pp** | 30.67% → 41.33% | +10.66 pp | T4 → L4 |

![V1 to V2 changes in 5-Dim and 6-Dim scores](./assets/v2_v1_uplift.svg)

## Table 3. Qwen3-VL-8B FP8 on L4 throughput ablation

All four runs keep the model, GPU, Track A workload and 8,192 batched-token budget fixed. The first transition enables CUDA Graphs, the second combines a higher sequence cap with FP8 KV cache, and the third enables chunked prefill. The two changes in the second transition share one measurement.

| Cumulative configuration | Seq cap | KV cache | Chunked prefill | c=1 tok/s | c=32 tok/s | Peak tok/s | Peak VRAM (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Eager + seq8](./results_v2/v2_tp_qwen3vl8b_eager_seq8.json) | 8 | auto | Off | 17.69 | 101.0 | **101.3** (c=8) | 20,006 |
| [+ CUDA Graphs](./results_v2/v2_tp_qwen3vl8b_cudagraph_seq8.json) | 8 | auto | Off | 26.97 | 124.9 | **127.7** (c=8) | 19,946 |
| [+ seq64 + FP8 KV](./results_v2/v2_tp_qwen3vl8b_cudagraph_seq64_fp8kv.json) | 64 | fp8 | Off | 27.06 | 219.7 | **219.7** (c=32) | 21,272 |
| [+ Chunked Prefill](./results_v2/v2_tp_qwen3vl8b_chunked_seq64_fp8kv.json) | 64 | fp8 | On | 27.02 | 218.4 | **218.4** (c=32) | 21,300 |

- CUDA Graphs improve `c=1` throughput by **+52.5%**, and the seq8 graph run peaks at **127.7 tok/s** at `c=8`.
- At fixed `c=32`, seq64 with FP8 KV reaches **219.7 tok/s (2.18×)** versus **101.0 tok/s** for eager seq8. The eager run peaks at **101.3 tok/s** at `c=8`.
- With chunked prefill, `c=32` reaches **218.4 tok/s (-0.57%)**. Each configuration was measured once, so the size of run-to-run variation is unknown.

![Qwen3-VL-8B FP8 throughput ablations on L4](./assets/v2_throughput_ablation.svg)

## Table 4. V2 Track A concurrency scaling

Throughput columns show aggregate output tokens per second. All 17 runs completed every request in the five concurrency stages. The peak column selects the highest observed throughput among those stages. TTFT (time to first token) and TPOT (time per output token) are medians in ms and ms/token, respectively. Peak VRAM is the sampled run maximum. Outside the concurrency sweep, Molmo2's two prefix-cache stages returned no successful requests, UI-TARS completed 2 of 3 cold prefix-cache requests, and Phi-4 completed 7 of 8 requests at 384×384.

| Track A run | GPU | c=1 | c=4 | c=8 | c=16 | c=32 | Peak tok/s | c=1 TTFT / TPOT | c=32 TTFT / TPOT | Peak VRAM (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Step3-VL-10B](./results_v2/v2_step3_vl_10b_l4_fp8.json) | L4 | 18.7 | 41.7 | 51.9 | 59.6 | 63.8 | 63.8 (c=32) | 1307.3 / 40.35 | 29685.1 / 194.21 | 21,674 |
| [Molmo2-8B](./results_v2/v2_molmo2_8b_a100_bf16.json) | A100 | 65.2 | 189.7 | 297.0 | 418.9 | 478.8 | 478.8 (c=32) | 153.8 / 13.01 | 1543.8 / 34.16 | 25,296 |
| [Qwen3.5-9B](./results_v2/v2_qwen35_9b_l4_fp8.json) | L4 | 20.9 | 70.5 | 118.7 | 179.4 | 234.8 | 234.8 (c=32) | 238.2 / 45.91 | 1999.8 / 114.04 | 18,950 |
| [GLM-4.6V-Flash](./results_v2/v2_glm46v_flash_t4_awq.json) | T4 | 10.5 | 28.6 | 44.8 | 55.1 | 56.5 | 56.5 (c=32) | 1168.6 / 84.33 | 36317.5 / 173.27 | 12,849 |
| [Kimi-VL-A3B](./results_v2/v2_kimi_vl_a3b_l4_fp8.json) | L4 | 50.6 | 121.0 | 163.7 | 212.8 | 267.4 | 267.4 (c=32) | 267.0 / 14.77 | 1645.9 / 99.64 | 20,154 |
| [MiniCPM-V-4.5](./results_v2/v2_minicpm_v45_8b_t4_awq.json) | T4 | 12.5 | 42.4 | 61.0 | 89.0 | 88.2 | 89.0 (c=16) | 706.8 / 73.91 | 19950.7 / 133.05 | 13,819 |
| [Qwen3-VL-4B](./results_v2/v2_qwen3_vl_4b_l4_bf16.json) | L4 | 28.9 | 97.4 | 164.8 | 250.2 | 336.5 | 336.5 (c=32) | 169.0 / 33.23 | 1893.3 / 75.87 | 17,424 |
| [Qwen3-VL-8B](./results_v2/v2_qwen3_vl_8b_l4_fp8.json) | L4 | 27.1 | 84.9 | 131.5 | 183.4 | 221.9 | 221.9 (c=32) | 332.2 / 33.76 | 3142.6 / 109.26 | 19,382 |
| [Gemma-4-12B](./results_v2/v2_gemma4_12b_l4_fp8.json) | L4 | 16.8 | 57.6 | 113.2 | 182.1 | 295.7 | 295.7 (c=32) | 152.9 / 58.57 | 1805.2 / 90.31 | 20,216 |
| [Nemotron-Nano-12B-VL](./results_v2/v2_nemotron_nano_12b_l4_fp8.json) | L4 | 16.6 | 48.4 | 69.7 | 80.3 | 84.3 | 84.3 (c=32) | 614.3 / 54.44 | 19800.3 / 136.28 | 20,906 |
| [UI-TARS-1.5-7B](./results_v2/v2_ui_tars_15_7b_a100_bf16.json) | A100 | 71.0 | 197.8 | 330.1 | 465.5 | 598.1 | 598.1 (c=32) | 140.2 / 12.35 | 661.3 / 35.36 | 36,178 |
| [MiniCPM-o-2.6](./results_v2/v2_minicpm_o26_8b_l4_bf16.json) | L4 | 16.8 | 58.2 | 100.6 | 159.7 | 160.8 | 160.8 (c=32) | 344.2 / 56.43 | 10924.0 / 83.71 | 21,778 |
| [Phi-4-multimodal](./results_v2/v2_phi4_multimodal_l4_fp16.json) | L4 | 27.8 | 83.4 | 122.8 | 161.5 | 162.3 | 162.3 (c=32) | 357.4 / 32.56 | 10479.1 / 85.31 | 20,970 |
| [8B ablation · Eager + seq8](./results_v2/v2_tp_qwen3vl8b_eager_seq8.json) | L4 | 17.7 | 59.6 | 101.3 | 100.9 | 101.0 | 101.3 (c=8) | 323.9 / 53.59 | 24999.7 / 54.79 | 20,006 |
| [8B ablation · + CUDA Graphs](./results_v2/v2_tp_qwen3vl8b_cudagraph_seq8.json) | L4 | 27.0 | 83.2 | 127.7 | 127.6 | 124.9 | 127.7 (c=8) | 335.4 / 33.93 | 20629.6 / 40.63 | 19,946 |
| [8B ablation · + seq64 + FP8 KV](./results_v2/v2_tp_qwen3vl8b_cudagraph_seq64_fp8kv.json) | L4 | 27.1 | 84.6 | 131.1 | 180.5 | 219.7 | 219.7 (c=32) | 335.0 / 33.82 | 7300.7 / 70.29 | 21,272 |
| [8B ablation · + Chunked Prefill](./results_v2/v2_tp_qwen3vl8b_chunked_seq64_fp8kv.json) | L4 | 27.0 | 84.4 | 130.1 | 179.1 | 218.4 | 218.4 (c=32) | 337.6 / 33.85 | 7302.9 / 71.45 | 21,300 |

The Pareto frontier uses **fixed `c=32`** throughout and includes all 13 runs with capability scores and valid `c=32` measurements. A point is dominated when another run has at least as much throughput and 5-Dim accuracy and is strictly better on one axis. The plot compares model and serving configurations across GPU tiers.

![V2 5-Dim accuracy versus c=32 throughput Pareto frontier](./assets/v2_pareto_frontier.svg)

## Reproduce

### Regenerate the report and figures

Run either command from the repository root to regenerate `REPORT.md`, `README.md`, and the three V2 figures from the archived summaries and item logs.

```bash
PYTHONPATH=src python3 scripts/generate_report.py
PYTHONPATH=src python3 scripts/generate_v2_report.py
```

### Rerun Qwen3-VL-4B on Colab

Use an authenticated `colab` CLI and a separate copy of the original frozen media archive. Place the archive at `.colab_state/eval_bundle_seed42_150.tar.gz` in your checkout. Its SHA-256 is `6a94f04d75d70b29332728bee7bc13e9cab282e5e96b2fed434ab5441b92090a`.

The worker verifies the archive and manifest, uploads the local benchmark source, and provisions vLLM on the new L4 session. The example uses the archived BF16 configuration and collects its JSON summary and JSONL item log in a temporary directory. The setup script resolves the vLLM version at install time. [Worker](./scripts/run_v2_worker.py) · [Archived configuration](./results_v2/v2_qwen3_vl_4b_l4_bf16.json)

```bash
colab new -s v2-repro-l4 --gpu L4
v2_out=$(mktemp -d)
python3 scripts/run_v2_worker.py --session v2-repro-l4 --runs v2_qwen3_vl_4b_l4_bf16 --out-dir "$v2_out"
echo "Rerun artifacts in $v2_out"
```

After collecting the results, release the session with `colab stop -s v2-repro-l4`.
