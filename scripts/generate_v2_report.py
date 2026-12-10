"""Regenerate the canonical V2 report, README, and charts from the archived runs."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mm_colab_bench.report_gen import CORE_DIMENSIONS, _get_stage, _has_native_audio, write_v2_readme

if __package__:
    from .v2_charts import UpliftPair, write_charts
else:
    from v2_charts import UpliftPair, write_charts

Record = dict[str, Any]
CONCURRENCIES = (1, 4, 8, 16, 32)
SCORE_5 = "macro_avg_5dim_vision_video_gui"
SCORE_6 = "macro_avg_6dim_full_omni"
AUDIO = "audio_multimodal"
VIDEO = "video_understanding"
ASR = "audio_asr_cascade"
BOOTSTRAP_REPLICATES = 10_000

# Explicit pairs avoid mixing the V1 SGLang, BF16, FP8, and T4 variants of Qwen3-VL-8B.
PAIRS = {
    "v2_step3_vl_10b_l4_fp8": ("Step3-VL-10B", "step3_vl_10b_vllm_fp8"),
    "v2_molmo2_8b_a100_bf16": ("Molmo2-8B", "molmo2_8b_vllm_bf16"),
    "v2_qwen35_9b_l4_fp8": ("Qwen3.5-9B", "qwen35_9b_vllm_fp8"),
    "v2_glm46v_flash_t4_awq": ("GLM-4.6V-Flash", "glm46v_flash_vllm_w4a16_t4"),
    "v2_kimi_vl_a3b_l4_fp8": ("Kimi-VL-A3B", "kimi_vl_a3b_vllm_fp8"),
    "v2_minicpm_v45_8b_t4_awq": ("MiniCPM-V-4.5", "minicpm_v45_8b_vllm_awq_t4"),
    "v2_qwen3_vl_4b_l4_bf16": ("Qwen3-VL-4B", "qwen3_vl_4b_sglang_bf16"),
    "v2_qwen3_vl_8b_l4_fp8": ("Qwen3-VL-8B", "qwen3_vl_8b_vllm_fp8"),
    "v2_gemma4_12b_l4_fp8": ("Gemma-4-12B", "gemma4_12b_vllm_fp8"),
    "v2_nemotron_nano_12b_l4_fp8": ("Nemotron-Nano-12B-VL", "nemotron_nano_12b_v2_vl_fp8"),
    "v2_ui_tars_15_7b_a100_bf16": ("UI-TARS-1.5-7B", "ui_tars_15_7b_vllm_bf16"),
    "v2_minicpm_o26_8b_l4_bf16": ("MiniCPM-o-2.6", "minicpm_o26_8b_vllm_fp8"),
    "v2_phi4_multimodal_l4_fp16": ("Phi-4-multimodal", "phi4_multimodal_vllm_fp16"),
}
ABLATIONS = {
    "v2_tp_qwen3vl8b_eager_seq8": "Eager + seq8",
    "v2_tp_qwen3vl8b_cudagraph_seq8": "+ CUDA Graphs",
    "v2_tp_qwen3vl8b_cudagraph_seq64_fp8kv": "+ seq64 + FP8 KV",
    "v2_tp_qwen3vl8b_chunked_seq64_fp8kv": "+ Chunked Prefill",
}


def load_records(directory: Path) -> dict[str, Record]:
    records = {}
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["run_id"] != path.stem:
            raise ValueError(f"{path} does not match its run_id")
        records[path.stem] = record
    return records


def macro_intervals(path: Path, record: Record) -> tuple[str, str, int, int]:
    """Resample items within each dimension and keep unsupported native audio fixed at zero."""
    scores: dict[str, list[float]] = defaultdict(list)
    truncated: Counter[str] = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        dim = item["dimension"]
        scores[dim].append(100.0 * item["score"])
        if item.get("finish_reason") == "length":
            truncated[dim] += 1

    cap = record["capability_evaluation"]
    if set(scores) != cap["dimensions"].keys() or any(dim not in scores for dim in CORE_DIMENSIONS):
        raise ValueError(f"{path} has missing or unexpected dimensions")
    for dim, summary in cap["dimensions"].items():
        if (len(scores[dim]), round(fmean(scores[dim]), 2), truncated[dim]) != (
            summary["n"], summary["score_pct"], summary["length_truncated_count"],
        ):
            raise ValueError(f"{path} disagrees with its run summary for {dim}")

    rng = random.Random(42)
    samples5 = []
    samples6 = []
    native_audio = _has_native_audio(record)
    for _ in range(BOOTSTRAP_REPLICATES):
        core_total = sum(fmean(rng.choices(scores[dim], k=len(scores[dim]))) for dim in CORE_DIMENSIONS[:5])
        audio = fmean(rng.choices(scores[AUDIO], k=len(scores[AUDIO]))) if native_audio else 0.0
        samples5.append(core_total / 5)
        samples6.append((core_total + audio) / 6)

    def interval(samples: list[float]) -> str:
        samples.sort()
        low, high = (samples[round(q * (len(samples) - 1))] for q in (0.025, 0.975))
        return f"{low:.2f}–{high:.2f}%"

    return interval(samples5), interval(samples6), sum(truncated.values()), truncated[ASR]


def server_arg(record: Record, flag: str) -> str:
    args = record["run_config"].get("extra_server_args", [])
    return args[args.index(flag) + 1] if flag in args else "—"


def track_a(record: Record) -> dict[int, Record]:
    return {c: stage for c in CONCURRENCIES if (stage := _get_stage(record, f"concurrency_c{c}"))}


def peak(stages: dict[int, Record]) -> tuple[int, float]:
    c = max(stages, key=lambda c: stages[c]["output_tok_per_s"])
    return c, float(stages[c]["output_tok_per_s"])


def markdown_table(headers: tuple[str, ...], rows: list[list[str]]) -> str:
    def line(cells: tuple[str, ...] | list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def capability_table(ranked: list[str], records: dict[str, Record], directory: Path) -> str:
    rows = []
    for rank, key in enumerate(ranked, start=1):
        record = records[key]
        cfg, cap = record["run_config"], record["capability_evaluation"]
        ci5, ci6, n_length, n_asr = macro_intervals(directory / f"{key}_items.jsonl", record)
        dims = [
            f"{cap['dimensions'][dim]['score_pct']:.0f}%" if dim != AUDIO or _has_native_audio(record) else "—"
            for dim in CORE_DIMENSIONS
        ]
        rows.append([
            str(rank), f"[{PAIRS[key][0]}](./results_v2/{key}.json)", f"{cfg['gpu_type']} / {cfg['precision_label']}",
            f"**{cap[SCORE_5]:.2f}%**", ci5, f"**{cap[SCORE_6]:.2f}%**", ci6,
            *dims, str(n_length), str(n_asr),
        ])
    return markdown_table((
        "Rank", "V2 model", "GPU / precision", "5-Dim", "95% CI", "6-Dim", "95% CI",
        "MMMU", "MathVista", "OCR", "GUI", "Video", "Native audio", "`length_truncated_count`", "Of which ASR",
    ), rows)


def uplift_table(
    ranked: list[str], v2: dict[str, Record], v1: dict[str, Record],
) -> tuple[str, list[UpliftPair]]:
    rows = []
    chart: list[UpliftPair] = []
    for key in ranked:
        name, baseline = PAIRS[key]
        old, new = v1[baseline], v2[key]
        old_cfg, new_cfg = old["run_config"], new["run_config"]
        old_cap, new_cap = old["capability_evaluation"], new["capability_evaluation"]
        change5, change6 = (new_cap[col] - old_cap[col] for col in (SCORE_5, SCORE_6))
        notes = []
        if old["hardware"]["gpu_name"] != new["hardware"]["gpu_name"]:
            old_gpu = old_cfg.get("gpu_type", old["hardware"]["gpu_name"])
            notes.append(f"{old_gpu} → {new_cfg['gpu_type']}")
        if old_cfg["engine"] != new_cfg["engine"]:
            notes.append(f"{old_cfg['engine']} → {new_cfg['engine']}")
        if not old_cfg.get("bundle_manifest_sha256") or not old_cfg.get("bundle_archive_sha256"):
            notes.append("V1 bundle hashes absent")
        rows.append([
            name, f"[`{baseline}`](./results/{baseline}.json)",
            f"{old_cfg['eval_max_tokens']} → {new_cfg['eval_max_tokens']}",
            f"{server_arg(old, '--max-num-seqs')} → {server_arg(new, '--max-num-seqs')}",
            f"{old_cap[SCORE_5]:.2f}% → {new_cap[SCORE_5]:.2f}%", f"**{change5:+.2f} pp**",
            f"{old_cap[SCORE_6]:.2f}% → {new_cap[SCORE_6]:.2f}%", f"{change6:+.2f} pp",
            ", ".join(notes) or "—",
        ])
        chart.append({
            "name": name,
            "five_v1": old_cap[SCORE_5], "five_v2": new_cap[SCORE_5],
            "six_v1": old_cap[SCORE_6], "six_v2": new_cap[SCORE_6],
        })
    return markdown_table((
        "Model", "V1 archive", "Eval token limit", "Sequence cap", "5-Dim V1 → V2", "Δ 5-Dim",
        "6-Dim V1 → V2", "Δ 6-Dim", "Pair notes",
    ), rows), chart


def ablation_table(records: dict[str, Record], stages: dict[str, dict[int, Record]]) -> str:
    rows = []
    for key, name in ABLATIONS.items():
        cfg = records[key]["run_config"]
        run = stages[key]
        c_peak, t_peak = peak(run)
        rows.append([
            f"[{name}](./results_v2/{key}.json)",
            server_arg(records[key], "--max-num-seqs"), cfg["kv_cache_dtype"],
            "On" if "--enable-chunked-prefill" in cfg["extra_server_args"] else "Off",
            f"{run[1]['output_tok_per_s']:.2f}", f"{run[32]['output_tok_per_s']:.1f}",
            f"**{t_peak:.1f}** (c={c_peak})", f"{records[key]['vram_peak_mib']:,.0f}",
        ])
    return markdown_table((
        "Cumulative configuration", "Seq cap", "KV cache", "Chunked prefill", "c=1 tok/s", "c=32 tok/s",
        "Peak tok/s", "Peak VRAM (MiB)",
    ), rows)


def serving_table(
    keys: list[str], records: dict[str, Record], stages: dict[str, dict[int, Record]],
) -> str:
    def latency(stage: Record) -> str:
        return f"{stage['ttft_p50_ms']:.1f} / {stage['tpot_p50_ms']:.2f}" if stage else "—"

    rows = []
    for key in keys:
        record = records[key]
        run = stages[key]
        c_peak, t_peak = peak(run)
        name = PAIRS[key][0] if key in PAIRS else f"8B ablation · {ABLATIONS[key]}"
        rows.append([
            f"[{name}](./results_v2/{key}.json)", record["run_config"]["gpu_type"],
            *(f"{run[c]['output_tok_per_s']:.1f}" if c in run else "—" for c in CONCURRENCIES),
            f"{t_peak:.1f} (c={c_peak})", latency(run.get(1, {})), latency(run.get(32, {})),
            f"{record['vram_peak_mib']:,.0f}",
        ])
    return markdown_table((
        "Track A run", "GPU", *(f"c={c}" for c in CONCURRENCIES), "Peak tok/s",
        "c=1 TTFT / TPOT", "c=32 TTFT / TPOT", "Peak VRAM (MiB)",
    ), rows)


def findings(v2: dict[str, Record], v1: dict[str, Record], stages: dict[str, dict[int, Record]]) -> str:
    def scores(key: str) -> tuple[Record, Record]:
        return v1[PAIRS[key][1]]["capability_evaluation"], v2[key]["capability_evaluation"]

    def uplift(key: str) -> str:
        old, new = scores(key)
        return f"{new[SCORE_5] - old[SCORE_5]:+.2f} pp"

    def dimension_shift(key: str, dim: str) -> str:
        old, new = scores(key)
        return f"{old['dimensions'][dim]['score_pct']:.0f}% → {new['dimensions'][dim]['score_pct']:.0f}%"

    step, phi, gemma = "v2_step3_vl_10b_l4_fp8", "v2_phi4_multimodal_l4_fp16", "v2_gemma4_12b_l4_fp8"
    qwen4 = "v2_qwen3_vl_4b_l4_bf16"
    return f"""- **Step3-VL-10B** leads 5-Dim at **{scores(step)[1][SCORE_5]:.2f}% ({uplift(step)})**. Its MMMU score rose {dimension_shift(step, CORE_DIMENSIONS[0])} and MathVista rose {dimension_shift(step, CORE_DIMENSIONS[1])}.
- **Phi-4-multimodal** improved on video (**{dimension_shift(phi, VIDEO)}**) and native audio (**{dimension_shift(phi, AUDIO)}**). This pair also moved from T4 to L4.
- **Nemotron-Nano-12B-VL** gained **{uplift("v2_nemotron_nano_12b_l4_fp8")}** and **MiniCPM-V-4.5** gained **{uplift("v2_minicpm_v45_8b_t4_awq")}** on 5-Dim. **Qwen3.5-9B** gained **{uplift("v2_qwen35_9b_l4_fp8")}**, matching A100 Molmo2-8B at **{scores("v2_qwen35_9b_l4_fp8")[1][SCORE_5]:.2f}%** from an L4.
- **Gemma-4-12B** improved native audio (**{dimension_shift(gemma, AUDIO)}**) and leads 6-Dim at **{scores(gemma)[1][SCORE_6]:.2f}%**.
- **Qwen3-VL-4B** matches the 8B configuration at **{scores(qwen4)[1][SCORE_5]:.2f}%** on 5-Dim and reaches **{stages[qwen4][32]['output_tok_per_s']:.1f} tok/s** on L4 at `c=32`."""


def generate_v2_report(repo_root: Path) -> Path:
    directory = repo_root / "results_v2"
    v2, v1 = load_records(directory), load_records(repo_root / "results")
    full = {key for key, record in v2.items() if record["capability_evaluation"] is not None}
    if full != PAIRS.keys() or v2.keys() - full != ABLATIONS.keys():
        raise ValueError("V2 archive does not match the configured capability pairs and ablation runs")
    ranked = sorted(full, key=lambda key: (
        -v2[key]["capability_evaluation"][SCORE_5],
        -v2[key]["capability_evaluation"][SCORE_6],
        PAIRS[key][0],
    ))
    stage_map = {key: track_a(record) for key, record in v2.items()}
    table1 = capability_table(ranked, v2, directory)
    table2, uplift = uplift_table(ranked, v2, v1)
    table3 = ablation_table(v2, stage_map)
    table4 = serving_table([*ranked, *ABLATIONS], v2, stage_map)
    pareto = [
        {"name": PAIRS[key][0], "gpu": v2[key]["run_config"]["gpu_type"],
         "score": v2[key]["capability_evaluation"][SCORE_5], "throughput": stage_map[key][32]["output_tok_per_s"]}
        for key in ranked if 32 in stage_map[key]
    ]
    ablation = [
        {"name": name, "concurrency": {c: st["output_tok_per_s"] for c, st in stage_map[key].items()}}
        for key, name in ABLATIONS.items()
    ]
    eager, graph, seq64, chunked = (row["concurrency"] for row in ablation)
    graph_gain = (graph[1] / eager[1] - 1) * 100
    c32_gain = seq64[32] / eager[32]
    prefill_delta = (chunked[32] / seq64[32] - 1) * 100
    example_run = "v2_qwen3_vl_4b_l4_bf16"
    bundle_sha256 = v2[example_run]["run_config"]["bundle_archive_sha256"]

    report = f"""# V2 Multimodal Capability & Serving Report

V2 contains **{len(full)} capability reruns with serving measurements** and **{len(ABLATIONS)} serving-only ablations** on Colab T4, L4 and A100 GPUs. The ablations have empty item logs because they ran Track A only. The V1 archive retains all {len(v1)} historical run summaries and per-item logs. [V2 results](./results_v2/) · [V1 results archive](./results/)

{findings(v2, v1, stage_map)}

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

The 95% confidence intervals are percentile intervals from {BOOTSTRAP_REPLICATES:,} bootstrap replicates with seed 42. Each replicate resamples items with replacement separately within each dimension and averages the resulting dimension scores. These intervals describe item-level uncertainty within a run. The truncation total includes any ASR cascade items, shown separately in the final column.

{table1}

## Table 2. Paired V1 vs V2 capability uplift

The pairings match model and precision. V1 is nominally `512 tok / seq8`, while V2 uses `2048–3072 tok / seq16–64`. The table uses the archived limits, with a dash where the V1 sequence cap was unspecified. V1 Kimi used 1,536 tokens and V1 Gemma used 1,024. Changes in serving configuration and the noted hardware and engine transitions mean these deltas describe whole-run differences. Item IDs, dimensions and subtasks match across all 13 pairs. Seven pairs have matching bundle hashes. The other six V1 runs lack the hashes needed to verify exact media bytes. Deltas are percentage points and use the archived scores at their published precision.

{table2}

![V1 to V2 changes in 5-Dim and 6-Dim scores](./assets/v2_v1_uplift.svg)

## Table 3. Qwen3-VL-8B FP8 on L4 throughput ablation

All four runs keep the model, GPU, Track A workload and 8,192 batched-token budget fixed. The first transition enables CUDA Graphs, the second combines a higher sequence cap with FP8 KV cache, and the third enables chunked prefill. The two changes in the second transition share one measurement.

{table3}

- CUDA Graphs improve `c=1` throughput by **{graph_gain:+.1f}%**, and the seq8 graph run peaks at **{max(graph.values()):.1f} tok/s** at `c=8`.
- At fixed `c=32`, seq64 with FP8 KV reaches **{seq64[32]:.1f} tok/s ({c32_gain:.2f}×)** versus **{eager[32]:.1f} tok/s** for eager seq8. The eager run peaks at **{max(eager.values()):.1f} tok/s** at `c=8`.
- With chunked prefill, `c=32` reaches **{chunked[32]:.1f} tok/s ({prefill_delta:+.2f}%)**. Each configuration was measured once, so the size of run-to-run variation is unknown.

![Qwen3-VL-8B FP8 throughput ablations on L4](./assets/v2_throughput_ablation.svg)

## Table 4. V2 Track A concurrency scaling

Throughput columns show aggregate output tokens per second. All 17 runs completed every request in the five concurrency stages. The peak column selects the highest observed throughput among those stages. TTFT (time to first token) and TPOT (time per output token) are medians in ms and ms/token, respectively. Peak VRAM is the sampled run maximum. Outside the concurrency sweep, Molmo2's two prefix-cache stages returned no successful requests, UI-TARS completed 2 of 3 cold prefix-cache requests, and Phi-4 completed 7 of 8 requests at 384×384.

{table4}

The Pareto frontier uses **fixed `c=32`** throughout and includes all {len(pareto)} runs with capability scores and valid `c=32` measurements. A point is dominated when another run has at least as much throughput and 5-Dim accuracy and is strictly better on one axis. The plot compares model and serving configurations across GPU tiers.

![V2 5-Dim accuracy versus c=32 throughput Pareto frontier](./assets/v2_pareto_frontier.svg)

## Reproduce

### Regenerate the report and figures

Run either command from the repository root to regenerate `REPORT.md`, `README.md`, and the three V2 figures from the archived summaries and item logs.

```bash
PYTHONPATH=src python3 scripts/generate_report.py
PYTHONPATH=src python3 scripts/generate_v2_report.py
```

### Rerun Qwen3-VL-4B on Colab

Use an authenticated `colab` CLI and a separate copy of the original frozen media archive. Place the archive at `.colab_state/eval_bundle_seed42_150.tar.gz` in your checkout. Its SHA-256 is `{bundle_sha256}`.

The worker verifies the archive and manifest, uploads the local benchmark source, and provisions vLLM on the new L4 session. The example uses the archived BF16 configuration and collects its JSON summary and JSONL item log in a temporary directory. The setup script resolves the vLLM version at install time. [Worker](./scripts/run_v2_worker.py) · [Archived configuration](./results_v2/{example_run}.json)

```bash
colab new -s v2-repro-l4 --gpu L4
v2_out=$(mktemp -d)
python3 scripts/run_v2_worker.py --session v2-repro-l4 --runs {example_run} --out-dir "$v2_out"
echo "Rerun artifacts in $v2_out"
```

After collecting the results, release the session with `colab stop -s v2-repro-l4`.
"""
    write_charts(repo_root / "assets", pareto=pareto, uplift=uplift, ablation=ablation)
    report_path = repo_root / "REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    write_v2_readme(repo_root, [(PAIRS[key][0], v2[key]) for key in ranked], len(ABLATIONS))
    return report_path


def main() -> None:
    print(f"Generated V2 scientific report -> {generate_v2_report(REPO_ROOT)}")


if __name__ == "__main__":
    main()
