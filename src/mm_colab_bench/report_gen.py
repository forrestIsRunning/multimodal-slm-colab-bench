"""V2 README and standalone report generation for the multimodal Colab benchmark.

Standalone evaluations, including the Colab notebook, generate:
  1. `assets/pareto_frontier.svg`: Accuracy vs Peak Output Throughput Pareto Frontier
  2. `assets/capability_6dim_grouped.svg`: 6-Dimension Capability Breakdown (incl. Video, Audio, GUI Grounding)
  3. `assets/concurrency_scaling.svg`: Throughput across Concurrency c=1..16
  4. `assets/ablation_speedup.svg`: Prefix-Cache Speedup & Visual Resolution Scaling Ablations
  5. `REPORT.md` & `README.md`: Full scientific report & GitHub landing page with 95% Bootstrap CIs & compliant Mermaid diagrams
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


PALETTE = [
    "#2563eb",  # Royal Blue
    "#059669",  # Emerald
    "#d97706",  # Amber
    "#dc2626",  # Crimson
    "#7c3aed",  # Violet
    "#0891b2",  # Cyan
    "#db2777",  # Pink
    "#4f46e5",  # Indigo
    "#ea580c",  # Orange
    "#0d9488",  # Teal
    "#65a30d",  # Lime
    "#475569",  # Slate
    "#9f1239",  # Rose
    "#854d0e",  # Ochre
    "#1e40af",  # Navy
    "#047857",  # Forest
    "#a21caf",  # Fuchsia
    "#a16207",  # Gold
    "#9a3412",  # Rust
    "#6d28d9",  # Purple
    "#0369a1",  # Sky
    "#3f6212",  # Olive
    "#be123c",  # Raspberry
    "#115e59",  # Deep Teal
]


def _esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


CORE_DIMENSIONS = (
    "mmmu_stem", "math_vista", "ocr_chart", "gui_grounding", "video_understanding", "audio_multimodal",
)

GPU_HARDWARE_GUIDE = r"""## Colab GPU Hardware Profiles & Model Capacity Guide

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
"""


def _text_width(text: str, font_size: float) -> int:
    """Reserve horizontal room for system-ui labels across SVG renderers."""
    return math.ceil(sum(0.7 if char.isascii() else 1.0 for char in text) * font_size)


def _run_label(rec: dict[str, Any]) -> str:
    return rec.get("run_config", {}).get("display_name") or rec["run_id"]


def _legend_width(labels: list[str]) -> int:
    return 30 + max((_text_width(label, 10.5) for label in labels), default=0)


def _render_legend(entries: list[tuple[str, str]], left: int, col_width: int) -> list[str]:
    lines = []
    for i, (label, color) in enumerate(entries):
        x = left + (i % 3) * col_width
        y = 52 + (i // 3) * 20
        lines.append(f'<rect x="{x}" y="{y-9}" width="12" height="11" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{x+18}" y="{y}" font-family="system-ui,sans-serif" font-size="10.5" fill="#1e293b">{_esc(label)}</text>')
    return lines


def _is_valid_stage(st: dict[str, Any]) -> bool:
    if not st or int(st.get("num_ok", 0)) <= 0:
        return False
    # Guard against silent SSE context-length rejection where 0 prompt tokens & <=1 output tokens were produced
    out_toks = st.get("avg_output_tokens", st.get("avg_Output_tokens", 0.0))
    if (
        "avg_prompt_tokens" in st
        and float(st.get("avg_prompt_tokens", 0.0)) <= 0.0
        and float(out_toks) <= 1.0
    ):
        return False
    return True


def _get_stage(rec: dict[str, Any], prefix: str) -> dict[str, Any]:
    stages = rec.get("serving_performance", {}).get("stages", [])
    for st in stages:
        if st.get("stage") == prefix:
            return st if _is_valid_stage(st) else {}
    return {}


def _format_metric(stage: dict[str, Any], field: str, spec: str = ".1f") -> str:
    value = stage.get(field)
    return format(value, spec) if value is not None else "—"


def _has_native_audio(rec: dict[str, Any]) -> bool:
    cfg = rec.get("run_config", {})
    declared = cfg.get("supports_native_audio")
    reported = (rec.get("capability_evaluation") or {}).get("native_audio_supported", declared)
    return bool(declared is not False and reported)


def _effective_omni6_score(rec: dict[str, Any]) -> float:
    cap = rec.get("capability_evaluation") or {}
    dims = cap.get("dimensions") or {}
    vals = [float(dims.get(d, {}).get("score_pct", 0.0)) for d in CORE_DIMENSIONS[:-1] if d in dims]
    aud_val = float(dims.get("audio_multimodal", {}).get("score_pct", 0.0)) if _has_native_audio(rec) else 0.0
    vals.append(aud_val)
    return round(sum(vals) / max(len(vals), 1), 2)


def _peak_throughput(rec: dict[str, Any]) -> tuple[float, int]:
    stages = [
        st
        for st in rec.get("serving_performance", {}).get("stages", [])
        if str(st.get("stage", "")).startswith("concurrency_c") and _is_valid_stage(st)
    ]
    if not stages:
        return 0.0, 1
    best = max(stages, key=lambda s: float(s.get("output_tok_per_s", 0.0)))
    return float(best.get("output_tok_per_s", 0.0)), int(best.get("concurrency", 1))


def write_v2_readme(
    repo_root: Path,
    ranked_records: list[tuple[str, dict[str, Any]]],
    ablation_count: int,
) -> None:
    """Publish the landing page in the same capability order as the V2 report."""
    rows = []
    for rank, (name, record) in enumerate(ranked_records, start=1):
        config = record["run_config"]
        capability = record["capability_evaluation"]
        dimensions = capability["dimensions"]
        throughput_c32 = _format_metric(_get_stage(record, "concurrency_c32"), "output_tok_per_s")
        peak, concurrency = _peak_throughput(record)
        ttft = _format_metric(_get_stage(record, "concurrency_c1"), "ttft_p50_ms")
        gui = dimensions["gui_grounding"]["score_pct"]
        video = dimensions["video_understanding"]["score_pct"]
        audio = f"{dimensions['audio_multimodal']['score_pct']:.0f}%" if _has_native_audio(record) else "—"
        rows.append(
            f"| {rank} | [{name}](./results_v2/{record['run_id']}.json) "
            f"| {config['gpu_type']} / {config['precision_label']} "
            f"| **{capability['macro_avg_5dim_vision_video_gui']:.2f}%** "
            f"| **{capability['macro_avg_6dim_full_omni']:.2f}%** "
            f"| {throughput_c32} | {peak:.1f} (c={concurrency}) | {ttft} | {gui:.0f}% | {video:.0f}% | {audio} |"
        )
    leaderboard = "\n".join(rows)
    readme = f"""\
# Multimodal Colab Benchmark V2

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

V2 reruns **{len(ranked_records)} multimodal models** on Colab T4, L4, and A100 GPUs with **2,048–3,072 output tokens** for capability evaluation. Serving tests scale to **32 concurrent requests** and include **{ablation_count} throughput ablations** of Qwen3-VL-8B FP8 on L4. [V2 scientific report](./REPORT.md)

## V2 Leaderboard

**5-Dim** averages MMMU STEM, MathVista, OCR and charts, GUI grounding, and video. **6-Dim** also includes native audio, counting unsupported audio as zero in the average and showing a dash in the Native Audio column. `c=32` throughput uses the same concurrency for every run. Peak throughput is the highest observed value across the sweep. TTFT is median time to first token at `c=1`.

| Rank | Model | GPU / precision | 5-Dim | 6-Dim | c=32 (tok/s) | Peak (tok/s) | c=1 TTFT P50 (ms) | GUI | Video | Native Audio |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{leaderboard}

![V2 5-Dim accuracy versus c=32 throughput Pareto frontier](./assets/v2_pareto_frontier.svg)

## V1 to V2 Capability Changes

The paired results compare the V1 baseline, nominally capped at 512 output tokens, with the larger V2 budgets. The report details configuration changes, 95% confidence intervals, and remaining length stops. [Paired results](./REPORT.md#table-2-paired-v1-vs-v2-capability-uplift)

![V1 to V2 changes in 5-Dim and 6-Dim scores](./assets/v2_v1_uplift.svg)

## Qwen3-VL-8B FP8 Throughput on L4

The four configurations measure eager mode, CUDA Graphs, a higher sequence cap with FP8 KV cache, and chunked prefill. [Throughput ablation](./REPORT.md#table-3-qwen3-vl-8b-fp8-on-l4-throughput-ablation)

![Qwen3-VL-8B FP8 throughput ablations on L4](./assets/v2_throughput_ablation.svg)

{GPU_HARDWARE_GUIDE}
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
"""
    (repo_root / "README.md").write_text(readme, encoding="utf-8")


def _uses_qwen4_bundle_revision(rec: dict[str, Any]) -> bool:
    mmmu = (rec.get("capability_evaluation") or {}).get("dimensions", {}).get("mmmu_stem", {})
    return rec["run_id"] == "qwen4_35b_a3b_vllm_w4a16" and mmmu.get("n") == 24


def render_pareto_svg(records: list[dict[str, Any]], out_path: Path) -> None:
    """Render SVG scatter plot of Peak Output Throughput (tok/s) vs 5-Dim Vision+Video+GUI Score (%)."""
    pts = []
    for i, rec in enumerate(records):
        cap = rec.get("capability_evaluation")
        if not cap:
            continue
        tput, _ = _peak_throughput(rec)
        if tput <= 0:
            continue
        score5 = float(cap.get("macro_avg_5dim_vision_video_gui", 0.0))
        different_bundle = _uses_qwen4_bundle_revision(rec)
        bundle_marker = " †" if different_bundle else ""
        pts.append(
            {
                "label": f"{_run_label(rec)} ({tput:.0f} tok/s, {score5:.1f}%){bundle_marker}",
                "tput": tput,
                "score5": score5,
                "color": PALETTE[i % len(PALETTE)],
                "omni": _has_native_audio(rec),
                "different_bundle": different_bundle,
            }
        )

    has_different_bundle = any(p["different_bundle"] for p in pts)
    pad_l, pad_t, pad_b = 85, 86 if has_different_bundle else 70, 75
    label_gap = 22
    pw = 720
    label_x = pad_l + pw + 36
    width = max(980, label_x + max((_text_width(p["label"], 11) for p in pts), default=0) + 24)
    height = max(620, pad_t + pad_b + len(pts) * label_gap + 12)
    ph = height - pad_t - pad_b

    max_x = max([p["tput"] for p in pts] + [100.0]) * 1.15
    min_y = max(0.0, min((p["score5"] for p in pts), default=30.0) - 10.0)
    max_y = min(100.0, max([p["score5"] for p in pts] + [75.0]) + 10.0)

    def sx(v: float) -> float:
        return pad_l + (v / max(max_x, 1e-6)) * pw

    def sy(v: float) -> float:
        return pad_t + ph - ((v - min_y) / max(max_y - min_y, 1e-6)) * ph

    # Scan right to left. A point is dominated if at least as fast a run scores higher.
    pareto = []
    best_score = -1.0
    comparable = [p for p in pts if not p["different_bundle"]]
    for p in sorted(comparable, key=lambda x: (-x["tput"], -x["score5"])):
        if p["score5"] > best_score:
            pareto.append(p)
            best_score = p["score5"]
    pareto.reverse()

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="10"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-family="system-ui,sans-serif" font-size="17" font-weight="700" fill="#0f172a">Pareto Frontier: Peak Serving Throughput (tok/s) vs. Multimodal Capability (%)</text>',
        f'<text x="{width/2}" y="52" text-anchor="middle" font-family="system-ui,sans-serif" font-size="12" fill="#64748b">5-Dim Core Avg (MMMU + MathVista + OCRBench + ScreenSpot GUI + VideoQA) | Outer Ring = Native Audio Omni</text>',
    ]

    if has_different_bundle:
        lines.append(
            f'<text x="{width/2}" y="67" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#64748b">† Different capability bundle revision. Dashed frontier uses the original bundle.</text>'
        )

    for gx in range(6):
        xv = (max_x / 5.0) * gx
        xp = sx(xv)
        lines.append(f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t+ph}" stroke="#e2e8f0" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{xp:.1f}" y="{pad_t+ph+22}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="#475569">{xv:.0f}</text>')

    for gy in range(6):
        yv = min_y + ((max_y - min_y) / 5.0) * gy
        yp = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l+pw}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{pad_l-10}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="11" fill="#475569">{yv:.1f}%</text>')

    lines.append(f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#334155" stroke-width="1.5"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#334155" stroke-width="1.5"/>')
    lines.append(f'<text x="{pad_l+pw/2}" y="{height-18}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#1e293b">Peak Output Token Throughput (tokens / sec)</text>')
    lines.append(f'<text x="24" y="{pad_t+ph/2}" text-anchor="middle" transform="rotate(-90 24 {pad_t+ph/2})" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#1e293b">5-Dim Multimodal Macro Accuracy (%)</text>')

    if len(pareto) >= 2:
        d_str = " L ".join(f"{sx(p['tput']):.1f},{sy(p['score5']):.1f}" for p in pareto)
        lines.append(f'<path d="M {d_str}" fill="none" stroke="#0f172a" stroke-width="2" stroke-dasharray="6,4" opacity="0.65"/>')
    elif len(pareto) == 1:
        px0, py0 = sx(pareto[0]["tput"]), sy(pareto[0]["score5"])
        lines.append(f'<circle cx="{px0:.1f}" cy="{py0:.1f}" r="13" fill="none" stroke="#0f172a" stroke-width="1.5" stroke-dasharray="3,3" opacity="0.6"/>')

    # Reserve one row per label and preserve point order at the right edge.
    # The lower and upper bounds leave room for the other labels in a tight cluster.
    ordered_pts = sorted(pts, key=lambda p: (sy(p["score5"]), -p["tput"]))
    labels = []
    prev_y = pad_t - label_gap + 10
    for i, p in enumerate(ordered_pts):
        cx, cy = sx(p["tput"]), sy(p["score5"])
        upper_y = pad_t + ph - 8 - (len(ordered_pts) - i - 1) * label_gap
        ty = max(prev_y + label_gap, min(cy + 4, upper_y))
        labels.append((ty, p))
        prev_y = ty
        lines.append(
            f'<path d="M {cx:.1f},{cy:.1f} H {pad_l+pw+8} L {label_x-9},{ty-4:.1f}" fill="none" stroke="{p["color"]}" stroke-width="1.1" opacity="0.5"/>'
        )

    for p in pts:
        cx, cy = sx(p["tput"]), sy(p["score5"])
        if p["omni"]:
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="12" fill="none" stroke="{p["color"]}" stroke-width="2.2"/>')
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.5" fill="{p["color"]}" opacity="0.92"/>')

    for ty, p in labels:
        lines.append(
            f'<text x="{label_x}" y="{ty:.1f}" font-family="system-ui,sans-serif" font-size="11" font-weight="600" fill="#0f172a">{_esc(p["label"])}</text>'
        )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_capability_grouped_svg(records: list[dict[str, Any]], out_path: Path) -> None:
    """Render grouped bar chart across all 6 mandatory capability dimensions."""
    dims = [
        ("mmmu_stem", "MMMU STEM"),
        ("math_vista", "MathVista"),
        ("ocr_chart", "OCRBench"),
        ("gui_grounding", "GUI ScreenSpot"),
        ("video_understanding", "Video Temporal"),
        ("audio_multimodal", "Audio Native"),
    ]
    cap_recs = [(r, PALETTE[i % len(PALETTE)]) for i, r in enumerate(records) if r.get("capability_evaluation")]
    legend = [(_run_label(r), color) for r, color in cap_recs]
    n_rows_legend = (len(legend) + 2) // 3
    pad_t = 68 + n_rows_legend * 20
    panel_h, panel_gap = 180, 64
    height = pad_t + 2 * (panel_h + panel_gap)
    pad_l, pad_r = 70, 35
    n_m = max(1, len(cap_recs))
    col_width = _legend_width([label for label, _ in legend])
    # Two rows keep percentage labels legible when many runs share a dimension.
    min_bar_step = _text_width("100", 8) + 2
    group_w = max(290, col_width, math.ceil(n_m * min_bar_step / 0.90))
    width = pad_l + pad_r + 3 * group_w

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="10"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="system-ui,sans-serif" font-size="17" font-weight="700" fill="#0f172a">Unified 6-Dimension Multimodal Capability Benchmark (Accuracy %)</text>',
    ]

    lines.extend(_render_legend(legend, pad_l, col_width))

    bar_w = min(20.0, (group_w * 0.90) / n_m)
    for row in range(2):
        panel_top = pad_t + row * (panel_h + panel_gap)
        baseline = panel_top + panel_h
        for val in range(0, 101, 20):
            y = baseline - val * panel_h / 100
            lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width-pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="4,4"/>')
            lines.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="11" fill="#475569">{val}%</text>')
        lines.append(f'<line x1="{pad_l}" y1="{baseline}" x2="{width-pad_r}" y2="{baseline}" stroke="#334155" stroke-width="1.5"/>')

    for di, (dkey, dtitle) in enumerate(dims):
        baseline = pad_t + (di // 3) * (panel_h + panel_gap) + panel_h
        panel_left = pad_l + (di % 3) * group_w
        gx0 = panel_left + (group_w - n_m * bar_w) / 2
        for mi, (r, color) in enumerate(cap_recs):
            dobj = r["capability_evaluation"]["dimensions"].get(dkey, {})
            val = 0.0 if (dkey == "audio_multimodal" and not _has_native_audio(r)) else float(dobj.get("score_pct", 0.0))
            bh = (val / 100.0) * panel_h
            bx = gx0 + mi * bar_w
            by = baseline - max(1.5, bh)
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(bar_w-1.5, 2.0):.1f}" height="{max(bh, 1.5):.1f}" fill="{color}" rx="2"><title>{_esc(_run_label(r))}: {val:.1f}%</title></rect>')
            if val > 0:
                lines.append(f'<text x="{bx+(bar_w-1.5)/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="8" fill="#334155">{val:.0f}</text>')
        lines.append(f'<text x="{panel_left+group_w/2:.1f}" y="{baseline+24}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="12" font-weight="600" fill="#0f172a">{_esc(dtitle)}</text>')

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_concurrency_svg(records: list[dict[str, Any]], out_path: Path) -> None:
    """Render concurrency scaling curves (c=1, 4, 8, 16) -> Output Throughput (tok/s)."""
    pad_l, pad_r, pad_b = 80, 40, 65
    concs = [1, 4, 8, 16]

    max_y = 100.0
    series = []
    for i, r in enumerate(records):
        pts = []
        for c in concs:
            st = _get_stage(r, f"concurrency_c{c}")
            if st and st.get("num_ok", 0) > 0:
                val = float(st.get("output_tok_per_s", 0.0))
                max_y = max(max_y, val * 1.15)
                pts.append((c, val))
        if pts:
            series.append((_run_label(r), PALETTE[i % len(PALETTE)], pts))

    legend = [(label, color) for label, color, _ in series]
    n_rows_legend = (len(legend) + 2) // 3
    col_width = _legend_width([label for label, _ in legend])
    pad_t = 68 + n_rows_legend * 20
    width, height = max(960, pad_l + 3 * col_width + pad_r), 435 + n_rows_legend * 20
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    def sx(c: int) -> float:
        idx = concs.index(c)
        return pad_l + (idx / max(len(concs) - 1, 1)) * pw

    def sy(v: float) -> float:
        return pad_t + ph - (v / max(max_y, 1e-6)) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="10"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="system-ui,sans-serif" font-size="17" font-weight="700" fill="#0f172a">Multimodal Serving Throughput Scaling Across Concurrency (768x768 Image + Text)</text>',
    ]
    lines.extend(_render_legend(legend, pad_l, col_width))

    for gy in range(6):
        yv = (max_y / 5.0) * gy
        yp = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l+pw}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{pad_l-10}" y="{yp+4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="11" fill="#475569">{yv:.0f}</text>')

    for c in concs:
        xp = sx(c)
        lines.append(f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t+ph}" stroke="#f1f5f9"/>')
        lines.append(f'<text x="{xp:.1f}" y="{pad_t+ph+22}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="12" font-weight="600" fill="#334155">c = {c}</text>')

    for _, col, pts in series:
        d = " L ".join(f"{sx(c):.1f},{sy(v):.1f}" for c, v in pts)
        lines.append(f'<path d="M {d}" fill="none" stroke="{col}" stroke-width="2.8"/>')
        for c, v in pts:
            lines.append(f'<circle cx="{sx(c):.1f}" cy="{sy(v):.1f}" r="5" fill="{col}"/>')

    lines.append(f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#334155" stroke-width="1.5"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#334155" stroke-width="1.5"/>')
    lines.append(f'<text x="{pad_l+pw/2}" y="{height-16}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#1e293b">Concurrent In-Flight Multimodal Requests</text>')
    lines.append(f'<text x="22" y="{pad_t+ph/2}" text-anchor="middle" transform="rotate(-90 22 {pad_t+ph/2})" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#1e293b">Output Throughput (tokens / s)</text>')
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_ablation_svg(records: list[dict[str, Any]], out_path: Path) -> None:
    """Render horizontal two-panel ablation chart: Prefix-Cache TTFT Speedup & Resolution TTFT Scaling."""
    row_h = 34
    pad_t, pad_b = 76, 24
    height = pad_t + pad_b + max(1, len(records)) * row_h
    labels = [_run_label(r) for r in records]
    label_x = max(240, 24 + max((_text_width(label, 11) for label in labels), default=0))
    bar_width = 240
    cache_x = label_x + 16

    def ttft(rec: dict[str, Any], stage: str) -> float:
        return float(_get_stage(rec, stage).get("ttft_p50_ms", 0.0))

    cache = [(ttft(r, "prefix_cache_cold_turn1"), ttft(r, "prefix_cache_warm_turns2_4")) for r in records]
    resolution = [
        tuple(ttft(r, f"resolution_{px}p") for px in (384, 768, 1280))
        for r in records
    ]
    cache_scale = max((ms for row in cache for ms in row), default=0.0) or 1.0
    res_scale = max((ms for row in resolution for ms in row), default=0.0) or 1.0
    cache_labels = [
        f"{cold:.0f} / {warm:.0f} ms ({cold / warm:.2f}×)"
        if cold > 0 and warm > 0 else " / ".join(f"{ms:.0f}" if ms > 0 else "—" for ms in (cold, warm)) + " ms"
        for cold, warm in cache
    ]
    res_labels = [
        " / ".join(f"{ms:.0f}" if ms > 0 else "—" for ms in row) + " ms"
        for row in resolution
    ]
    cache_text_x = cache_x + bar_width + 10
    res_x = cache_text_x + max((_text_width(label, 10) for label in cache_labels), default=0) + 28
    res_text_x = res_x + bar_width + 10
    width = max(1060, res_text_x + max((_text_width(label, 10) for label in res_labels), default=0) + 24)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="10"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-family="system-ui,sans-serif" font-size="16.5" font-weight="700" fill="#0f172a">Multimodal Acceleration Ablations: Prefix-Cache Reuse &amp; Visual Resolution Scaling (P50 TTFT ms)</text>',
        f'<text x="{cache_x}" y="54" font-family="system-ui,sans-serif" font-size="12" font-weight="600" fill="#1e293b">1024p Cold (Gray) / Cached (Green)</text>',
        f'<text x="{res_x}" y="54" font-family="system-ui,sans-serif" font-size="12" font-weight="600" fill="#1e293b">384p (Blue) / 768p (Amber) / 1280p (Red)</text>',
    ]

    for idx, (label, cache_row, res_row) in enumerate(zip(labels, cache, resolution, strict=True)):
        y0 = pad_t + idx * row_h
        if idx % 2 == 1:
            lines.append(f'<rect x="12" y="{y0}" width="{width-24}" height="{row_h}" fill="#f8fafc" rx="4"/>')
        lines.append(f'<text x="{label_x}" y="{y0+21}" text-anchor="end" font-family="system-ui,sans-serif" font-size="11" font-weight="600" fill="#0f172a">{_esc(label)}</text>')

        for ms, color, y in zip(cache_row, ("#94a3b8", "#059669"), (y0+6, y0+17), strict=True):
            if ms > 0:
                lines.append(f'<rect x="{cache_x}" y="{y}" width="{bar_width * ms / cache_scale:.2f}" height="9" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{cache_text_x}" y="{y0+21}" font-family="system-ui,sans-serif" font-size="10" fill="#065f46">{cache_labels[idx]}</text>')

        for ms, color, y in zip(res_row, ("#2563eb", "#d97706", "#dc2626"), (y0+4, y0+13, y0+22), strict=True):
            if ms > 0:
                lines.append(f'<rect x="{res_x}" y="{y}" width="{bar_width * ms / res_scale:.2f}" height="7" fill="{color}" rx="1.5"/>')
        lines.append(f'<text x="{res_text_x}" y="{y0+21}" font-family="system-ui,sans-serif" font-size="10" fill="#334155">{res_labels[idx]}</text>')

    for x in (cache_x, res_x):
        lines.append(f'<line x1="{x}" y1="{pad_t}" x2="{x}" y2="{height-pad_b}" stroke="#475569" stroke-width="1.2"/>')
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _build_dynamic_insights(records: list[dict[str, Any]]) -> list[str]:
    """Synthesize data-backed scientific takeaways directly from measured artifacts."""
    by_id = {r["run_id"]: r for r in records}
    cap_recs = [r for r in records if r.get("capability_evaluation")]
    bullets: list[str] = []

    comparable = [r for r in cap_recs if not _uses_qwen4_bundle_revision(r)]
    if comparable:
        best5 = max(comparable, key=lambda r: float(r["capability_evaluation"].get("macro_avg_5dim_vision_video_gui", 0.0)))
        best6 = max(comparable, key=_effective_omni6_score)
        b5_sc = best5["capability_evaluation"]["macro_avg_5dim_vision_video_gui"]
        b6_sc = _effective_omni6_score(best6)
        b5_names = ", ".join(
            f"`{_run_label(r)}`" for r in comparable
            if r["capability_evaluation"].get("macro_avg_5dim_vision_video_gui") == b5_sc
        )
        b6_names = ", ".join(f"`{_run_label(r)}`" for r in comparable if _effective_omni6_score(r) == b6_sc)
        bullets.append(
            f"1. **Capability Leaders on the Frozen 150-Item Benchmark**\n"
            f"   - **Highest 5-dim (Vision + Video + GUI) average: `{b5_sc:.2f}%`**, achieved by {b5_names}.\n"
            f"   - **Highest 6-dim full omni-modal average (including native audio): `{b6_sc:.2f}%`**, achieved by {b6_names}."
        )

    kimi_r = by_id.get("kimi_vl_a3b_vllm_fp8")
    mcpm_v = by_id.get("minicpm_v45_8b_vllm_awq_t4")
    if kimi_r or mcpm_v:
        arch_parts = []
        if kimi_r:
            k_tput, k_c = _peak_throughput(kimi_r)
            k_tpot = _get_stage(kimi_r, "concurrency_c1").get("tpot_p50_ms", 0.0)
            k_mv = kimi_r.get("capability_evaluation", {}).get("dimensions", {}).get("math_vista", {}).get("score_pct", 0.0)
            arch_parts.append(
                f"**Sparse MoE Dividend (`Kimi-VL-A3B-16B`, 16.4B total / 2.8B active)**: single-stream decode latency drops to **`{k_tpot:.2f} ms/tok`** (`2.6×–3.8×` faster than 8B–12B dense models on the same L4 GPU), c={k_c} concurrent throughput reaches **`{k_tput:.1f} tok/s`**, and `MathVista` scores `{k_mv:.1f}%`. Note that uncropped `1280×1280` inputs via native-resolution `MoonViT` exceed the `8,192`-token context ceiling (and ultra-high-res screenshots can emit `2,070` vision embedding tokens against vLLM's default `2,048` encoder cache budget); production deployments should set `--max-model-len 16384` or cap longest image side at `<=1024p`"
            )
        if mcpm_v:
            mv_vid = mcpm_v.get("capability_evaluation", {}).get("dimensions", {}).get("video_understanding", {}).get("score_pct", 0.0)
            mv_gui = mcpm_v.get("capability_evaluation", {}).get("dimensions", {}).get("gui_grounding", {}).get("score_pct", 0.0)
            mv_5d = mcpm_v.get("capability_evaluation", {}).get("macro_avg_5dim_vision_video_gui", 0.0)
            arch_parts.append(
                f"**High-Ratio Vision Token Compression (`MiniCPM-V-4.5-8B` 3D-Resampler)**: even on a free-tier `T4 AWQ-INT4` node, 3D-Resampler temporal fusion achieves **`{mv_vid:.1f}%`** on `TaskMeAnything` multi-frame video QA and **`{mv_gui:.1f}%`** on `ScreenSpot` GUI grounding (`{mv_5d:.2f}%` 5-dim avg)"
            )
        bullets.append(f"{len(bullets) + 1}. **Sparse MoE & 3D-Resampler Architectural Findings**\n   - " + ";\n   - ".join(arch_parts) + ".")

    # Engine Duel: SGLang vs vLLM on Qwen3-VL-8B FP8
    vllm_q = by_id.get("qwen3_vl_8b_vllm_fp8")
    sgl_q = by_id.get("qwen3_vl_8b_sglang_fp8")
    if vllm_q and sgl_q:
        v_tput, v_c = _peak_throughput(vllm_q)
        s_tput, s_c = _peak_throughput(sgl_q)
        v_warm = float(_get_stage(vllm_q, "prefix_cache_warm_turns2_4").get("ttft_p50_ms", 0.0))
        s_warm = float(_get_stage(sgl_q, "prefix_cache_warm_turns2_4").get("ttft_p50_ms", 0.0))
        v_sc = (vllm_q.get("capability_evaluation") or {}).get("macro_avg_5dim_vision_video_gui", 0.0)
        s_sc = (sgl_q.get("capability_evaluation") or {}).get("macro_avg_5dim_vision_video_gui", 0.0)
        bullets.append(
            f"{len(bullets) + 1}. **Same-GPU Same-Checkpoint Engine Comparison (`SGLang` vs. `vLLM` on `Qwen3-VL-8B-FP8` · L4)**:\n"
            f"   - Peak concurrent output throughput: `vLLM` reaches **`{v_tput:.1f} tok/s` (c={v_c})** vs. `SGLang` at **`{s_tput:.1f} tok/s` (c={s_c})**;\n"
            f"   - Warm multi-turn image cache latency (Turns 2–4 Warm P50 TTFT): `vLLM APC` records **`{v_warm:.1f} ms`** vs. `SGLang RadixAttention` at **`{s_warm:.1f} ms`**, with 5-dim capability scores of `{v_sc:.2f}%` vs. `{s_sc:.2f}%`. Note that this SGLang build accepted audio payloads without raising HTTP 400, so native audio remains scored as unavailable per model modality support."
        )

    # Precision & Cross-Hardware Ablation (BF16 vs FP8 on L4, FP8 L4 vs AWQ-INT4 T4)
    bf16_q = by_id.get("qwen3_vl_8b_vllm_bf16")
    t4_q = by_id.get("qwen3_vl_8b_vllm_awq_t4")
    if vllm_q and (bf16_q or t4_q):
        parts = []
        v_tput, _ = _peak_throughput(vllm_q)
        v_sc = (vllm_q.get("capability_evaluation") or {}).get("macro_avg_5dim_vision_video_gui", 0.0)
        if bf16_q:
            b_tput, _ = _peak_throughput(bf16_q)
            b_sc = (bf16_q.get("capability_evaluation") or {}).get("macro_avg_5dim_vision_video_gui", 0.0)
            gain = (v_tput / b_tput) if b_tput > 0 else 1.0
            parts.append(
                f"Switching `Qwen3-VL-8B` on `L4 (sm_89)` from `BF16` to native `FP8 + FP8 KV Cache` raises peak throughput from `{b_tput:.1f}` to **`{v_tput:.1f} tok/s` (`{gain:.2f}×`)**, with 5-dim accuracy shifting from `{b_sc:.2f}%` to `{v_sc:.2f}%`"
            )
        if t4_q:
            t_tput, _ = _peak_throughput(t4_q)
            t_sc = (t4_q.get("capability_evaluation") or {}).get("macro_avg_5dim_vision_video_gui", 0.0)
            l4_gain = (v_tput / t_tput) if t_tput > 0 else 1.0
            parts.append(
                f"Comparing against free-tier `T4 AWQ-INT4 (float16)` (`{t_tput:.1f} tok/s` peak, `{t_sc:.2f}%` 5-dim), `L4 FP8` delivers a **`{l4_gain:.2f}×` throughput speedup** while `T4 AWQ-INT4` preserves solid offline evaluation fidelity (`{v_sc - t_sc:+.2f}` pp delta)"
            )
        bullets.append(f"{len(bullets) + 1}. **Quantization Precision & Cross-Tier Hardware Ablation (`BF16` vs. `L4 FP8` vs. `T4 AWQ-INT4`)**:\n   - " + ";\n   - ".join(parts) + ".")

    # Prefix Cache & Resolution Budget Lever
    speedups = []
    res_drops = []
    for r in records:
        cold = float(_get_stage(r, "prefix_cache_cold_turn1").get("ttft_p50_ms", 0.0))
        warm = float(_get_stage(r, "prefix_cache_warm_turns2_4").get("ttft_p50_ms", 0.0))
        if cold > 0 and warm > 0:
            speedups.append((cold / warm, r.get("run_config", {}).get("display_name") or r["run_id"]))
        r1280 = float(_get_stage(r, "resolution_1280p").get("ttft_p50_ms", 0.0))
        r768 = float(_get_stage(r, "resolution_768p").get("ttft_p50_ms", 0.0))
        if r1280 > 0 and r768 > 0:
            res_drops.append((1.0 - r768 / r1280) * 100.0)
    if speedups or res_drops:
        parts = [f"{len(bullets) + 1}. **Visual Resolution Budgeting & Multi-Turn Prefix Caching**"]
        if res_drops:
            avg_drop = sum(res_drops) / len(res_drops)
            parts.append(
                f"   - Reducing input resolution from `1280×1280` to `768×768` across "
                f"{len(res_drops)} complete configurations yields an average P50 TTFT change of **`{-avg_drop:+.1f}%`**."
            )
        if speedups:
            max_sp, sp_lbl = max(speedups, key=lambda x: x[0])
            parts.append(f"   - On `1024×1024` multi-turn queries, prefix-cache reuse reaches a peak cold-vs-warm TTFT speedup of **`{max_sp:.2f}×`** (`{sp_lbl}`).")
        bullets.append("\n".join(parts))

    # Sparse MoE & GUI Grounding Icon vs Text insight
    gui_recs = [
        (r.get("run_config", {}).get("display_name") or r["run_id"], r["capability_evaluation"]["dimensions"]["gui_grounding"])
        for r in comparable
        if "gui_grounding" in r["capability_evaluation"]["dimensions"]
    ]
    if gui_recs:
        best_gui_lbl, best_gui = max(gui_recs, key=lambda x: float(x[1].get("score_pct", 0.0)))
        bullets.append(
            f"{len(bullets) + 1}. **GUI Screen Element Grounding (Agent Dimension)**\n"
            f"   - Top GUI grounding run on the 150-item archive: **`{best_gui_lbl}` (`{best_gui.get('score_pct', 0):.1f}%` overall Point-in-BBox, Text `{best_gui.get('text_acc_pct', 0):.1f}%` vs. Icon `{best_gui.get('icon_acc_pct', 0):.1f}%`, mean normalized center L2 error `{best_gui.get('mean_center_l2_error', 0):.4f}`)**."
        )

    # Qwen4-35B-A3B Frontier MoE (35B Total / 3B Active + 20B Engram Offload) analysis
    qwen4_recs = [r for r in cap_recs if "qwen4" in r["run_id"]]
    if qwen4_recs:
        q4_parts = []
        for qr in qwen4_recs:
            q_lbl = qr.get("run_config", {}).get("display_name") or qr["run_id"]
            q_tput, q_c = _peak_throughput(qr)
            q_c1 = _get_stage(qr, "concurrency_c1")
            q_ttft = float(q_c1.get("ttft_p50_ms", 0.0))
            q_tpot = float(q_c1.get("tpot_p50_ms", 0.0))
            q_5d = float(qr["capability_evaluation"].get("macro_avg_5dim_vision_video_gui", 0.0))
            q_vram = float(qr.get("vram_peak_mib", 0.0))
            q_dims = qr["capability_evaluation"].get("dimensions", {})
            q_mmmu_d = q_dims.get("mmmu_stem", {})
            q_mmmu = float(q_mmmu_d.get("score_pct", 0.0))
            q_mmmu_ok = int(q_mmmu_d.get("ok", 0))
            q_mmmu_n = int(q_mmmu_d.get("n", 0))
            q_mv = float(q_dims.get("math_vista", {}).get("score_pct", 0.0))
            q_ocr = float(q_dims.get("ocr_chart", {}).get("score_pct", 0.0))
            q_gui = float(q_dims.get("gui_grounding", {}).get("score_pct", 0.0))
            q_vid = float(q_dims.get("video_understanding", {}).get("score_pct", 0.0))
            sla_note = f" (MMMU valid responses: {q_mmmu_ok}/{q_mmmu_n})" if "ok" in q_mmmu_d else ""
            q4_parts.append(
                f"**`{q_lbl}`**: peak VRAM **`{q_vram:.0f} MiB`**, "
                f"c=1 P50 TTFT `{q_ttft:.1f} ms`, c=1 TPOT `{q_tpot:.2f} ms/tok`, peak throughput **`{q_tput:.1f} tok/s` (c={q_c})**, "
                f"and 5-dim Vision+Video+GUI average **`{q_5d:.2f}%`** (MMMU `{q_mmmu:.1f}%` / MathVista `{q_mv:.1f}%` / OCRBench `{q_ocr:.1f}%` / GUI `{q_gui:.1f}%` / Video `{q_vid:.1f}%`){sla_note}"
            )
        n_b = len(bullets) + 1
        bullets.append(
            f"{n_b}. **`Qwen4-35B-A3B` Dual-Track Measurement**\n"
            "   - " + ".\n   - ".join(q4_parts) + "."
        )

    if not bullets:
        bullets.append("1. **Summary Complete**: See the serving performance and 6-dimension capability matrices above.")
    return bullets


def generate_scientific_report(
    results_dir: Path,
    repo_root: Path,
    colab_fleet_meta: dict[str, Any] | None = None,
    *,
    write_readme: bool = True,
) -> Path:
    """Render standalone benchmark results, including outputs from the Colab notebook."""
    json_files = sorted(results_dir.glob("*.json"))
    records = []
    for p in json_files:
        txt = p.read_text(encoding="utf-8")
        if '"run_id"' in txt and '"serving_performance"' in txt:
            records.append(json.loads(txt))
    if not records:
        raise ValueError(f"No benchmark JSON records found in {results_dir}")

    # Group runs by GPU and order each group by measured accuracy, then throughput.
    records.sort(
        key=lambda r: (
            r.get("hardware", {}).get("gpu_name", ""),
            -float((r.get("capability_evaluation") or {}).get("macro_avg_5dim_vision_video_gui", 0.0)),
            -_peak_throughput(r)[0],
        )
    )

    assets_dir = repo_root / "assets"
    render_pareto_svg(records, assets_dir / "pareto_frontier.svg")
    render_capability_grouped_svg(records, assets_dir / "capability_6dim_grouped.svg")
    render_concurrency_svg(records, assets_dir / "concurrency_scaling.svg")
    render_ablation_svg(records, assets_dir / "ablation_speedup.svg")

    gpu_counts = Counter(r.get("hardware", {}).get("gpu_name", "Unknown GPU") for r in records)
    gpu_summary = ", ".join(f"{count} × `{gpu}`" for gpu, count in sorted(gpu_counts.items()))
    engines = {"vllm": "vLLM", "sglang": "SGLang"}
    engine_names = sorted({
        engines.get(engine, engine)
        for r in records
        if (engine := r.get("run_config", {}).get("engine"))
    })
    engine_summary = " / ".join(engine_names)
    cap_records = [r for r in records if r.get("capability_evaluation")]
    n_items = 150
    tier_counts = Counter()
    for r in records:
        params = r.get("run_config", {}).get("total_params_b")
        if params is None:
            continue
        params = float(params)
        if params < 7:
            tier_counts["<7B"] += 1
        elif params <= 21:
            tier_counts["7B–21B"] += 1
        elif 24 <= params <= 35:
            tier_counts["24B–35B"] += 1
        else:
            tier_counts["Other Scales"] += 1
    reported_tiers = [tier for tier in ("<7B", "7B–21B", "24B–35B", "Other Scales") if tier_counts[tier]]
    scope = " / ".join(reported_tiers)
    tier_summary = ", ".join(
        f"`{tier}` ({tier_counts[tier]} {'run' if tier_counts[tier] == 1 else 'runs'})"
        for tier in reported_tiers
    )

    mermaid_block = [
        "```mermaid",
        "flowchart TD",
        '    orch["Local Orchestrator"] --> bundle["6-Dim Eval Bundle"]',
    ]
    for i, gpu in enumerate(sorted(gpu_counts)):
        mermaid_label = gpu.replace("NVIDIA ", "").replace("Tesla ", "").replace('"', "'")[:20].strip()
        mermaid_block.extend([f'    bundle --> gpu{i}["{mermaid_label}"]', f'    gpu{i} --> eval["Dual-Track Bench"]'])
    if any(_uses_qwen4_bundle_revision(r) for r in records):
        mermaid_block.extend([
            '    orch --> q4bundle["149-Item Bundle"]',
            '    q4bundle --> q4["Qwen4 L4 Node"]',
            '    q4 --> eval',
        ])
    mermaid_block.extend(['    eval --> out["Pareto Report"]', "```"])

    coverage_notes = []
    for r in cap_records:
        dims = r["capability_evaluation"]["dimensions"]
        counts = [dims.get(dim, {}).get("n") for dim in CORE_DIMENSIONS]
        if _uses_qwen4_bundle_revision(r):
            coverage_notes.append(
                f"- **{_run_label(r)}** used the 149-item bundle revision (24 MMMU items). "
                "Compared with the original 150-item archive, 20 MMMU manifest entries sharing the same IDs and 25 same-named media files differ. "
                "Charts retain this measured run, while capability scores are presented for descriptive reference only; item-level paired comparisons are restricted to the identical archive."
            )
        elif all(count is not None for count in counts) and sum(counts) != n_items:
            coverage_notes.append(f"- **{_run_label(r)}** evaluated {sum(counts)} items total ({counts[0]} MMMU items).")
        if r["run_id"] == "gemma4_e4b_vllm_w4a16_t4" and not _has_native_audio(r):
            coverage_notes.append(
                f"- **{_run_label(r)}** is a T4 compatibility diagnostic run. "
                "Its native audio encoder hit a BF16/FP16 dtype mismatch on Turing SM75, and subsequent ASR-cascade requests also failed. "
                "This row retains its measured serving performance and vision capability scores."
            )

    report_lines: list[str] = [
        f"# Multi-Scale Multimodal Benchmark on Colab ({scope})" if scope else "# Multimodal Benchmark on Colab",
        "",
        f"> **Experimental Scope**: This report covers **{len(records)} end-to-end model deployments and evaluations** ({gpu_summary}) executed on live Google Colab GPUs. Serving latency (`TTFT` / `TPOT`), concurrent throughput (`tok/s`), VRAM footprints (`MiB`), and 6-dimension capability scores (150 target items with 95% Bootstrap CIs, $B=1000$) were measured via local `/v1/chat/completions` endpoints. Raw per-item inference logs are archived under [`results/`](./results/).",
        "",
        "---",
        "",
        "## 1. Experimental Topology & Concurrent Colab Orchestration",
        "",
        f"Models are deployed across isolated Colab GPU sessions via `google-colab-cli` running {engine_summary}, followed by unified dual-track benchmarking.",
        "",
        *mermaid_block,
        "",
        "### Parameter Scales, GPUs & Frozen Evaluation Bundle",
        "",
        f"- **Parameter Scale Coverage**: {tier_summary}." if tier_summary else "- **Parameter Scales**: see run configuration matrix below.",
        f"- **GPU Fleet Distribution**: {gpu_summary} (multiple model runs may be scheduled sequentially per GPU tier).",
        f"- **Frozen Evaluation Bundle**: {n_items} stratified items (`seed=42`) spanning static images, 6-frame temporal video sequences, 16kHz mono WAV audio clips, and `openai/whisper-tiny` ASR transcripts.",
        "",
        "![Pareto Frontier](./assets/pareto_frontier.svg)",
        "",
        "---",
        "",
        "## 2. Evaluated Model Matrix & Measured Resource Footprint",
        "",
        "| Run ID | Family | Model Checkpoint | Architecture (Total / Active) | Engine & Precision | GPU | Cold Start | Ready / Peak VRAM (MiB) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |",
    ]

    for r in records:
        cfg = r.get("run_config", {})
        hw_name = r.get("hardware", {}).get("gpu_name", "").replace("NVIDIA ", "").replace("Tesla ", "")
        report_lines.append(
            f"| `{r['run_id']}` | **{cfg.get('family', '-')}** | `{cfg.get('model_id', '')}` | "
            f"{cfg.get('arch_paradigm', '-')} ({cfg.get('total_params_b', '?')}B / {cfg.get('active_params_b', '?')}B) | "
            f"`{cfg.get('engine', '').upper()}` · `{cfg.get('precision_label', cfg.get('quantization') or 'auto')}` | "
            f"{hw_name} | {r.get('cold_start_seconds', 0):.1f}s | "
            f"{r.get('vram_ready_mib', 0):.0f} / {r.get('vram_peak_mib', 0):.0f} |"
        )

    report_lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Track A: Serving Performance (TTFT / TPOT / Concurrent Throughput)",
            "",
            "`—` indicates a missing or uncompleted stage.",
            "",
            "Workload: unified `/v1/chat/completions` SSE streaming protocol with unique `768×768` structured image-text inputs (generated per request to prevent spurious cache hits), measuring client-side `TTFT`, per-token decode latency `TPOT`, and output throughput across concurrency levels `c = 1, 4, 8, 16`.",
            "",
            "![Concurrency Scaling](./assets/concurrency_scaling.svg)",
            "",
            "### 3.1 Core Serving Performance Comparison",
            "",
            "| Model & Engine Config | GPU | c=1 TTFT P50 / P95 (ms) | c=1 TPOT P50 (ms/tok) | c=1 (tok/s) | c=4 (tok/s) | c=8 (tok/s) | c=16 (tok/s) | Peak Req Rate (req/s) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for r in records:
        cfg = r.get("run_config", {})
        lbl = cfg.get("display_name") or r["run_id"]
        hw_short = r.get("hardware", {}).get("gpu_name", "").replace("NVIDIA ", "").replace("Tesla ", "")
        c1 = _get_stage(r, "concurrency_c1")
        c4 = _get_stage(r, "concurrency_c4")
        c8 = _get_stage(r, "concurrency_c8")
        c16 = _get_stage(r, "concurrency_c16")
        peak_reqs = max(
            float(s.get("req_per_s", 0.0))
            for s in [c1, c4, c8, c16]
            if s
        ) if any([c1, c4, c8, c16]) else 0.0
        cells = [
            _format_metric(c1, "ttft_p50_ms") + " / " + _format_metric(c1, "ttft_p95_ms"),
            _format_metric(c1, "tpot_p50_ms", ".2f"),
            *(_format_metric(stage, "output_tok_per_s") for stage in (c1, c4, c8, c16)),
            f"{peak_reqs:.2f}" if any((c1, c4, c8, c16)) else "—",
        ]
        report_lines.append(f"| **{lbl}** | {hw_short} | " + " | ".join(cells) + " |")

    report_lines.extend(
        [
            "",
            "### 3.2 Visual Resolution Budgeting & Multi-Turn Prefix Cache Ablations",
            "",
            "![Ablation Speedup](./assets/ablation_speedup.svg)",
            "",
            "| Model & Engine Config | 384p TTFT P50 (ms) | 768p TTFT P50 (ms) | 1280p TTFT P50 (ms) | 1024p Cold Turn-1 TTFT (ms) | Turns 2–4 Cached TTFT (ms) | Cache Speedup |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for r in records:
        cfg = r.get("run_config", {})
        lbl = cfg.get("display_name") or r["run_id"]
        r384 = _get_stage(r, "resolution_384p")
        r768 = _get_stage(r, "resolution_768p")
        r1280 = _get_stage(r, "resolution_1280p")
        cold = _get_stage(r, "prefix_cache_cold_turn1")
        warm = _get_stage(r, "prefix_cache_warm_turns2_4")
        cold_ttft = float(cold.get("ttft_p50_ms", 0.0))
        warm_ttft = float(warm.get("ttft_p50_ms", 0.0))
        speedup = f"{cold_ttft / warm_ttft:.2f}×" if warm_ttft > 0 and cold_ttft > 0 else "—"
        ttft_cells = " | ".join(_format_metric(stage, "ttft_p50_ms") for stage in (r384, r768, r1280, cold, warm))
        report_lines.append(f"| **{lbl}** | {ttft_cells} | **{speedup}** |")

    report_lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Track B: Unified 6-Dimension Multimodal Capability Evaluation",
            "",
            f"Target benchmark: **{n_items} frozen items** (25 items per dimension), evaluated deterministically at `temperature=0.0` with `[95% Bootstrap CI]` bounds.",
            "1. **College-Level STEM & Humanities (`MMMU`)**: `MMMU/MMMU` validation split (diagrams, schematics, and multi-step multiple-choice reasoning across CS, math, physics, biology, economics, and EE).",
            "2. **Visual Mathematical Reasoning (`MathVista`)**: `AI4Math/MathVista` (`testmini`: geometry proofs, function plots, and numeric calculation).",
            "3. **Dense OCR & Charts (`OCRBench`)**: `echo840/OCRBench` (scene text, document KIE, handwritten text, and mathematical formulas).",
            "4. **GUI Screen Element Grounding (`ScreenSpot` — Mandatory Agent Metric)**: `rootsautomation/ScreenSpot` (Windows/macOS/Web/iOS/Android screenshots evaluating `Point-in-BBox` hit rate on `[0,1000]` normalized coordinates across **Icon** and **Text** widgets).",
            "5. **Multi-Frame Temporal Video QA (`TaskMeAnything-VideoQA` — Mandatory Video Metric)**: `weikaih/TaskMeAnything-v1-videoqa-2024` (6 uniformly sampled frames from real embedded MP4 clips testing concurrent actions, spatial motion, 3D rotation, and dynamic object relations).",
            "6. **Audio Multimodal Understanding (`MMAU + VoiceBench` — Mandatory Audio Metric)**: `gamma-lab-umd/MMAU-test-mini` (acoustic events, music structure, paralinguistics) + `hlt-lab/voicebench` (spoken STEM QA). Native `input_audio` omni models (`Gemma-4-12B-it`, `Gemma-4-E4B-it`, `MiniCPM-o-2.6`) receive 16kHz WAV waveforms end-to-end; vision-only models score `0.0% (N/A)` natively and are benchmarked with `Whisper-tiny + VLM` cascade in Section 4.3.",
            "",
            *coverage_notes,
            "",
            "![6-Dim Capability](./assets/capability_6dim_grouped.svg)",
            "",
            "### 4.1 6-Dimension Capability Leaderboard (Accuracy % & 95% Bootstrap CI)",
            "",
            "| Model & Engine Config | MMMU | MathVista | OCRBench | GUI Grounding | Video Temporal | Native Audio | **5-Dim Vision+Video+GUI Avg** | **6-Dim Full Omni Avg** |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for r in cap_records:
        cfg = r.get("run_config", {})
        lbl = cfg.get("display_name") or r["run_id"]
        cap = r["capability_evaluation"]
        dims = cap["dimensions"]
        has_aud = _has_native_audio(r)
        omni6_sc = _effective_omni6_score(r)

        def _fmt(dk: str) -> str:
            if dk == "audio_multimodal" and not has_aud:
                return "0.0% *(N/A)*"
            d = dims.get(dk, {})
            return f"{d.get('score_pct', 0):.1f}% `[{d.get('ci95_low', 0):.0f},{d.get('ci95_high', 0):.0f}]`"

        report_lines.append(
            f"| **{lbl}** | {_fmt('mmmu_stem')} | {_fmt('math_vista')} | {_fmt('ocr_chart')} | "
            f"{_fmt('gui_grounding')} | {_fmt('video_understanding')} | {_fmt('audio_multimodal')} | "
            f"**{cap.get('macro_avg_5dim_vision_video_gui', 0):.2f}%** | "
            f"**{omni6_sc:.2f}%** |"
        )

    report_lines.extend(
        [
            "",
            "### 4.2 Deep Dive A: GUI Screen Grounding Breakdown (Icon vs. Text & Center L2 Error)",
            "",
            "| Model & Engine Config | Overall Hit Rate (Point-in-BBox) | Text Widget Hit Rate | Icon Widget Hit Rate | Mean Center L2 Error (Normalized Screen) | Avg Output Tokens |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in cap_records:
        lbl = r.get("run_config", {}).get("display_name") or r["run_id"]
        g = r["capability_evaluation"]["dimensions"].get("gui_grounding", {})
        l2 = g.get("mean_center_l2_error")
        l2_str = f"{l2:.4f} (~{l2*100:.1f}% screen)" if l2 is not None else "—"
        report_lines.append(
            f"| **{lbl}** | **{g.get('score_pct', 0):.1f}%** | {g.get('text_acc_pct', 0):.1f}% | "
            f"{g.get('icon_acc_pct', 0):.1f}% | {l2_str} | {g.get('avg_completion_tokens', 0):.1f} |"
        )

    report_lines.extend(
        [
            "",
            "### 4.3 Deep Dive B: Audio Multimodality Paradigm (Native Omni vs. `Whisper + VLM` Cascade)",
            "",
            "| Model Config | Audio Mode | Native `input_audio` Score | `Whisper-tiny` Cascade Score | Architectural Insight |",
            "| :--- | :--- | ---: | ---: | :--- |",
        ]
    )
    for r in cap_records:
        lbl = r.get("run_config", {}).get("display_name") or r["run_id"]
        cap = r["capability_evaluation"]
        dims = cap["dimensions"]
        if _has_native_audio(r):
            nat = dims.get("audio_multimodal", {})
            report_lines.append(
                f"| **{lbl}** | **Native End-to-End Audio Encoder** | **{nat.get('score_pct', 0):.1f}%** `[{nat.get('ci95_low', 0):.0f},{nat.get('ci95_high', 0):.0f}]` | — | Directly perceives acoustic events, instruments, speaker traits, and speech semantics without ASR bottleneck |"
            )
        elif r.get("run_config", {}).get("supports_native_audio"):
            native = dims.get("audio_multimodal", {})
            cascade = dims.get("audio_asr_cascade", {})
            limit = f"{native.get('ok', 0)}/{native.get('n', 0)} ok"
            cascade_cell = (
                f"{cascade['score_pct']:.1f}% ({cascade['ok']}/{cascade['n']} ok)" if cascade else "—"
            )
            report_lines.append(
                f"| **{lbl}** | Declared Native Audio | 0.0% ({limit}) | {cascade_cell} | Native audio requests failed on target hardware |"
            )
        elif (
            cap.get("silent_audio_drop_detected")
            or cap.get("native_audio_supported")
            or int(dims.get("audio_multimodal", {}).get("ok", 0)) > 0
        ):
            blind = dims.get("audio_multimodal", {})
            casc = dims.get("audio_asr_cascade", {})
            casc_str = f"{casc.get('score_pct', 0):.1f}% `[{casc.get('ci95_low', 0):.0f},{casc.get('ci95_high', 0):.0f}]`" if casc else "—"
            report_lines.append(
                f"| **{lbl}** | Vision-Only (Silent Audio Drop) | 0.0% *(text-only blind guess {blind.get('score_pct', 0):.1f}%)* | {casc_str} | Server accepted audio payload without HTTP 400; native score remains N/A per model modality support |"
            )
        else:
            casc = dims.get("audio_asr_cascade", {})
            casc_str = f"{casc.get('score_pct', 0):.1f}% `[{casc.get('ci95_low', 0):.0f},{casc.get('ci95_high', 0):.0f}]`" if casc else "—"
            report_lines.append(
                f"| **{lbl}** | Vision-Text Backbone + ASR Cascade | 0.0% *(N/A)* | {casc_str} | ASR recovers spoken STEM QA (VoiceBench), while acoustic/music/paralinguistic tasks (MMAU) fail due to lost audio cues |"
            )

    report_lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Key Scientific Findings & Engineering Recommendations",
            "",
            "\n\n".join(_build_dynamic_insights(records)),
            "",
            "---",
            "",
            "## 6. Reproduction Guide",
            "",
            "Reproducing the exact paired multi-scale benchmark requires the frozen 150-item archive `eval_bundle.tar.gz` "
            "(SHA-256: `6a94f04d75d70b29332728bee7bc13e9cab282e5e96b2fed434ab5441b92090a`). "
            "Running `scripts/build_bundle_remote.py` creates a fresh bundle revision; record the new manifest checksum before comparing runs.",
            "",
            "```bash",
            "# 1. Run local unit tests (scoring, GUI coordinate parsing, SSE metrics, SVG geometry, Mermaid gate)",
            "PYTHONPATH=src python3 -m unittest discover -s tests -v",
            "",
            "# 2. Upload the identical frozen archive and source package to each allocated Colab node",
            "tar -czf /tmp/mm-colab-src.tar.gz src",
            "colab upload -s l4 eval_bundle.tar.gz /content/eval_bundle.tar.gz",
            "colab upload -s l4 /tmp/mm-colab-src.tar.gz /content/src_pkg.tar.gz",
            "colab exec -s l4 -f scripts/unpack_remote.py",
            "",
            "# 3. Provision inference engine and execute one --worker assignment per node",
            "colab exec -s l4 -f scripts/setup_sglang_venv.py --timeout 0",
            "PYTHONPATH=src python3 scripts/run_multiscale_experiments.py --worker l4=qwen3_vl_4b_sglang_bf16",
            "# For Gemma 4 E4B on T4 with vLLM 0.34.0, also apply the SM75 attention patch",
            "colab exec -s t4 -f scripts/setup_vllm_node.py --timeout 0",
            "colab exec -s t4 -f scripts/setup_gemma4_t4_attention.py",
            "# Release all Colab sessions once artifacts are downloaded and verify cleanup",
            "colab stop --all",
            "colab sessions",
            "```",
            "",
        ]
    )

    report_path = repo_root / "REPORT.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    if not write_readme:
        return report_path

    # Also generate repository README.md summarizing results & linking to REPORT.md + Notebook
    readme_heading = f"# Multi-Scale Multimodal Colab Benchmark ({scope})" if scope else "# Multimodal Colab Benchmark"
    readme_intro = (
        f"Empirical multi-scale benchmark of open-source multimodal models on Google Colab using {engine_summary}, "
        "comparing serving throughput/latency and 6-dimension multimodal capabilities. "
        "See the full [Scientific Report](./REPORT.md) for methodology, confidence intervals, and ablations."
    )
    readme_lines: list[str] = [
        readme_heading,
        "",
        "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/forrestIsRunning/multimodal-slm-colab-bench/blob/main/notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb)",
        "[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)",
        "",
        readme_intro,
        "",
        "## Highlights",
        "",
        f"- **Live Colab Coverage**: {gpu_summary} ({len(records)} end-to-end runs). Raw summaries and per-item logs are stored in [`results/`](./results/).",
        "- **Track A — Serving Acceleration Ablations**: Unified SSE streaming measurements of `TTFT (P50/P95/P99)`, `TPOT`, `c=1..16` concurrency scaling, **`SGLang` vs. `vLLM` engine comparisons**, **`BF16` vs. `FP8` vs. `AWQ/GPTQ INT4` quantization**, **`384p/768p/1280p` resolution budgeting**, and **multi-turn prefix caching (`RadixAttention` / `APC`)**.",
        f"- **Track B — Unified 6-Dimension Evaluation ({n_items} frozen items + 95% Bootstrap CI)**:",
        "  1. `MMMU` (College-level STEM & humanities diagrams)",
        "  2. `MathVista` (Visual mathematical reasoning)",
        "  3. `OCRBench` (Dense OCR, document KIE & charts)",
        "  4. **`ScreenSpot` (GUI Screen Element Grounding — Mandatory Agent Metric: Icon vs. Text Point-in-BBox + Center L2 Error)**",
        "  5. **`TaskMeAnything-VideoQA` (Multi-frame temporal video understanding — Mandatory Video Metric)**",
        "  6. **`MMAU + VoiceBench` (Native end-to-end audio understanding vs. `Whisper-tiny + VLM` cascade — Mandatory Audio Metric)**",
        "",
        "## Leaderboard Overview",
        "",
        *coverage_notes,
        "",
        "![Pareto Frontier](./assets/pareto_frontier.svg)",
        "",
        "| Model & Engine Config | GPU | Peak Throughput (tok/s) | c=1 TTFT P50 (ms) | GUI Grounding | Video Temporal | Native Audio | **5-Dim Vision+Video+GUI Avg** | **6-Dim Full Omni Avg** |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in records:
        cfg = r.get("run_config", {})
        lbl = cfg.get("display_name") or r["run_id"]
        hw_short = r.get("hardware", {}).get("gpu_name", "").replace("NVIDIA ", "").replace("Tesla ", "")
        tput, best_c = _peak_throughput(r)
        c1_ttft = _format_metric(_get_stage(r, "concurrency_c1"), "ttft_p50_ms")
        cap = r.get("capability_evaluation") or {}
        dims = cap.get("dimensions") or {}
        gui_s = f"{dims.get('gui_grounding', {}).get('score_pct', 0):.1f}%"
        vid_s = f"{dims.get('video_understanding', {}).get('score_pct', 0):.1f}%"
        aud_s = (
            f"{dims.get('audio_multimodal', {}).get('score_pct', 0):.1f}%"
            if _has_native_audio(r)
            else "0.0% *(N/A)*"
        )
        readme_lines.append(
            f"| **{lbl}** | {hw_short} | `{tput:.1f}` (c={best_c}) | `{c1_ttft}` | "
            f"{gui_s} | {vid_s} | {aud_s} | "
            f"**{cap.get('macro_avg_5dim_vision_video_gui', 0):.2f}%** | "
            f"**{_effective_omni6_score(r):.2f}%** |"
        )

    readme_lines.extend(
        [
            "",
            "![6-Dim Capability](./assets/capability_6dim_grouped.svg)",
            "",
            "![Concurrency Scaling](./assets/concurrency_scaling.svg)",
            "",
            "![Ablation Speedup](./assets/ablation_speedup.svg)",
            "",
            *GPU_HARDWARE_GUIDE.splitlines(),
            "",
            "## Repository Structure",
            "",
            "- [`REPORT.md`](./REPORT.md): Complete scientific benchmark report (methodology, serving/capability tables, 95% CIs, and engineering recommendations)",
            "- [`src/mm_colab_bench/`](./src/mm_colab_bench/): Core evaluation framework (`datasets.py`, `perf_bench.py`, `evaluator.py`, `scoring.py`, `runner.py`, `orchestrator.py`, `report_gen.py`)",
            "- [`scripts/`](./scripts/): Multi-node Colab orchestrators and remote node setup/batch scripts",
            "- [`notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb`](./notebooks/Colab_Multimodal_SLM_Unified_Bench.ipynb): Standalone Colab reproduction notebook",
            "- [`results/`](./results/): Measured `<run_id>.json` summaries and `<run_id>_items.jsonl` per-item outputs",
            "- [`tests/`](./tests/): Unit tests for scoring, GUI coordinate parsing, SSE metrics, SVG geometry, and report generation",
            "",
            "## Quick Reproduction",
            "",
            "```bash",
            "pip install -e .",
            "PYTHONPATH=src python3 -m unittest discover -s tests -v",
            "```",
            "",
        ]
    )

    (repo_root / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    return report_path
