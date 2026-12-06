"""Unit tests for SVG chart & scientific report generation + Mermaid gate compliance."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from mm_colab_bench.report_gen import _boxes_overlap, _effective_omni6_score, _is_valid_stage, generate_scientific_report


class TestReportGeneration(unittest.TestCase):
    def test_generate_report_and_svg_assets_and_mermaid_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res_dir = root / "results"
            res_dir.mkdir(parents=True, exist_ok=True)

            sample_rec = {
                "run_id": "sample_qwen_l4",
                "run_config": {
                    "display_name": "Qwen3-VL-8B (vLLM FP8)",
                    "family": "Qwen",
                    "model_id": "Qwen/Qwen3-VL-8B-Instruct-FP8",
                    "arch_paradigm": "Dense Early-Fusion",
                    "total_params_b": 8.77,
                    "active_params_b": 8.77,
                    "engine": "vllm",
                    "precision_label": "FP8",
                },
                "hardware": {"gpu_name": "NVIDIA L4", "vram_total_mib": 23034.0},
                "cold_start_seconds": 42.3,
                "vram_ready_mib": 11200.0,
                "vram_peak_mib": 19800.0,
                "serving_performance": {
                    "stages": [
                        {"stage": "concurrency_c1", "concurrency": 1, "num_ok": 8, "output_tok_per_s": 55.2, "req_per_s": 0.62, "ttft_p50_ms": 180.0, "ttft_p95_ms": 210.0, "tpot_p50_ms": 17.5},
                        {"stage": "concurrency_c4", "concurrency": 4, "num_ok": 8, "output_tok_per_s": 165.4, "req_per_s": 1.85, "ttft_p50_ms": 290.0, "ttft_p95_ms": 340.0, "tpot_p50_ms": 21.0},
                        {"stage": "resolution_384p", "concurrency": 4, "num_ok": 8, "ttft_p50_ms": 140.0},
                        {"stage": "resolution_768p", "concurrency": 4, "num_ok": 8, "ttft_p50_ms": 280.0},
                        {"stage": "resolution_1280p", "concurrency": 4, "num_ok": 8, "ttft_p50_ms": 590.0},
                        {"stage": "prefix_cache_cold_turn1", "concurrency": 1, "num_ok": 3, "ttft_p50_ms": 310.0},
                        {"stage": "prefix_cache_warm_turns2_4", "concurrency": 1, "num_ok": 9, "ttft_p50_ms": 95.0},
                    ]
                },
                "capability_evaluation": {
                    "native_audio_supported": False,
                    "macro_avg_5dim_vision_video_gui": 72.0,
                    "macro_avg_6dim_full_omni": 60.0,
                    "dimensions": {
                        "mmmu_stem": {"score_pct": 64.0, "ci95_low": 48.0, "ci95_high": 80.0},
                        "math_vista": {"score_pct": 68.0, "ci95_low": 52.0, "ci95_high": 84.0},
                        "ocr_chart": {"score_pct": 88.0, "ci95_low": 76.0, "ci95_high": 96.0},
                        "gui_grounding": {"score_pct": 76.0, "ci95_low": 60.0, "ci95_high": 88.0, "text_acc_pct": 84.0, "icon_acc_pct": 68.0, "mean_center_l2_error": 0.042, "avg_completion_tokens": 18.2},
                        "video_understanding": {"score_pct": 64.0, "ci95_low": 48.0, "ci95_high": 80.0},
                        "audio_multimodal": {"score_pct": 0.0, "ci95_low": 0.0, "ci95_high": 0.0},
                        "audio_asr_cascade": {"score_pct": 52.0, "ci95_low": 36.0, "ci95_high": 68.0},
                    },
                },
            }
            (res_dir / "sample_qwen_l4.json").write_text(json.dumps(sample_rec), encoding="utf-8")

            rpt = generate_scientific_report(res_dir, root)
            self.assertTrue(rpt.exists())
            self.assertTrue((root / "README.md").exists())
            self.assertTrue((root / "assets" / "pareto_frontier.svg").exists())
            self.assertTrue((root / "assets" / "capability_6dim_grouped.svg").exists())
            self.assertTrue((root / "assets" / "concurrency_scaling.svg").exists())
            self.assertTrue((root / "assets" / "ablation_speedup.svg").exists())

            # Mechanical Mermaid gate check on both REPORT.md and README.md
            for md_file in (rpt, root / "README.md"):
                chk = subprocess.run(
                    ["python3", "/Users/xiaoxia/.gemini/config/scripts/check_mermaid.py", str(md_file)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(chk.returncode, 0, msg=f"Mermaid check failed on {md_file}:\n{chk.stdout}\n{chk.stderr}")

    def test_edge_case_guards_overflow_and_silent_audio_drop(self) -> None:
        # 1. Context overflow stage (0 prompt tokens & 1 output token) must be rejected
        bad_stage = {"stage": "resolution_1280p", "num_ok": 8, "avg_prompt_tokens": 0.0, "avg_Output_tokens": 1.0}
        good_stage = {"stage": "resolution_768p", "num_ok": 8, "avg_prompt_tokens": 820.0, "avg_Output_tokens": 96.0}
        self.assertFalse(_is_valid_stage(bad_stage))
        self.assertTrue(_is_valid_stage(good_stage))

        # 2. Vision-only model where server silently returned HTTP 200 on input_audio must score 0% native audio
        sgl_rec = {
            "run_config": {"supports_native_audio": False},
            "capability_evaluation": {
                "native_audio_supported": True,
                "dimensions": {
                    "mmmu_stem": {"score_pct": 60.0},
                    "math_vista": {"score_pct": 60.0},
                    "ocr_chart": {"score_pct": 90.0},
                    "gui_grounding": {"score_pct": 90.0},
                    "video_understanding": {"score_pct": 60.0},
                    "audio_multimodal": {"score_pct": 24.0},
                },
            },
        }
        self.assertEqual(_effective_omni6_score(sgl_rec), 60.0)

    def test_real_9model_svg_geometry_no_truncation_overflow_or_overlap(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        real_results = repo_root / "results"
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            generate_scientific_report(real_results, out_root)

            for svg_name in (
                "pareto_frontier.svg",
                "capability_6dim_grouped.svg",
                "concurrency_scaling.svg",
                "ablation_speedup.svg",
            ):
                svg_path = out_root / "assets" / svg_name
                tree = ET.parse(svg_path)
                root = tree.getroot()
                vb = [float(x) for x in root.attrib["viewBox"].split()]
                vb_w, vb_h = vb[2], vb[3]

                text_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
                for elem in root.iter():
                    if not elem.tag.endswith("text"):
                        continue
                    txt = "".join(elem.itertext())
                    # Assert zero mid-word chopped parentheses (e.g. "(vLLM AWQ-I")
                    self.assertEqual(
                        txt.count("("),
                        txt.count(")"),
                        msg=f"Unbalanced/truncated parentheses in {svg_name}: {txt!r}",
                    )
                    if "transform" in elem.attrib:
                        continue
                    x = float(elem.attrib["x"])
                    y = float(elem.attrib["y"])
                    fs = float(elem.attrib.get("font-size", "11"))
                    anchor = elem.attrib.get("text-anchor", "start")
                    est_w = len(txt) * fs * 0.54
                    if anchor == "middle":
                        x0, x1 = x - est_w / 2.0, x + est_w / 2.0
                    elif anchor == "end":
                        x0, x1 = x - est_w, x
                    else:
                        x0, x1 = x, x + est_w
                    y0, y1 = y - fs * 0.9, y + fs * 0.25
                    self.assertGreaterEqual(x0, -2.0, msg=f"Left overflow in {svg_name}: {txt!r} x0={x0}")
                    self.assertLessEqual(x1, vb_w + 4.0, msg=f"Right overflow in {svg_name}: {txt!r} x1={x1} > {vb_w}")
                    self.assertGreaterEqual(y0, 0.0, msg=f"Top overflow in {svg_name}: {txt!r} y0={y0}")
                    self.assertLessEqual(y1, vb_h + 2.0, msg=f"Bottom overflow in {svg_name}: {txt!r} y1={y1} > {vb_h}")
                    if svg_name in ("pareto_frontier.svg", "ablation_speedup.svg"):
                        text_boxes.append((txt, (x0, y0, x1, y1)))

                if svg_name in ("pareto_frontier.svg", "ablation_speedup.svg"):
                    for i in range(len(text_boxes)):
                        for j in range(i + 1, len(text_boxes)):
                            t1, b1 = text_boxes[i]
                            t2, b2 = text_boxes[j]
                            self.assertFalse(
                                _boxes_overlap(b1, b2, pad=0.5),
                                msg=f"Overlapping SVG text in {svg_name}: {t1!r} {b1} vs {t2!r} {b2}",
                            )


if __name__ == "__main__":
    unittest.main()
