"""Unit tests for SVG chart & scientific report generation + Mermaid gate compliance."""

from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from mm_colab_bench.report_gen import (
    PALETTE,
    _effective_omni6_score,
    _is_valid_stage,
    generate_scientific_report,
)


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] + 0.5 < b[0] or b[2] + 0.5 < a[0] or a[3] + 0.5 < b[1] or b[3] + 0.5 < a[1])



class TestReportGeneration(unittest.TestCase):
    def _check_mermaid(self, *markdown_files: Path) -> None:
        checker = Path.home() / ".gemini/config/scripts/check_mermaid.py"
        if not checker.is_file():
            return
        checked = subprocess.run([sys.executable, checker, *markdown_files], capture_output=True, text=True)
        self.assertEqual(checked.returncode, 0, msg=checked.stdout + checked.stderr)

    def test_repository_entry_point_regenerates_v2_report_and_readme(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ("results", "results_v2", "src"):
                shutil.copytree(repo_root / directory, root / directory)
            scripts = root / "scripts"
            scripts.mkdir()
            for name in ("generate_report.py", "generate_v2_report.py", "v2_charts.py"):
                shutil.copyfile(repo_root / "scripts" / name, scripts / name)

            generated = subprocess.run(
                [sys.executable, "scripts/generate_report.py"], cwd=root, capture_output=True, text=True,
            )
            self.assertEqual(generated.returncode, 0, msg=generated.stderr)
            self.assertEqual(sorted(path.name for path in root.glob("REPORT*.md")), ["REPORT.md"])

            assets = ("v2_pareto_frontier.svg", "v2_v1_uplift.svg", "v2_throughput_ablation.svg")
            for name in ("REPORT.md", "README.md", *(f"assets/{asset}" for asset in assets)):
                self.assertTrue(
                    (root / name).read_bytes() == (repo_root / name).read_bytes(),
                    msg=f"{name} differs from the generated V2 artifact",
                )

            report = (root / "REPORT.md").read_text(encoding="utf-8")
            readme = (root / "README.md").read_text(encoding="utf-8")
            self.assertEqual(len(re.findall(r"^\| \d+ \|", report, re.MULTILINE)), 13)
            self.assertEqual(len(re.findall(r"^\| \d+ \|", readme, re.MULTILINE)), 13)
            self.assertIn("`length_truncated_count`", report)
            self.assertIn("95% CI", report)
            self.assertIn("```mermaid", report)
            self.assertEqual(len(re.findall(r"^\| [^|]+ \| \[`[^`]+`\]\(\./results/", report, re.MULTILINE)), 13)
            ablations = report.split("## Table 3.", 1)[1].split("## Table 4.", 1)[0]
            self.assertEqual(len(re.findall(r"^\| \[[^\]]+\]\(\./results_v2/", ablations, re.MULTILINE)), 4)
            scaling = report.split("## Table 4.", 1)[1].split("## Reproduce", 1)[0]
            self.assertEqual(len(re.findall(r"^\| \[[^\]]+\]\(\./results_v2/", scaling, re.MULTILINE)), 17)
            self.assertIn("| 88.2 | 89.0 (c=16) |", readme)
            self.assertIn("Quick VRAM Sizing Formula", readme)
            for asset in assets:
                self.assertIn(f"(./assets/{asset})", report)
                self.assertIn(f"(./assets/{asset})", readme)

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

            self._check_mermaid(rpt, root / "README.md")
            readme_txt = (root / "README.md").read_text(encoding="utf-8")
            self.assertIn("Colab GPU Hardware Profiles & Model Capacity Guide", readme_txt)
            self.assertIn("NVIDIA L4", readme_txt)
            self.assertIn("3,350", readme_txt)

            standalone_root = root / "standalone"
            standalone = generate_scientific_report(res_dir, standalone_root, write_readme=False)
            self.assertEqual(standalone.read_bytes(), rpt.read_bytes())
            self.assertFalse((standalone_root / "README.md").exists())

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

    def test_real_svg_geometry(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        real_results = repo_root / "results"
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            generate_scientific_report(real_results, out_root)
            self._assert_chart_geometry(out_root)

    def test_eighteen_run_svg_geometry_and_scope(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        sample_payload = (repo_root / "results" / "qwen3_vl_8b_vllm_fp8.json").read_text(encoding="utf-8")
        base = json.loads(sample_payload)
        names = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = root / "results"
            res.mkdir()
            for i in range(18):
                record = copy.deepcopy(base)
                label = f"Multimodal Model {i:02d} (Matched Engine and Model Precision · Colab GPU)"
                record["run_id"] = f"cluster_{i:02d}"
                record["run_config"]["display_name"] = label
                record["run_config"]["total_params_b"] = [4.0, 10.0, 30.0][i % 3]
                record["hardware"]["gpu_name"] = ["NVIDIA L4", "NVIDIA A100-SXM4-80GB", "NVIDIA H100 80GB HBM3"][i % 3]
                record["capability_evaluation"]["macro_avg_5dim_vision_video_gui"] = 100.0
                for dimension in record["capability_evaluation"]["dimensions"].values():
                    dimension["score_pct"] = 100.0
                (res / f"cluster_{i:02d}.json").write_text(json.dumps(record), encoding="utf-8")
                names.append(label)
            report = generate_scientific_report(res, root)
            self.assertEqual(len(set(PALETTE)), len(PALETTE))
            self.assertGreaterEqual(len(PALETTE), len(names))
            self._assert_chart_geometry(root, names)
            for file in (report, root / "README.md"):
                content = file.read_text(encoding="utf-8")
                for tier in ("<7B", "7B–21B", "24B–35B"):
                    self.assertIn(tier, content.splitlines()[0])
                self.assertIn("6 × `NVIDIA A100-SXM4-80GB`", content)
                self.assertIn("6 × `NVIDIA H100 80GB HBM3`", content)

    def _assert_chart_geometry(self, out_root: Path, names: list[str] | None = None) -> None:
        for svg_name in (
            "pareto_frontier.svg",
            "capability_6dim_grouped.svg",
            "concurrency_scaling.svg",
            "ablation_speedup.svg",
        ):
            root = ET.parse(out_root / "assets" / svg_name).getroot()
            _, _, width, height = map(float, root.attrib["viewBox"].split())
            text_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
            for elem in root.iter():
                if elem.tag.endswith("rect") and "%" not in elem.attrib["width"]:
                    x, y, w, h = (float(elem.attrib[v]) for v in ("x", "y", "width", "height"))
                    self.assertGreaterEqual(x, 0, svg_name)
                    self.assertGreaterEqual(y, 0, svg_name)
                    self.assertLessEqual(x + w, width, svg_name)
                    self.assertLessEqual(y + h, height, svg_name)
                if not elem.tag.endswith("text"):
                    continue
                txt = "".join(elem.itertext())
                self.assertEqual(txt.count("("), txt.count(")"), msg=f"Truncation in {svg_name}: {txt!r}")
                x = float(elem.attrib["x"])
                y = float(elem.attrib["y"])
                fs = float(elem.attrib.get("font-size", "11"))
                anchor = elem.attrib.get("text-anchor", "start")
                est_w = len(txt) * fs * 0.54
                x0 = x - {"start": 0.0, "middle": est_w / 2.0, "end": est_w}[anchor]
                x1 = x0 + est_w
                y0, y1 = y - fs * 0.9, y + fs * 0.25
                if elem.attrib.get("transform", "").startswith("rotate(-90 "):
                    x0, y0, x1, y1 = x + y0 - y, y - x1 + x, x + y1 - y, y - x0 + x
                self.assertGreaterEqual(x0, 0.0, msg=f"Left overflow in {svg_name}: {txt!r}")
                self.assertLessEqual(x1, width, msg=f"Right overflow in {svg_name}: {txt!r}")
                self.assertGreaterEqual(y0, 0.0, msg=f"Top overflow in {svg_name}: {txt!r}")
                self.assertLessEqual(y1, height, msg=f"Bottom overflow in {svg_name}: {txt!r}")
                text_boxes.append((txt, (x0, y0, x1, y1)))

            for i, (t1, b1) in enumerate(text_boxes):
                for t2, b2 in text_boxes[i + 1:]:
                    self.assertFalse(
                        _boxes_overlap(b1, b2),
                        msg=f"Overlapping SVG text in {svg_name}: {t1!r} {b1} and {t2!r} {b2}",
                    )
            if names:
                chart_texts = [txt for txt, _ in text_boxes]
                for name in names:
                    if svg_name == "pareto_frontier.svg":
                        self.assertEqual(sum(txt.startswith(f"{name} (") for txt in chart_texts), 1)
                    else:
                        self.assertEqual(chart_texts.count(name), 1)

    def test_qwen4_dynamic_narrative_and_mermaid_gate(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        real_results = repo_root / "results"
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            res_copy = out_root / "results"
            res_copy.mkdir(parents=True, exist_ok=True)
            for jf in real_results.glob("*.json"):
                (res_copy / jf.name).write_text(jf.read_text(encoding="utf-8"), encoding="utf-8")

            synthetic_q4 = {
                "run_id": "qwen4_35b_a3b_vllm_w4a16",
                "run_config": {
                    "display_name": "Qwen4-35B-A3B (vLLM W4A16 · L4)",
                    "family": "Qwen",
                    "model_id": "JRamirez-UAB/Qwen4-35B-A3B-GPTQ-W4A16-g64-MTP-32-48GB",
                    "arch_paradigm": "Hybrid GDN+QSA MoE + 20B Disk-Engram",
                    "total_params_b": 35.0,
                    "active_params_b": 3.0,
                    "engine": "vllm",
                    "precision_label": "W4A16-GPTQ",
                    "supports_native_audio": False,
                },
                "hardware": {"gpu_name": "NVIDIA L4", "vram_total_mib": 23034.0},
                "cold_start_seconds": 310.0,
                "vram_ready_mib": 19500.0,
                "vram_peak_mib": 21200.0,
                "serving_performance": {
                    "stages": [
                        {"stage": "concurrency_c1", "concurrency": 1, "num_ok": 8, "avg_prompt_tokens": 800.0, "avg_output_tokens": 96.0, "output_tok_per_s": 48.0, "req_per_s": 0.50, "ttft_p50_ms": 280.0, "ttft_p95_ms": 310.0, "tpot_p50_ms": 18.0},
                        {"stage": "concurrency_c16", "concurrency": 16, "num_ok": 16, "avg_prompt_tokens": 800.0, "avg_output_tokens": 96.0, "output_tok_per_s": 215.0, "req_per_s": 2.24, "ttft_p50_ms": 590.0, "ttft_p95_ms": 640.0, "tpot_p50_ms": 62.0},
                        {"stage": "resolution_384p", "concurrency": 4, "num_ok": 8, "avg_prompt_tokens": 300.0, "avg_output_tokens": 96.0, "ttft_p50_ms": 290.0},
                        {"stage": "resolution_768p", "concurrency": 4, "num_ok": 8, "avg_prompt_tokens": 800.0, "avg_output_tokens": 96.0, "ttft_p50_ms": 840.0},
                        {"stage": "resolution_1280p", "concurrency": 4, "num_ok": 8, "avg_prompt_tokens": 1800.0, "avg_output_tokens": 96.0, "ttft_p50_ms": 1920.0},
                        {"stage": "prefix_cache_cold_turn1", "concurrency": 1, "num_ok": 3, "avg_prompt_tokens": 1100.0, "avg_output_tokens": 96.0, "ttft_p50_ms": 480.0},
                        {"stage": "prefix_cache_warm_turns2_4", "concurrency": 1, "num_ok": 9, "avg_prompt_tokens": 1200.0, "avg_output_tokens": 96.0, "ttft_p50_ms": 110.0},
                    ]
                },
                "capability_evaluation": {
                    "native_audio_supported": False,
                    "macro_avg_5dim_vision_video_gui": 76.8,
                    "macro_avg_6dim_full_omni": 64.0,
                    "dimensions": {
                        "mmmu_stem": {"n": 24, "score_pct": 64.0, "ci95_low": 44.0, "ci95_high": 84.0},
                        "math_vista": {"n": 25, "score_pct": 80.0, "ci95_low": 64.0, "ci95_high": 92.0},
                        "ocr_chart": {"n": 25, "score_pct": 92.0, "ci95_low": 80.0, "ci95_high": 100.0},
                        "gui_grounding": {"n": 25, "score_pct": 92.0, "ci95_low": 80.0, "ci95_high": 100.0, "text_acc_pct": 91.7, "icon_acc_pct": 92.3, "mean_center_l2_error": 0.032, "avg_completion_tokens": 42.0},
                        "video_understanding": {"n": 25, "score_pct": 56.0, "ci95_low": 36.0, "ci95_high": 76.0},
                        "audio_multimodal": {"n": 25, "score_pct": 0.0, "ci95_low": 0.0, "ci95_high": 0.0},
                        "audio_asr_cascade": {"n": 25, "score_pct": 76.0, "ci95_low": 60.0, "ci95_high": 92.0},
                    },
                },
            }
            (res_copy / "qwen4_35b_a3b_vllm_w4a16.json").write_text(json.dumps(synthetic_q4), encoding="utf-8")

            rpt = generate_scientific_report(res_copy, out_root)
            rpt_txt = rpt.read_text(encoding="utf-8")
            self.assertIn("Qwen4-35B-A3B", rpt_txt)
            self.assertIn('q4bundle["149-Item Bundle"]', rpt_txt)
            self.assertIn('q4["Qwen4 L4 Node"]', rpt_txt)
            self.assertIn("149-item bundle revision", rpt_txt)
            self.assertIn("25 same-named media files differ", rpt_txt)
            self.assertIn("† Different capability bundle revision", (out_root / "assets" / "pareto_frontier.svg").read_text(encoding="utf-8"))
            self._check_mermaid(rpt)

    def test_markdown_latex_math_and_links_hygiene(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        self.assertEqual(sorted(path.name for path in repo_root.glob("REPORT*.md")), ["REPORT.md"])
        for md_name in ("README.md", "REPORT.md"):
            md_path = repo_root / md_name
            in_fence = False
            for line_no, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), 1):
                if line.strip().startswith("```"):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                no_code = re.sub(r"`[^`]*`", "", line)
                self.assertEqual(
                    no_code.count("$") % 2,
                    0,
                    msg=f"{md_name}:{line_no} has unbalanced '$': {line}",
                )
                for expr in re.findall(r"\$([^$]+)\$", no_code):
                    self.assertIsNone(
                        re.search(r"(?<!\\)&", expr),
                        msg=f"{md_name}:{line_no} contains unescaped '&' inside LaTeX math: {expr}",
                    )
                for link in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", line):
                    if not link.startswith(("http://", "https://", "#")):
                        rel = link.split("#")[0]
                        self.assertTrue(
                            (repo_root / rel).exists(),
                            msg=f"{md_name}:{line_no} has broken relative path: {link}",
                        )


if __name__ == "__main__":
    unittest.main()
