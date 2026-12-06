"""Unit tests for scoring, CoT stripping, GUI grounding coordinate conventions,
Bootstrap CIs, and SSE streaming latency metrics.
"""

from __future__ import annotations

import unittest

from mm_colab_bench.perf_bench import parse_sse_line, percentile
from mm_colab_bench.scoring import (
    bootstrap_ci,
    evaluate_gui_grounding,
    extract_mcq_choice,
    parse_gui_point_normalized,
    score_math_or_mcq,
    score_ocr_flexible,
    split_reasoning_trace,
)


class TestScoringAndGrounding(unittest.TestCase):
    def test_split_reasoning_trace_variants(self) -> None:
        r1 = split_reasoning_trace("<think>\nLet me choose A or C...\nActually C is right.\n</think>\nAnswer: C")
        self.assertTrue(r1.has_thinking)
        self.assertFalse(r1.unclosed_thinking)
        self.assertEqual(r1.final_answer, "Answer: C")

        # Gemma 4 style <|think|>...<|end_of_thought|>
        r2 = split_reasoning_trace("<|think|>Step 1: check chart. Option A looks wrong.<|end_of_thought|>B")
        self.assertTrue(r2.has_thinking)
        self.assertEqual(r2.final_answer, "B")

        # Kimi-VL Thinking style ◁think▷...◁/think▷
        r3 = split_reasoning_trace("◁think▷Analyzing UI button at top right◁/think▷(850, 120)")
        self.assertTrue(r3.has_thinking)
        self.assertEqual(r3.final_answer, "(850, 120)")

        # Unclosed thinking (token limit truncation)
        r4 = split_reasoning_trace("<think>Still thinking without closing...")
        self.assertTrue(r4.has_thinking)
        self.assertTrue(r4.unclosed_thinking)

    def test_extract_mcq_ignores_distractor_letters_inside_cot(self) -> None:
        raw = (
            "<think>First check Option A, then Option B, maybe D? No, D fails boundary check.</think>\n"
            "Therefore, the correct answer is (C)."
        )
        self.assertEqual(extract_mcq_choice(raw, ("A", "B", "C", "D")), "C")
        self.assertEqual(extract_mcq_choice(r"Final step: \boxed{D}", ("A", "B", "C", "D")), "D")
        self.assertEqual(extract_mcq_choice('{"answer": "A"}', ("A", "B", "C", "D")), "A")
        self.assertIsNone(extract_mcq_choice("", ("A", "B", "C", "D")))

        # Explicit abstentions listing (A), (B), (C), or (D) must NOT hallucinate option "D"
        abstain_1 = (
            "Since no object moves across frames, none of the options are right.\n\n"
            "Answer: None of the options (A), (B), (C), or (D) is correct."
        )
        abstain_2 = "None of the options (A, B, C, D) describe rotation.\n\nAnswer: None of the above"
        self.assertIsNone(extract_mcq_choice(abstain_1, ("A", "B", "C", "D"), choice_texts=["dog", "cat", "car", "cup"]))
        self.assertIsNone(extract_mcq_choice(abstain_2, ("A", "B", "C", "D"), choice_texts=["dog", "cat", "car", "cup"]))

        # When an option genuinely IS "None of the other answers", map abstention phrase to that option
        self.assertEqual(
            extract_mcq_choice(
                "Answer: None of the other answers",
                ("A", "B", "C", "D", "E"),
                choice_texts=["List", "Tree", "Graph", "Heap", "None of the other answers"],
            ),
            "E",
        )

    def test_ocr_flexible_digit_boundary_and_cjk(self) -> None:
        # Short numeric "12" must NOT match "120"
        self.assertEqual(score_ocr_flexible("The value shown is 120.", ["12"]), 0.0)
        self.assertEqual(score_ocr_flexible("The value shown is 12.", ["12"]), 1.0)
        # CJK / whitespace normalization
        self.assertEqual(score_ocr_flexible("<think>OCR read</think> 北京市 海淀区", ["北京市海淀区"]), 1.0)

    def test_math_free_form_and_mcq(self) -> None:
        self.assertEqual(score_math_or_mcq("<think>calc</think> \\boxed{42.5}", "42.50"), 1.0)
        self.assertEqual(score_math_or_mcq("The result is -3.14 radians.", "-3.14"), 1.0)
        self.assertEqual(score_math_or_mcq("The result is 99.", "42"), 0.0)
        self.assertEqual(
            score_math_or_mcq("B", "24 cm", choices=["12 cm", "24 cm", "36 cm", "48 cm"], answer_choice_letter="B"),
            1.0,
        )

    def test_gui_grounding_coordinate_scales(self) -> None:
        gt_bbox = [0.80, 0.05, 0.92, 0.14]  # Top-right button

        # 1. Normalized [0, 1] floats
        res_norm = evaluate_gui_grounding("(0.86, 0.09)", gt_bbox, 1920, 1080)
        self.assertTrue(res_norm.hit)
        self.assertEqual(res_norm.coord_scale_detected, "norm_0_1")

        # 2. [0, 1000] integer grid (Qwen3-VL / Qwen3.5 / Gemma-4)
        res_1000 = evaluate_gui_grounding('{"point_2d": [860, 95]}', gt_bbox, 1920, 1080)
        self.assertTrue(res_1000.hit)
        self.assertEqual(res_1000.coord_scale_detected, "grid_1000")

        # 3. 4-tuple bbox on [0, 1000] grid
        res_box = evaluate_gui_grounding("<think>find close icon</think>[810, 60, 900, 120]", gt_bbox, 1920, 1080)
        self.assertTrue(res_box.hit)
        self.assertEqual(res_box.coord_scale_detected, "grid_1000")

        # 4. Raw pixel coordinates > 1000
        res_px = evaluate_gui_grounding("(1650, 100)", gt_bbox, 1920, 1080)
        self.assertTrue(res_px.hit)
        self.assertEqual(res_px.coord_scale_detected, "pixel")

        # 5. Miss & unparseable edge cases
        res_miss = evaluate_gui_grounding("[100, 900]", gt_bbox, 1920, 1080)
        self.assertFalse(res_miss.hit)
        res_bad = evaluate_gui_grounding("I cannot find that element.", gt_bbox, 1920, 1080)
        self.assertFalse(res_bad.hit)
        self.assertIsNone(res_bad.pred_xy_norm)

        # 6. Exact origin edge case (0.0, 0.0)
        pt0, sc0 = parse_gui_point_normalized("(0.0, 0.0)", 1280, 720)
        self.assertEqual(pt0, (0.0, 0.0))
        self.assertEqual(sc0, "norm_0_1")

        # 7. Space-separated coordinate arrays & XML grounding tags (MiniCPM-V / Qwen-VL native formats)
        res_sp2 = evaluate_gui_grounding('{"point_2d": [860 95]}', gt_bbox, 1920, 1080)
        self.assertTrue(res_sp2.hit)
        self.assertEqual(res_sp2.coord_scale_detected, "grid_1000")

        res_sp4 = evaluate_gui_grounding('{"point_2d": [810 60 900 120]}', gt_bbox, 1920, 1080)
        self.assertTrue(res_sp4.hit)
        self.assertEqual(res_sp4.coord_scale_detected, "grid_1000")

        res_xml = evaluate_gui_grounding("<box>810 60 900 120</box>", gt_bbox, 1920, 1080)
        self.assertTrue(res_xml.hit)
        self.assertEqual(res_xml.coord_scale_detected, "grid_1000")

    def test_bootstrap_ci_and_sse(self) -> None:
        mean, lo, hi = bootstrap_ci([1.0, 0.0, 1.0, 1.0, 0.0, 1.0], n_boot=500, seed=7)
        self.assertAlmostEqual(mean, 4.0 / 6.0)
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)
        self.assertEqual(bootstrap_ci([]), (0.0, 0.0, 0.0))

        self.assertIsNone(parse_sse_line("data: [DONE]"))
        self.assertEqual(parse_sse_line('data: {"choices":[{"delta":{"content":"Hi"}}]}'), {"choices": [{"delta": {"content": "Hi"}}]})
        self.assertAlmostEqual(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50), 30.0)


if __name__ == "__main__":
    unittest.main()
