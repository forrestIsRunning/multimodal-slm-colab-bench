"""Scientific scoring, reasoning-trace stripping, GUI grounding coordinate parsing,
and Bootstrap 95% Confidence Interval estimation for unified multimodal evaluation.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


THINK_PATTERNS = [
    re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|think\|>.*?<\|/think\|>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|thought\|>.*?<\|/thought\|>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|think\|>.*?<\|end_of_thought\|>", re.DOTALL | re.IGNORECASE),
    re.compile(r"◁think▷.*?◁/think▷", re.DOTALL),
]

UNCLOSED_THINK_PATTERNS = [
    re.compile(r"^(?:<think>|<\|think\|>|<\|thought\|>|◁think▷)", re.IGNORECASE),
]


@dataclass(frozen=True)
class ParsedResponse:
    raw_text: str
    final_answer: str
    thinking_text: str
    has_thinking: bool
    unclosed_thinking: bool


def split_reasoning_trace(text: str | None) -> ParsedResponse:
    """Separate `<think>` / `<|think|>` / `◁think▷` CoT blocks from final answer."""
    if not text:
        return ParsedResponse("", "", "", False, False)

    raw = text.strip()
    thoughts: list[str] = []
    cleaned = raw

    for pat in THINK_PATTERNS:
        matches = pat.findall(cleaned)
        if matches:
            thoughts.extend(matches)
            cleaned = pat.sub("", cleaned)

    cleaned = cleaned.strip()
    if thoughts:
        return ParsedResponse(
            raw_text=raw,
            final_answer=cleaned,
            thinking_text="\n".join(thoughts),
            has_thinking=True,
            unclosed_thinking=False,
        )

    # Handle truncated max_tokens responses where `<think>` opened without closing tag
    for upat in UNCLOSED_THINK_PATTERNS:
        if upat.search(raw):
            return ParsedResponse(
                raw_text=raw,
                final_answer=raw,
                thinking_text=raw,
                has_thinking=True,
                unclosed_thinking=True,
            )

    return ParsedResponse(
        raw_text=raw,
        final_answer=cleaned,
        thinking_text="",
        has_thinking=False,
        unclosed_thinking=False,
    )


def extract_mcq_choice(
    text: str,
    valid_choices: Sequence[str] = ("A", "B", "C", "D", "E"),
    choice_texts: Sequence[str] | None = None,
) -> str | None:
    """Extract canonical multiple-choice option letter from model output."""
    parsed = split_reasoning_trace(text)
    candidate = parsed.final_answer or parsed.raw_text
    if not candidate:
        return None

    valid_upper = {c.upper() for c in valid_choices}
    valid_cls = "".join(sorted(valid_upper))

    # 1. Explicit JSON {"answer": "B"} or boxed \boxed{B}
    boxed = re.findall(rf"\\boxed\{{\s*([{valid_cls}])\s*\}}", candidate, flags=re.IGNORECASE)
    if boxed:
        return boxed[-1].upper()

    json_match = re.findall(
        rf'"(?:answer|choice|option)"\s*:\s*"([{valid_cls}])"',
        candidate,
        flags=re.IGNORECASE,
    )
    if json_match:
        return json_match[-1].upper()

    # 2. Explicit abstention guard: e.g. "Answer: None of the options (A), (B), (C), or (D) are correct"
    #    or "Answer: None of the above" when no option actually means "None of the above/other".
    abstention_match = re.search(
        r"(?:final\s+answer|answer|答案)\s*(?:is|:|：)\s*"
        r"(?:none\s+of\s+the\s+(?:above|options|choices|given|other)|"
        r"neither\b|cannot\s+be\s+determined|insufficient\s+information)",
        candidate,
        flags=re.IGNORECASE,
    )
    if abstention_match:
        if choice_texts:
            for idx, ctext in enumerate(choice_texts):
                cnorm = str(ctext).strip().lower()
                if "none of the" in cnorm:
                    letter = chr(ord("A") + idx)
                    if letter in valid_upper:
                        return letter
        return None

    # 3. Explicit Answer: X / Option X at end or standalone
    explicit = re.findall(
        rf"(?:final\s+answer|answer|choice|option|答案|选项)\s*(?:is|:|：)?\s*\(?([{valid_cls}])\)?(?:\b|$)",
        candidate,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].upper()

    # 4. Single letter response or leading "(B) ..."
    stripped = candidate.strip()
    if len(stripped) == 1 and stripped.upper() in valid_upper:
        return stripped.upper()

    lead = re.match(rf"^\(?([{valid_cls}])\)?(?:[\.\)\s,:：]|$)", stripped)
    if lead:
        return lead.group(1).upper()

    # 5. Fallback: standalone capital option letter token (after stripping enumerated option lists like "(A, B, C, D)")
    cleaned_fallback = re.sub(
        r"\(?[A-E]\)?(?:\s*,\s*\(?[A-E]\)?)+\s*(?:,?\s*(?:or|and)\s*\(?[A-E]\)?)?",
        " ",
        stripped,
    )
    standalone = re.findall(rf"\b([{valid_cls}])\b", cleaned_fallback)
    if standalone:
        return standalone[-1].upper()

    return None


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,;:!?'\"`")


def score_ocr_flexible(prediction: str, ground_truths: str | Sequence[str]) -> float:
    """Standard OCRBench containment/exact match metric after stripping CoT."""
    parsed = split_reasoning_trace(prediction)
    pred_norm = normalize_text(parsed.final_answer)
    if not pred_norm and parsed.raw_text:
        pred_norm = normalize_text(parsed.raw_text)
    if not pred_norm:
        return 0.0

    gts = [ground_truths] if isinstance(ground_truths, str) else list(ground_truths)
    for gt in gts:
        gt_norm = normalize_text(str(gt))
        if not gt_norm:
            continue
        # OCRBench official rule: case-insensitive containment for >=1 char ground truth,
        # with digit-boundary guard for short numeric answers to avoid "1" matching "100".
        if gt_norm.isdigit() and len(gt_norm) <= 3:
            if re.search(rf"(?<!\d){re.escape(gt_norm)}(?!\d)", pred_norm):
                return 1.0
        elif len(gt_norm) <= 2:
            if re.search(rf"\b{re.escape(gt_norm)}\b", pred_norm) or pred_norm == gt_norm:
                return 1.0
        else:
            if gt_norm in pred_norm:
                return 1.0
            # Also try whitespace-free comparison (standard in Chinese/dense OCRBench)
            if gt_norm.replace(" ", "") in pred_norm.replace(" ", ""):
                return 1.0
    return 0.0


def score_math_or_mcq(
    prediction: str,
    answer: str,
    choices: Sequence[str] | None = None,
    answer_choice_letter: str | None = None,
) -> float:
    """Score MathVista / MMMU items supporting both MCQ and free-form numeric/text."""
    parsed = split_reasoning_trace(prediction)
    text = parsed.final_answer or parsed.raw_text
    if not text:
        return 0.0

    if answer_choice_letter:
        valid = [chr(ord("A") + i) for i in range(max(len(choices or []), 4))]
        pred_letter = extract_mcq_choice(prediction, valid, choice_texts=choices)
        if pred_letter and pred_letter == answer_choice_letter.upper():
            return 1.0
        # Also accept exact choice text if model wrote out the option value instead of letter
        if choices and len(text.strip()) < 80:
            ans_norm = normalize_text(str(answer))
            pred_norm = normalize_text(text)
            if ans_norm and pred_norm == ans_norm:
                return 1.0
        return 0.0

    # Free-form numeric or short text (MathVista free_form)
    gt_str = str(answer).strip()
    try:
        gt_val = float(gt_str.replace(",", ""))
        # Extract last numeric token (preferring \boxed{...} if present)
        boxed = re.findall(r"\\boxed\{\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*\}", text)
        nums = boxed if boxed else re.findall(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?", text)
        if nums:
            pred_val = float(nums[-1].replace(",", ""))
            if math.isclose(pred_val, gt_val, rel_tol=1e-2, abs_tol=1e-2):
                return 1.0
        return 0.0
    except ValueError:
        return score_ocr_flexible(prediction, [gt_str])


@dataclass(frozen=True)
class GroundingEvalResult:
    hit: bool
    pred_xy_norm: tuple[float, float] | None
    coord_scale_detected: str
    center_l2_error: float | None


def parse_gui_point_normalized(
    prediction: str,
    image_width: int,
    image_height: int,
    declared_scale: str = "auto",
) -> tuple[tuple[float, float] | None, str]:
    """Parse GUI grounding click point `(x, y)` or bbox `[x1, y1, x2, y2]` into `[0, 1]^2`.

    Supports all open-source VLM coordinate conventions:
      - Normalized `[0.0, 1.0]` floats (ScreenSpot / Kimi-VL / MiniCPM-V prompt convention)
      - `[0, 1000]` integer/float grid (Qwen3-VL / Qwen3.5 / Gemma-4 / OS-Atlas convention)
      - `[0, 100]` percentage coordinates (when explicitly using `%` or declared)
      - Raw pixel coordinates `[0, W] x [0, H]`
    """
    parsed = split_reasoning_trace(prediction)
    text = parsed.final_answer or parsed.raw_text
    if not text:
        return None, "none"

    coords: list[float] | None = None

    # 1. Try JSON object {"point": [x, y]} or {"x": ..., "y": ...} or {"bbox_2d": [...]}
    json_blocks = re.findall(r"\{[^{}]*\}", text)
    for jb in reversed(json_blocks):
        try:
            obj = json.loads(jb)
            for key in ("point", "point_2d", "click", "coordinate", "coordinates", "bbox", "bbox_2d", "box_2d"):
                if key in obj and isinstance(obj[key], (list, tuple)) and len(obj[key]) in (2, 4):
                    coords = [float(v) for v in obj[key]]
                    break
            if coords is None and "x" in obj and "y" in obj:
                coords = [float(obj["x"]), float(obj["y"])]
            if coords is not None:
                break
        except Exception:
            # Handle space-delimited coordinate arrays emitted inside pseudo-JSON (e.g. MiniCPM-V: {"point_2d": [825 750]})
            keyed_arr = re.search(
                r'"(?:point|point_2d|click|coordinate|coordinates|bbox|bbox_2d|box_2d)"\s*:\s*[\[\(]([^\]\)]+)[\]\)]',
                jb,
                flags=re.IGNORECASE,
            )
            if keyed_arr:
                nums = re.findall(r"\d+(?:\.\d+)?", keyed_arr.group(1))
                if len(nums) in (2, 4):
                    coords = [float(v) for v in nums]
                    break
            continue

    # 1b. Try XML grounding tags (<box>x1 y1 x2 y2</box> or <point>x y</point>)
    if coords is None:
        tag_matches = re.findall(r"<(?:box|bbox|point)[^>]*>([^<]+)</(?:box|bbox|point)>", text, flags=re.IGNORECASE)
        for tm in reversed(tag_matches):
            nums = re.findall(r"\d+(?:\.\d+)?", tm)
            if len(nums) in (2, 4):
                coords = [float(v) for v in nums]
                break

    # 2. Try bracketed/parenthesized 4-tuple or 2-tuple: [x1, y1, x2, y2], [x1 y1 x2 y2], or (x, y)
    if coords is None:
        tuple4 = re.findall(
            r"[\[\(]\s*(\d+(?:\.\d+)?)(?:\s*,\s*|\s+)(\d+(?:\.\d+)?)(?:\s*,\s*|\s+)(\d+(?:\.\d+)?)(?:\s*,\s*|\s+)(\d+(?:\.\d+)?)\s*[\]\)]",
            text,
        )
        if tuple4:
            coords = [float(v) for v in tuple4[-1]]
        else:
            tuple2_comma = re.findall(
                r"[\[\(]\s*(\d+(?:\.\d+)?)\s*%?\s*,\s*(\d+(?:\.\d+)?)\s*%?\s*[\]\)]",
                text,
            )
            if tuple2_comma:
                coords = [float(v) for v in tuple2_comma[-1]]
            else:
                tuple2_space = re.findall(
                    r"\[\s*(\d+(?:\.\d+)?)\s*%?\s+(\d+(?:\.\d+)?)\s*%?\s*\]",
                    text,
                )
                if tuple2_space:
                    coords = [float(v) for v in tuple2_space[-1]]

    # 3. Fallback: x=..., y=...
    if coords is None:
        xy_match = re.search(
            r"x\s*[=:]\s*(\d+(?:\.\d+)?)\s*[,;\s]+y\s*[=:]\s*(\d+(?:\.\d+)?)",
            text,
            flags=re.IGNORECASE,
        )
        if xy_match:
            coords = [float(xy_match.group(1)), float(xy_match.group(2))]

    if coords is None:
        return None, "unparseable"

    if len(coords) == 4:
        rx = 0.5 * (coords[0] + coords[2])
        ry = 0.5 * (coords[1] + coords[3])
        max_val = max(coords)
        has_decimal_le_1 = all(0.0 <= c <= 1.0 for c in coords) and any(
            0.0 < c < 1.0 or "." in str(c) for c in coords
        )
    else:
        rx, ry = coords[0], coords[1]
        max_val = max(rx, ry)
        has_decimal_le_1 = (0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0) and (
            "." in text or (0.0 < rx < 1.0) or (0.0 < ry < 1.0) or (rx == 0.0 and ry == 0.0)
        )

    if declared_scale == "norm1":
        nx, ny, scale = rx, ry, "norm_0_1"
    elif declared_scale == "grid1000":
        nx, ny, scale = rx / 1000.0, ry / 1000.0, "grid_1000"
    elif declared_scale == "pixel":
        nx, ny, scale = rx / max(image_width, 1), ry / max(image_height, 1), "pixel"
    else:
        if 0.0 <= max_val <= 1.0 and has_decimal_le_1:
            nx, ny, scale = rx, ry, "norm_0_1"
        elif "%" in text and max_val <= 100.0:
            nx, ny, scale = rx / 100.0, ry / 100.0, "percent_100"
        elif max_val > 1000.0 or (
            rx > 1000.0 or ry > 1000.0
        ):
            nx, ny, scale = rx / max(image_width, 1), ry / max(image_height, 1), "pixel"
        else:
            # Default integer coordinate convention for modern VLMs when prompted on [0, 1000] grid
            nx, ny, scale = rx / 1000.0, ry / 1000.0, "grid_1000"

    nx = min(max(nx, 0.0), 1.0)
    ny = min(max(ny, 0.0), 1.0)
    return (nx, ny), scale


def evaluate_gui_grounding(
    prediction: str,
    gt_bbox_norm: Sequence[float],
    image_width: int,
    image_height: int,
    declared_scale: str = "auto",
) -> GroundingEvalResult:
    """Evaluate predicted click point against ground-truth normalized `[x1, y1, x2, y2]`."""
    x1, y1, x2, y2 = [float(v) for v in gt_bbox_norm]
    pt, scale = parse_gui_point_normalized(prediction, image_width, image_height, declared_scale)
    if pt is None:
        return GroundingEvalResult(False, None, scale, None)

    px, py = pt
    hit = (x1 <= px <= x2) and (y1 <= py <= y2)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    err = math.hypot(px - cx, py - cy)
    return GroundingEvalResult(hit=hit, pred_xy_norm=(px, py), coord_scale_detected=scale, center_l2_error=err)


def bootstrap_ci(
    values: Iterable[float],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute `(mean, ci_low, ci_high)` via non-parametric bootstrap."""
    arr = [float(v) for v in values]
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = sum(arr) / n
    if n == 1:
        return mean_val, mean_val, mean_val

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [arr[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1.0 - ci) / 2.0
    lo_idx = max(0, min(n_boot - 1, int(alpha * n_boot)))
    hi_idx = max(0, min(n_boot - 1, int((1.0 - alpha) * n_boot)))
    return mean_val, means[lo_idx], means[hi_idx]
