"""Unified Async Multimodal Capability Evaluator over OpenAI-compatible APIs (vLLM & SGLang).

Evaluates any served model across all 6 dimensions:
  1. `mmmu_stem`           (MCQ)
  2. `math_vista`          (MCQ + numeric free-form)
  3. `ocr_chart`           (OCRBench flexible containment)
  4. `gui_grounding`       (ScreenSpot normalized point-in-bbox + L2 center error)
  5. `video_understanding` (Multi-frame chronological temporal video QA)
  6. `audio_multimodal`    (Native `input_audio` WAV + optional ASR-cascaded comparison)
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from typing import Any

from mm_colab_bench.config import DEFAULT_EVAL_MAX_TOKENS
from mm_colab_bench.scoring import (
    bootstrap_ci,
    evaluate_gui_grounding,
    extract_mcq_choice,
    score_math_or_mcq,
    score_ocr_flexible,
    split_reasoning_trace,
)


def _encode_file_b64(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def build_openai_messages(item: dict[str, Any], cascaded_transcript: str | None = None) -> list[dict[str, Any]]:
    modality = item["modality"]
    content: list[dict[str, Any]] = []

    if modality == "image":
        b64 = _encode_file_b64(item["media_paths"][0])
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": item["prompt"]})
    elif modality == "video_frames":
        for f_idx, fp in enumerate(item["media_paths"]):
            b64 = _encode_file_b64(fp)
            content.append({"type": "text", "text": f"[Frame {f_idx + 1}/{len(item['media_paths'])}]"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": item["prompt"]})
    elif modality == "audio":
        if cascaded_transcript is not None:
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"[ASR Transcript of Audio Clip]: \"{cascaded_transcript}\"\n\n"
                        f"{item['prompt']}"
                    ),
                }
            )
        else:
            b64 = _encode_file_b64(item["media_paths"][0])
            content.append(
                {
                    "type": "input_audio",
                    "input_audio": {"data": b64, "format": "wav"},
                }
            )
            content.append({"type": "text", "text": item["prompt"]})
    else:
        raise ValueError(f"Unknown modality: {modality}")

    return [{"role": "user", "content": content}]


def score_single_item(item: dict[str, Any], raw_output: str) -> dict[str, Any]:
    eval_type = item["eval_type"]
    parsed = split_reasoning_trace(raw_output)

    if eval_type == "mcq":
        choices = item.get("choices") or ["A", "B", "C", "D"]
        valid = [chr(ord("A") + i) for i in range(max(len(choices), 4))]
        pred_letter = extract_mcq_choice(raw_output, valid, choice_texts=choices)
        gt_letter = str(item["answer_letter"]).upper()
        sc = 1.0 if (pred_letter == gt_letter) else 0.0
        # Fallback if model wrote exact option string instead of option letter
        if sc == 0.0 and len(parsed.final_answer) < 80 and item.get("answer"):
            if parsed.final_answer.strip().lower() == str(item["answer"]).strip().lower():
                sc = 1.0
        return {
            "score": sc,
            "pred_parsed": pred_letter,
            "gt": gt_letter,
            "has_thinking": parsed.has_thinking,
            "unclosed_thinking": parsed.unclosed_thinking,
        }

    if eval_type == "math":
        sc = score_math_or_mcq(
            raw_output,
            answer=str(item["answer"]),
            choices=item.get("choices"),
            answer_choice_letter=item.get("answer_letter"),
        )
        return {
            "score": sc,
            "pred_parsed": parsed.final_answer[:120],
            "gt": item.get("answer_letter") or item["answer"],
            "has_thinking": parsed.has_thinking,
            "unclosed_thinking": parsed.unclosed_thinking,
        }

    if eval_type == "ocr":
        sc = score_ocr_flexible(raw_output, item["answer"])
        return {
            "score": sc,
            "pred_parsed": parsed.final_answer[:120],
            "gt": item["answer"],
            "has_thinking": parsed.has_thinking,
            "unclosed_thinking": parsed.unclosed_thinking,
        }

    if eval_type == "gui_grounding":
        w, h = item.get("image_size", [1000, 1000])
        res = evaluate_gui_grounding(raw_output, item["bbox_norm"], w, h)
        return {
            "score": 1.0 if res.hit else 0.0,
            "pred_parsed": list(res.pred_xy_norm) if res.pred_xy_norm else None,
            "coord_scale": res.coord_scale_detected,
            "center_l2_error": round(res.center_l2_error, 4) if res.center_l2_error is not None else None,
            "gt": [round(v, 4) for v in item["bbox_norm"]],
            "has_thinking": parsed.has_thinking,
            "unclosed_thinking": parsed.unclosed_thinking,
        }

    raise ValueError(f"Unsupported eval_type: {eval_type}")


async def evaluate_model_on_bundle(
    base_url: str,
    model: str,
    bundle: dict[str, Any],
    output_jsonl: str | Path,
    concurrency: int = 8,
    max_tokens: int = DEFAULT_EVAL_MAX_TOKENS,
    extra_body: dict[str, Any] | None = None,
    whisper_transcripts: dict[str, str] | None = None,
    supports_native_audio: bool | None = None,
    request_timeout_s: int = 420,
) -> dict[str, Any]:
    """Run concurrent capability evaluation across all 6 dimensions and return summary with 95% CIs."""
    import aiohttp

    items = bundle["items"]
    non_audio_items = [it for it in items if it["modality"] != "audio"]
    audio_items = [it for it in items if it["modality"] == "audio"]

    sem = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=request_timeout_s)
    connector = aiohttp.TCPConnector(limit=max(16, concurrency * 2))
    records: list[dict[str, Any]] = []

    async def _call_one(
        session: aiohttp.ClientSession,
        item: dict[str, Any],
        cascaded_text: str | None = None,
    ) -> dict[str, Any]:
        msgs = build_openai_messages(item, cascaded_transcript=cascaded_text)
        payload: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if extra_body:
            payload.update(extra_body)

        t0 = time.perf_counter()
        finish_reason = None
        async with sem:
            try:
                async with session.post(f"{base_url.rstrip('/')}/chat/completions", json=payload) as resp:
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status != 200:
                        err_txt = await resp.text()
                        return {
                            "id": item["id"],
                            "dimension": item["dimension"],
                            "subtask": item["subtask"],
                            "ok": False,
                            "status": resp.status,
                            "latency_ms": round(lat_ms, 2),
                            "finish_reason": None,
                            "score": 0.0,
                            "error": err_txt[:300],
                        }
                    data = await resp.json()
                    choice0 = (data.get("choices") or [{}])[0]
                    finish_reason = choice0.get("finish_reason")
                    msg = choice0.get("message") or {}
                    reasoning_part = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    content_part = msg.get("content") or ""
                    if reasoning_part and content_part:
                        full_text = f"<think>{reasoning_part}</think>\n{content_part}"
                    else:
                        full_text = content_part or reasoning_part
                    usage = data.get("usage") or {}
                    scored = score_single_item(item, full_text)
                    saved_raw = (
                        full_text
                        if len(full_text) <= 8000
                        else f"{full_text[:4000]}\n...[TRUNCATED]...\n{full_text[-4000:]}"
                    )
                    return {
                        "id": item["id"],
                        "dimension": item["dimension"],
                        "subtask": item["subtask"],
                        "ok": True,
                        "audio_mode": "asr_cascade" if cascaded_text is not None else ("native" if item["modality"] == "audio" else "n/a"),
                        "latency_ms": round(lat_ms, 2),
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "finish_reason": finish_reason,
                        "raw_output": saved_raw,
                        **scored,
                    }
            except Exception as exc:
                err_msg = str(exc).strip() or repr(exc)
                return {
                    "id": item["id"],
                    "dimension": item["dimension"],
                    "subtask": item["subtask"],
                    "ok": False,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "finish_reason": finish_reason,
                    "score": 0.0,
                    "error": err_msg[:300],
                }

    t_suite = time.perf_counter()
    native_audio_supported = True
    native_audio_error = ""

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        # 1. Run all visual & video dimensions concurrently
        vis_results = await asyncio.gather(*[_call_one(session, it) for it in non_audio_items])
        records.extend(vis_results)

        # 2. Probe first 2 native audio items to detect native `input_audio` modality support
        if audio_items:
            probe_aud = await asyncio.gather(*[_call_one(session, it) for it in audio_items[:2]])
            if all(not r["ok"] for r in probe_aud):
                native_audio_supported = False
                native_audio_error = probe_aud[0].get("error", "Unsupported audio modality")
                probe_finish_reasons = {r["id"]: r["finish_reason"] for r in probe_aud}
                for it in audio_items:
                    records.append(
                        {
                            "id": it["id"],
                            "dimension": "audio_multimodal",
                            "subtask": it["subtask"],
                            "ok": False,
                            "audio_mode": "native_unsupported",
                            "latency_ms": 0.0,
                            "finish_reason": probe_finish_reasons.get(it["id"]),
                            "score": 0.0,
                            "error": native_audio_error[:200],
                        }
                    )
            else:
                rest_aud = await asyncio.gather(*[_call_one(session, it) for it in audio_items[2:]])
                records.extend(probe_aud)
                records.extend(rest_aud)
                if supports_native_audio is False:
                    native_audio_supported = False
                    native_audio_error = (
                        "Declared vision-only model; server accepted HTTP 200 by silently ignoring input_audio"
                    )

            # Evaluate Whisper ASR-cascaded pipeline whenever native audio is unsupported
            if not native_audio_supported and whisper_transcripts:
                casc_res = await asyncio.gather(
                    *[
                        _call_one(session, it, cascaded_text=whisper_transcripts.get(it["id"], ""))
                        for it in audio_items
                    ]
                )
                for cr in casc_res:
                    cr["dimension"] = "audio_asr_cascade"
                records.extend(casc_res)

    wall_s = time.perf_counter() - t_suite
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Aggregate scores + 95% Bootstrap CIs per dimension
    dim_summaries: dict[str, Any] = {}
    all_dims = sorted({r["dimension"] for r in records})
    for dim in all_dims:
        d_recs = [r for r in records if r["dimension"] == dim]
        scores = [float(r["score"]) * 100.0 for r in d_recs]
        mean_sc, lo_sc, hi_sc = bootstrap_ci(scores, n_boot=1000, seed=42)
        ok_cnt = sum(1 for r in d_recs if r.get("ok"))
        avg_tok = sum(r.get("completion_tokens", 0) for r in d_recs if r.get("ok")) / max(ok_cnt, 1)
        unclosed = sum(1 for r in d_recs if r.get("unclosed_thinking"))
        length_truncated = sum(1 for r in d_recs if r["finish_reason"] == "length")
        extra_stats: dict[str, Any] = {}
        if dim == "gui_grounding":
            l2s = [r["center_l2_error"] for r in d_recs if r.get("center_l2_error") is not None]
            extra_stats["mean_center_l2_error"] = round(sum(l2s) / len(l2s), 4) if l2s else None
            by_sub: dict[str, list[float]] = {}
            for r in d_recs:
                kind = "icon" if "icon" in str(r.get("subtask", "")) else "text"
                by_sub.setdefault(kind, []).append(float(r["score"]) * 100.0)
            extra_stats["icon_acc_pct"] = round(sum(by_sub.get("icon", [0.0])) / max(len(by_sub.get("icon", [])), 1), 2)
            extra_stats["text_acc_pct"] = round(sum(by_sub.get("text", [0.0])) / max(len(by_sub.get("text", [])), 1), 2)

        dim_summaries[dim] = {
            "n": len(d_recs),
            "ok": ok_cnt,
            "score_pct": round(mean_sc, 2),
            "ci95_low": round(lo_sc, 2),
            "ci95_high": round(hi_sc, 2),
            "avg_completion_tokens": round(avg_tok, 1),
            "unclosed_thinking_count": unclosed,
            "length_truncated_count": length_truncated,
            **extra_stats,
        }

    # Compute 5-dim Vision+Video+GUI macro average & 6-dim Full Omni macro average
    core5 = ["mmmu_stem", "math_vista", "ocr_chart", "gui_grounding", "video_understanding"]
    core5_vals = [dim_summaries[d]["score_pct"] for d in core5 if d in dim_summaries]
    aud_eff_score = (
        dim_summaries["audio_multimodal"]["score_pct"]
        if (native_audio_supported and "audio_multimodal" in dim_summaries)
        else 0.0
    )
    omni6_vals = core5_vals + ([aud_eff_score] if "audio_multimodal" in dim_summaries else [])

    return {
        "model": model,
        "wall_time_s": round(wall_s, 2),
        "native_audio_supported": native_audio_supported,
        "native_audio_note": "" if native_audio_supported else native_audio_error[:160],
        "macro_avg_5dim_vision_video_gui": round(sum(core5_vals) / max(len(core5_vals), 1), 2),
        "macro_avg_6dim_full_omni": round(sum(omni6_vals) / max(len(omni6_vals), 1), 2),
        "dimensions": dim_summaries,
    }
