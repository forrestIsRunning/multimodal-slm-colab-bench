"""Deterministic 6-Dimension Multimodal Evaluation Bundle Builder.

Builds a self-contained, byte-reproducible evaluation dataset bundle (`/content/eval_bundle`)
from 6 official public HuggingFace benchmarks (`seed=42`) so every model, engine (vLLM / SGLang),
and hardware tier (L4 / T4) is evaluated on identical inputs:

  1. `mmmu_stem`           -> MMMU/MMMU (validation: CS, Math, Physics, Biology, Economics, Electronics)
  2. `math_vista`          -> AI4Math/MathVista (testmini: multi_choice + free_form numeric)
  3. `ocr_chart`           -> echo840/OCRBench (test: scene text, doc VQA, KIE, handwritten)
  4. `gui_grounding`       -> rootsautomation/ScreenSpot (test: Desktop/Web/Mobile UI icon & text bbox)
  5. `video_understanding` -> weikaih/TaskMeAnything-v1-videoqa-2024 (embedded MP4 -> 8 uniform frames + MP4)
  6. `audio_multimodal`    -> gamma-lab-umd/MMAU-test-mini + hlt-lab/voicebench (embedded 16kHz WAV)
"""

from __future__ import annotations

import ast
import io
import json
import os
import random
from pathlib import Path
from typing import Any


os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def _save_pil_rgb(img: Any, dst: Path, max_side: int = 1280) -> tuple[int, int]:
    """Save PIL image as high-quality JPEG (preserving original aspect ratio) and return `(w, h)`."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        w, h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        rgb = rgb.resize((w, h))
    dst.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(dst, format="JPEG", quality=92)
    return w, h


def _extract_video_frames_from_bytes(video_bytes: bytes, out_dir: Path, stem: str, n_frames: int = 6) -> list[str]:
    """Decode embedded MP4 bytes via PyAV and save `n_frames` uniformly sampled JPEG frames."""
    import av

    out_dir.mkdir(parents=True, exist_ok=True)
    container = av.open(io.BytesIO(video_bytes))
    pil_frames = [frame.to_image().convert("RGB") for frame in container.decode(video=0)]
    container.close()
    if not pil_frames:
        raise ValueError("Decoded 0 video frames")

    total = len(pil_frames)
    if total <= n_frames:
        indices = list(range(total))
    else:
        indices = [int(round(i * (total - 1) / (n_frames - 1))) for i in range(n_frames)]

    rel_paths: list[str] = []
    for idx_pos, f_idx in enumerate(indices):
        fp = out_dir / f"{stem}_f{idx_pos:02d}.jpg"
        _save_pil_rgb(pil_frames[f_idx], fp, max_side=640)
        rel_paths.append(str(fp))
    return rel_paths


def _decode_audio_to_wav(audio_obj: Any, dst_wav: Path, target_sr: int = 16000) -> float:
    """Export HuggingFace Audio dict or TorchCodec AudioDecoder to 16kHz mono PCM16 WAV."""
    import numpy as np
    import soundfile as sf

    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        arr = samples.data.cpu().numpy()
        sr = int(samples.sample_rate)
        if arr.ndim == 2:
            # TorchCodec shape is (channels, samples)
            arr = arr.mean(axis=0)
    elif isinstance(audio_obj, dict) and "array" in audio_obj:
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])
        if arr.ndim == 2:
            arr = arr.mean(axis=-1)
    else:
        raise TypeError(f"Unsupported audio object type: {type(audio_obj)}")

    arr = np.asarray(arr, dtype=np.float32)
    if sr != target_sr and len(arr) > 0:
        import librosa

        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # Clip max duration to 20s to avoid excessive audio token overflow on 8K context
    max_samples = sr * 20
    if len(arr) > max_samples:
        arr = arr[:max_samples]

    sf.write(str(dst_wav), arr, sr, subtype="PCM_16")
    return round(len(arr) / float(max(sr, 1)), 2)


def build_unified_eval_bundle(
    bundle_dir: str | Path = "/content/eval_bundle",
    items_per_dim: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Download, stratify, and freeze the 6-dimension multimodal benchmark bundle."""
    from datasets import load_dataset

    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("items_per_dim") == items_per_dim and len(cached.get("items", [])) >= items_per_dim * 5:
            print(f"[bundle] Reusing existing frozen bundle at {manifest_path} ({len(cached['items'])} items)")
            return cached

    rng = random.Random(seed)
    media_dir = root / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. MMMU (validation across 6 STEM & Economics subjects)
    # ------------------------------------------------------------------
    print("[bundle] 1/6 Building mmmu_stem from MMMU/MMMU...", flush=True)
    mmmu_subjects = ["Computer_Science", "Math", "Physics", "Biology", "Economics", "Electronics"]
    per_subj = max(1, (items_per_dim + len(mmmu_subjects) - 1) // len(mmmu_subjects))
    mmmu_count = 0
    for subj in mmmu_subjects:
        ds = load_dataset("MMMU/MMMU", subj, split="validation", streaming=True)
        collected = 0
        for row in ds:
            if collected >= per_subj or mmmu_count >= items_per_dim:
                break
            if row.get("question_type") != "multiple-choice" or row.get("image_1") is None:
                continue
            raw_opts = row.get("options", "[]")
            opts = ast.literal_eval(raw_opts) if isinstance(raw_opts, str) else list(raw_opts)
            if len(opts) < 2:
                continue
            img_path = media_dir / "mmmu" / f"mmmu_{mmmu_count:03d}.jpg"
            w, h = _save_pil_rgb(row["image_1"], img_path)
            opt_lines = "\n".join(f"({chr(ord('A') + i)}) {o}" for i, o in enumerate(opts))
            prompt = (
                f"{row['question']}\n\nOptions:\n{opt_lines}\n\n"
                "Solve carefully and end your response with `Answer: X` where X is the single option letter."
            )
            ans_letter = str(row["answer"]).strip().upper()
            items.append(
                {
                    "id": f"mmmu_{mmmu_count:03d}",
                    "dimension": "mmmu_stem",
                    "subtask": subj,
                    "modality": "image",
                    "media_paths": [str(img_path)],
                    "image_size": [w, h],
                    "prompt": prompt,
                    "eval_type": "mcq",
                    "choices": [str(o) for o in opts],
                    "answer": opts[ord(ans_letter) - ord("A")] if 0 <= ord(ans_letter) - ord("A") < len(opts) else ans_letter,
                    "answer_letter": ans_letter,
                }
            )
            collected += 1
            mmmu_count += 1

    # ------------------------------------------------------------------
    # 2. MathVista (testmini: multi_choice + free_form numeric)
    # ------------------------------------------------------------------
    print("[bundle] 2/6 Building math_vista from AI4Math/MathVista...", flush=True)
    mv_ds = load_dataset("AI4Math/MathVista", split="testmini", streaming=True)
    mv_pool = []
    for row in mv_ds:
        if len(mv_pool) >= items_per_dim * 3:
            break
        if row.get("decoded_image") is not None:
            mv_pool.append(row)
    rng.shuffle(mv_pool)
    for idx, row in enumerate(mv_pool[:items_per_dim]):
        img_path = media_dir / "mathvista" / f"mv_{idx:03d}.jpg"
        w, h = _save_pil_rgb(row["decoded_image"], img_path)
        choices = row.get("choices")
        ans = str(row["answer"]).strip()
        ans_letter: str | None = None
        if choices and isinstance(choices, list) and len(choices) >= 2:
            for ci, cval in enumerate(choices):
                if str(cval).strip() == ans:
                    ans_letter = chr(ord("A") + ci)
                    break
            opt_lines = "\n".join(f"({chr(ord('A') + i)}) {c}" for i, c in enumerate(choices))
            prompt = (
                f"{row['question']}\n\nOptions:\n{opt_lines}\n\n"
                "End your response with `Answer: X` where X is the correct option letter."
            )
        else:
            prompt = (
                f"{row.get('query') or row['question']}\n\n"
                "Provide the exact final number or short answer inside `\\boxed{...}` at the end."
            )
        items.append(
            {
                "id": f"mathvista_{idx:03d}",
                "dimension": "math_vista",
                "subtask": str(row.get("question_type", "math")),
                "modality": "image",
                "media_paths": [str(img_path)],
                "image_size": [w, h],
                "prompt": prompt,
                "eval_type": "math",
                "choices": [str(c) for c in choices] if choices else None,
                "answer": ans,
                "answer_letter": ans_letter,
            }
        )

    # ------------------------------------------------------------------
    # 3. OCRBench (stratified across scene text, doc VQA, KIE, handwritten)
    # ------------------------------------------------------------------
    print("[bundle] 3/6 Building ocr_chart from echo840/OCRBench...", flush=True)
    ocr_ds = load_dataset("echo840/OCRBench", split="test", streaming=True)
    by_qtype: dict[str, list[dict[str, Any]]] = {}
    for idx_scan, row in enumerate(ocr_ds):
        if idx_scan >= 900:
            break
        qt = str(row.get("question_type", "OCR"))
        if len(by_qtype.setdefault(qt, [])) < 8 and row.get("image") is not None:
            by_qtype[qt].append(row)
    ocr_selected: list[dict[str, Any]] = []
    round_idx = 0
    qtypes = sorted(by_qtype.keys())
    while len(ocr_selected) < items_per_dim and round_idx < 10:
        for qt in qtypes:
            if round_idx < len(by_qtype[qt]) and len(ocr_selected) < items_per_dim:
                ocr_selected.append(by_qtype[qt][round_idx])
        round_idx += 1

    for idx, row in enumerate(ocr_selected):
        img_path = media_dir / "ocrbench" / f"ocr_{idx:03d}.jpg"
        w, h = _save_pil_rgb(row["image"], img_path)
        ans_list = row["answer"] if isinstance(row["answer"], list) else [str(row["answer"])]
        prompt = (
            f"{row['question']}\n"
            "Answer directly and concisely with the exact text or value from the image."
        )
        items.append(
            {
                "id": f"ocr_{idx:03d}",
                "dimension": "ocr_chart",
                "subtask": str(row.get("question_type", "ocr")),
                "modality": "image",
                "media_paths": [str(img_path)],
                "image_size": [w, h],
                "prompt": prompt,
                "eval_type": "ocr",
                "answer": [str(a) for a in ans_list],
            }
        )

    # ------------------------------------------------------------------
    # 4. GUI Screen Element Grounding (ScreenSpot: Desktop, Web, Mobile; Icon + Text)
    # ------------------------------------------------------------------
    print("[bundle] 4/6 Building gui_grounding from rootsautomation/ScreenSpot...", flush=True)
    ss_ds = load_dataset("rootsautomation/ScreenSpot", split="test", streaming=True)
    ss_buckets: dict[str, list[dict[str, Any]]] = {}
    for idx_scan, row in enumerate(ss_ds):
        if idx_scan >= 1200:
            break
        key = f"{row.get('data_source', 'ui')}_{row.get('data_type', 'elem')}"
        if len(ss_buckets.setdefault(key, [])) < 8 and row.get("image") is not None:
            ss_buckets[key].append(row)

    ss_selected: list[dict[str, Any]] = []
    r_idx = 0
    bkeys = sorted(ss_buckets.keys())
    while len(ss_selected) < items_per_dim and r_idx < 10:
        for bk in bkeys:
            if r_idx < len(ss_buckets[bk]) and len(ss_selected) < items_per_dim:
                ss_selected.append(ss_buckets[bk][r_idx])
        r_idx += 1

    for idx, row in enumerate(ss_selected):
        img_path = media_dir / "screenspot" / f"gui_{idx:03d}.jpg"
        # Save screenshot preserving normalized bbox invariance
        w, h = _save_pil_rgb(row["image"], img_path, max_side=1280)
        bbox = [float(v) for v in row["bbox"]]
        # Normalize if any coordinate > 1.01
        if max(bbox) > 1.01:
            orig_w, orig_h = row["image"].size
            bbox = [bbox[0] / orig_w, bbox[1] / orig_h, bbox[2] / orig_w, bbox[3] / orig_h]
        instruction = str(row["instruction"]).strip()
        prompt = (
            "You are a GUI grounding agent operating a computer/mobile screen.\n"
            f"Task instruction: Locate the UI element matching \"{instruction}\".\n"
            "Return the click center coordinate on a normalized [0, 1000] integer grid "
            "(where [0, 0] is top-left and [1000, 1000] is bottom-right) strictly as JSON: "
            '`{"point_2d": [x, y]}`.'
        )
        items.append(
            {
                "id": f"gui_{idx:03d}",
                "dimension": "gui_grounding",
                "subtask": f"{row.get('data_source', 'ui')}/{row.get('data_type', 'elem')}",
                "modality": "image",
                "media_paths": [str(img_path)],
                "image_size": [w, h],
                "prompt": prompt,
                "eval_type": "gui_grounding",
                "bbox_norm": bbox,
                "answer": bbox,
            }
        )

    # ------------------------------------------------------------------
    # 5. Video Understanding (TaskMeAnything-v1-videoqa-2024 embedded MP4s)
    # ------------------------------------------------------------------
    print("[bundle] 5/6 Building video_understanding from weikaih/TaskMeAnything-v1-videoqa-2024...", flush=True)
    video_splits = [
        "video_sg_what_action",
        "video_sg_what_relation",
        "video_3d_what_move",
        "video_3d_where_move",
        "video_3d_what_rotate",
    ]
    per_vsplit = max(1, (items_per_dim + len(video_splits) - 1) // len(video_splits))
    vid_count = 0
    for vsp in video_splits:
        vds = load_dataset("weikaih/TaskMeAnything-v1-videoqa-2024", split=vsp, streaming=True)
        got = 0
        for row in vds:
            if got >= per_vsplit or vid_count >= items_per_dim:
                break
            vbytes = row.get("video")
            if isinstance(vbytes, dict) and "bytes" in vbytes:
                vbytes = vbytes["bytes"]
            if not isinstance(vbytes, (bytes, bytearray)):
                continue
            mp4_path = media_dir / "video" / f"vid_{vid_count:03d}.mp4"
            mp4_path.parent.mkdir(parents=True, exist_ok=True)
            mp4_path.write_bytes(vbytes)
            frame_paths = _extract_video_frames_from_bytes(
                bytes(vbytes), media_dir / "video_frames", f"vid_{vid_count:03d}", n_frames=6
            )
            opts = [str(o) for o in row["options"]]
            ans = str(row["answer"]).strip()
            ans_letter = "A"
            for oi, oval in enumerate(opts):
                if oval.strip() == ans:
                    ans_letter = chr(ord("A") + oi)
                    break
            opt_lines = "\n".join(f"({chr(ord('A') + i)}) {o}" for i, o in enumerate(opts))
            prompt = (
                "These sequential frames are sampled uniformly in chronological order from a video clip.\n"
                f"Question: {row['question']}\n\nOptions:\n{opt_lines}\n\n"
                "Analyze the temporal motion/action across frames and end with `Answer: X` (single option letter)."
            )
            items.append(
                {
                    "id": f"video_{vid_count:03d}",
                    "dimension": "video_understanding",
                    "subtask": vsp,
                    "modality": "video_frames",
                    "video_mp4_path": str(mp4_path),
                    "media_paths": frame_paths,
                    "prompt": prompt,
                    "eval_type": "mcq",
                    "choices": opts,
                    "answer": ans,
                    "answer_letter": ans_letter,
                }
            )
            got += 1
            vid_count += 1

    # ------------------------------------------------------------------
    # 6. Audio Multimodality (MMAU-test-mini acoustic/music/speech + VoiceBench MMSU)
    # ------------------------------------------------------------------
    print("[bundle] 6/6 Building audio_multimodal from MMAU-test-mini + VoiceBench...", flush=True)
    n_mmau = items_per_dim // 2
    n_vb = items_per_dim - n_mmau
    aud_count = 0

    mmau_ds = load_dataset("gamma-lab-umd/MMAU-test-mini", split="test", streaming=True)
    for row in mmau_ds:
        if aud_count >= n_mmau:
            break
        wav_path = media_dir / "audio" / f"aud_{aud_count:03d}.wav"
        dur = _decode_audio_to_wav(row["context"], wav_path)
        raw_choices = [str(c) for c in row["choices"]]
        # Strip leading "(A) " if already present
        clean_choices = [c[4:].strip() if c.startswith("(") and len(c) > 4 and c[2] == ")" else c for c in raw_choices]
        raw_ans = str(row["answer"]).strip()
        ans_letter = "A"
        for ci, rc in enumerate(raw_choices):
            if rc.strip() == raw_ans or clean_choices[ci] == raw_ans:
                ans_letter = chr(ord("A") + ci)
                break
        other = json.loads(row.get("other_attributes", "{}")) if isinstance(row.get("other_attributes"), str) else {}
        opt_lines = "\n".join(f"({chr(ord('A') + i)}) {c}" for i, c in enumerate(clean_choices))
        prompt = (
            f"Listen carefully to the audio clip.\n{row['instruction']}\n\nOptions:\n{opt_lines}\n\n"
            "End your response with `Answer: X` where X is the single option letter."
        )
        items.append(
            {
                "id": f"audio_{aud_count:03d}",
                "dimension": "audio_multimodal",
                "subtask": f"mmau_{other.get('task', 'acoustic')}",
                "modality": "audio",
                "media_paths": [str(wav_path)],
                "duration_s": dur,
                "prompt": prompt,
                "eval_type": "mcq",
                "choices": clean_choices,
                "answer": clean_choices[ord(ans_letter) - ord("A")],
                "answer_letter": ans_letter,
            }
        )
        aud_count += 1

    vb_ds = load_dataset("hlt-lab/voicebench", "mmsu", split="physics", streaming=True)
    vb_added = 0
    for row in vb_ds:
        if vb_added >= n_vb:
            break
        wav_path = media_dir / "audio" / f"aud_{aud_count:03d}.wav"
        dur = _decode_audio_to_wav(row["audio"], wav_path)
        ans_letter = str(row["reference"]).strip().upper()
        prompt = (
            "Listen to the spoken multiple-choice question and options in the audio clip "
            "(also shown below for option alignment if needed — wait: answer strictly from the spoken question!).\n"
            "Listen carefully to the question and options A, B, C, D spoken in the audio, "
            "then end your response with `Answer: X` where X is A, B, C, or D."
        )
        items.append(
            {
                "id": f"audio_{aud_count:03d}",
                "dimension": "audio_multimodal",
                "subtask": "voicebench_spoken_stem",
                "modality": "audio",
                "media_paths": [str(wav_path)],
                "duration_s": dur,
                "spoken_transcript_ref": str(row.get("prompt", "")),
                "prompt": (
                    "Listen carefully to the spoken multiple-choice science question and options in this audio clip. "
                    "Solve it and end your response with `Answer: X` where X is A, B, C, or D."
                ),
                "eval_type": "mcq",
                "choices": ["A", "B", "C", "D"],
                "answer": ans_letter,
                "answer_letter": ans_letter,
            }
        )
        aud_count += 1
        vb_added += 1

    bundle = {
        "bundle_version": "1.0.0",
        "seed": seed,
        "items_per_dim": items_per_dim,
        "total_items": len(items),
        "counts_by_dimension": {
            dim: sum(1 for it in items if it["dimension"] == dim)
            for dim in sorted({it["dimension"] for it in items})
        },
        "items": items,
    }
    root.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)
    print(f"[bundle] Saved {len(items)} items across 6 dimensions -> {manifest_path}", flush=True)
    return bundle


def build_whisper_asr_baseline(
    bundle: dict[str, Any],
    bundle_dir: str | Path = "/content/eval_bundle",
    asr_model: str = "openai/whisper-tiny",
) -> dict[str, Any]:
    """Generate or reuse deterministic `whisper_transcripts.json` for ASR+VLM cascade comparison."""
    import time

    wt_path = Path(bundle_dir) / "whisper_transcripts.json"
    if wt_path.exists():
        return json.loads(wt_path.read_text(encoding="utf-8"))

    import torch
    from transformers import pipeline

    asr = pipeline(
        "automatic-speech-recognition",
        model=asr_model,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    transcripts: dict[str, str] = {}
    t0 = time.time()
    audio_items = [it for it in bundle.get("items", []) if it.get("modality") == "audio"]
    for it in audio_items:
        res = asr(it["media_paths"][0])
        transcripts[it["id"]] = str(res.get("text", "")).strip()
    elapsed_s = time.time() - t0
    meta = {
        "asr_model": asr_model,
        "avg_asr_latency_ms": round((elapsed_s / max(len(audio_items), 1)) * 1000.0, 2),
        "transcripts": transcripts,
    }
    wt_path.parent.mkdir(parents=True, exist_ok=True)
    wt_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    del asr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta
