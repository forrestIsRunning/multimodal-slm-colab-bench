"""Remote script executed on `probe1` to:
1. Inspect vLLM `--limit-mm-per-prompt` syntax in vllm 0.34.0
2. Build the frozen 150-item 6-dimension multimodal bundle (`/content/eval_bundle`)
3. Transcribe the 25 audio clips once with `openai/whisper-tiny` for deterministic ASR-cascade ablation
4. Compress `/content/eval_bundle.tar.gz` for byte-identical distribution to all Colab GPU nodes
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
sys.path.insert(0, "/content/src")

# 1. Check vLLM limit-mm-per-prompt help text
help_out = subprocess.check_output(["vllm", "serve", "--help"], text=True)
for line in help_out.splitlines():
    if any(k in line for k in ["--limit-mm-per-prompt", "--quantization", "--kv-cache-dtype", "--reasoning-parser"]):
        print("[vllm-flag]", line.strip(), flush=True)

# 2. Build 6-dim bundle (25 items per dimension = 150 items total -> tight CIs + fast turnaround across 8+ runs!)
from mm_colab_bench.datasets import build_unified_eval_bundle

t0 = time.time()
bundle = build_unified_eval_bundle("/content/eval_bundle", items_per_dim=25, seed=42)
counts = bundle["counts_by_dimension"]
if bundle["seed"] != 42 or bundle["total_items"] != 150 or len(counts) != 6 or set(counts.values()) != {25}:
    raise ValueError(f"Expected the 150-item seed-42 bundle with 25 items per dimension, found {counts}")
print(f"[bundle] Built in {time.time() - t0:.1f}s: {bundle['counts_by_dimension']}", flush=True)

# 3. Generate deterministic Whisper ASR transcripts for the audio items (for Native Omni vs ASR+VLM ablation)
wt_path = Path("/content/eval_bundle/whisper_transcripts.json")
if not wt_path.exists():
    print("[whisper] Generating ASR transcripts with openai/whisper-tiny for cascade comparison...", flush=True)
    import torch
    from transformers import pipeline

    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny",
        device="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    transcripts: dict[str, str] = {}
    t_asr = time.time()
    audio_items = [it for it in bundle["items"] if it["modality"] == "audio"]
    for it in audio_items:
        res = asr(it["media_paths"][0])
        transcripts[it["id"]] = res["text"].strip()
    asr_total_s = time.time() - t_asr
    meta = {
        "asr_model": "openai/whisper-tiny",
        "avg_asr_latency_ms": round((asr_total_s / max(len(audio_items), 1)) * 1000.0, 2),
        "transcripts": transcripts,
    }
    wt_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    del asr
    torch.cuda.empty_cache()
    print(f"[whisper] Transcribed {len(transcripts)} clips (avg {meta['avg_asr_latency_ms']} ms/clip)", flush=True)

# 4. Tar bundle
tar_dst = Path("/content/eval_bundle.tar.gz")
with tarfile.open(tar_dst, "w:gz") as tf:
    tf.add("/content/eval_bundle", arcname="eval_bundle")
print(f"[bundle] Tarball ready: {tar_dst} ({tar_dst.stat().st_size / 1e6:.2f} MB)", flush=True)
