"""All-in-one single-connection batch runner executed on each Colab GPU node.

Ensures:
  1. `/content/src` and `/content/eval_bundle` are unpacked and verified.
  2. `vllm` (and `/content/sgl_venv` if any spec uses `sglang`) is installed.
  3. Executes every benchmark spec in `BENCH_BATCH_JSON` sequentially on this GPU node,
     isolating errors per model and streaming each completed JSON artifact inline so
     results are persisted locally in real time without extra websocket reconnects.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import traceback

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")


def ensure_node_ready(needs_sglang: bool) -> None:
    if os.path.exists("/content/src_pkg.tar.gz"):
        with tarfile.open("/content/src_pkg.tar.gz", "r:gz") as tf:
            tf.extractall("/content", filter="data")

    chunks = sorted(glob.glob("/content/eb_part_*"))
    if chunks and not os.path.exists("/content/eval_bundle/manifest.json"):
        with open("/content/eval_bundle.tar.gz", "wb") as out:
            for ch in chunks:
                with open(ch, "rb") as inp:
                    out.write(inp.read())
                os.remove(ch)
    if os.path.exists("/content/eval_bundle.tar.gz") and not os.path.exists("/content/eval_bundle/manifest.json"):
        with tarfile.open("/content/eval_bundle.tar.gz", "r:gz") as tf:
            tf.extractall("/content", filter="data")

    if not os.path.exists("/content/eval_bundle/manifest.json"):
        raise FileNotFoundError("Missing /content/eval_bundle/manifest.json on node!")

    if importlib.util.find_spec("vllm") is None:
        print("[batch] Installing vllm on node...", flush=True)
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--system",
                "vllm",
                "qwen-vl-utils",
                "av",
                "soundfile",
                "librosa",
                "accelerate",
                "timm",
                "einops",
            ],
            check=True,
        )

    if needs_sglang and not os.path.exists("/content/sgl_venv/bin/python"):
        print("[batch] Installing isolated Python 3.12 SGLang venv...", flush=True)
        shutil.rmtree("/content/sgl_venv", ignore_errors=True)
        subprocess.run(["uv", "python", "install", "3.12"], check=True)
        subprocess.run(["uv", "venv", "--python", "3.12", "/content/sgl_venv"], check=True)
        p = subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                "/content/sgl_venv/bin/python",
                "sglang[all]",
                "qwen-vl-utils",
                "soundfile",
                "av",
            ],
            capture_output=True,
            text=True,
        )
        if p.returncode != 0:
            print(f"[batch] WARN sglang install failed: {p.stderr[-600:]}", flush=True)
        else:
            print("[batch] SGLang venv ready!", flush=True)


def main() -> None:
    raw = os.environ.get("BENCH_BATCH_JSON", "").strip()
    if not raw:
        raise ValueError("Missing BENCH_BATCH_JSON")
    specs = json.loads(raw)
    needs_sgl = any(s.get("engine") == "sglang" for s in specs)
    ensure_node_ready(needs_sgl)

    if "/content/src" not in sys.path:
        sys.path.insert(0, "/content/src")
    from mm_colab_bench.runner import execute_single_benchmark_run

    for idx, spec in enumerate(specs):
        rid = spec["run_id"]
        print(f"\n[batch] ({idx+1}/{len(specs)}) >>> STARTING {rid} <<<", flush=True)
        try:
            rec = execute_single_benchmark_run(spec)
            payload = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
            print(f"===BEGIN_RESULT_JSON:{rid}===", flush=True)
            print(payload, flush=True)
            print(f"===END_RESULT_JSON:{rid}===", flush=True)
        except Exception as exc:
            print(f"[batch] ERROR in {rid}: {exc}", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
