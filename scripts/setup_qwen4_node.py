"""Provision isolated vLLM (nightly Qwen4) and SGLang (PR #55182 Qwen4 + Paged Experts) venvs on Colab GPU."""

from __future__ import annotations

import shutil
import subprocess
import time


def run(cmd: list[str], cwd: str | None = None) -> None:
    print(f"[qwen4-setup] $ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=cwd, text=True)
    if p.returncode != 0:
        raise SystemExit(f"Command failed (rc={p.returncode}): {' '.join(cmd)}")


def main() -> None:
    t0 = time.time()
    run(["uv", "python", "install", "3.12"])

    # 1. Install aiohttp/pillow in kernel python so runner/evaluator/perf_bench always have them
    run(["uv", "pip", "install", "--system", "aiohttp", "pillow", "numpy"])

    # 2. Setup /content/vllm_venv with vLLM nightly (0.35.0rc1+ with Qwen4Exp + Engram disk_offload)
    shutil.rmtree("/content/vllm_venv", ignore_errors=True)
    run(["uv", "venv", "--python", "3.12", "/content/vllm_venv"])
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            "/content/vllm_venv/bin/python",
            "--prerelease=allow",
            "--extra-index-url",
            "https://wheels.vllm.ai/nightly",
            "vllm",
        ]
    )
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            "/content/vllm_venv/bin/python",
            "transformers>=5.26.0",
            "tiktoken",
            "compressed-tensors",
            "qwen-vl-utils",
            "av",
            "soundfile",
            "accelerate",
        ]
    )
    v_out = subprocess.check_output(
        [
            "/content/vllm_venv/bin/python",
            "-c",
            "import vllm, transformers, tiktoken; "
            "from vllm.models.qwen4_exp import Qwen4ExpForConditionalGeneration; "
            "print('vLLM OK:', vllm.__version__, 'transformers:', transformers.__version__)",
        ],
        text=True,
    ).strip()
    print(f"[qwen4-setup] {v_out}", flush=True)
    print(f"[qwen4-setup] vLLM venv ready in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
