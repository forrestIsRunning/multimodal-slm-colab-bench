"""Provision isolated SGLang (PR #55182 Qwen4 + Paged Experts) venv on Colab GPU."""

from __future__ import annotations

import os
import shutil
import subprocess
import time


def run(cmd: list[str], cwd: str | None = None) -> None:
    print(f"[sglang-qwen4-setup] $ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=cwd, text=True)
    if p.returncode != 0:
        raise SystemExit(f"Command failed (rc={p.returncode}): {' '.join(cmd)}")


def main() -> None:
    t0 = time.time()
    shutil.rmtree("/content/sgl_venv", ignore_errors=True)
    shutil.rmtree("/content/sglang_qwen4", ignore_errors=True)
    run(["uv", "python", "install", "3.12"])
    run(["uv", "venv", "--python", "3.12", "/content/sgl_venv"])

    # 1. Install binary kernels/deps via sglang[all] first
    run(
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
            "tiktoken",
            "compressed-tensors",
            "ninja",
        ]
    )

    # 2. Fetch day-0 Qwen4 + Paged Experts PR (#55182) and install editable Python package
    os.makedirs("/content/sglang_qwen4", exist_ok=True)
    run(["git", "init"], cwd="/content/sglang_qwen4")
    run(["git", "remote", "add", "origin", "https://github.com/sgl-project/sglang.git"], cwd="/content/sglang_qwen4")
    run(["git", "fetch", "--depth", "1", "origin", "refs/pull/55182/head"], cwd="/content/sglang_qwen4")
    run(["git", "checkout", "FETCH_HEAD"], cwd="/content/sglang_qwen4")
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            "/content/sgl_venv/bin/python",
            "transformers>=5.26.0",
        ]
    )
    os.environ["SGLANG_BUILD_RUST_EXTS"] = "none"
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            "/content/sgl_venv/bin/python",
            "--no-deps",
            "-e",
            "/content/sglang_qwen4/python",
        ]
    )

    # Bridge sgl_fa3.flash_attn_varlen_func before FA4 CuTe-DSL fallback on SM80/SM89 GPUs (e.g. L4)
    qsa_path = "/content/sglang_qwen4/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
    qsa_src = open(qsa_path, encoding="utf-8").read()
    target = "    try:\n        from flash_attn import flash_attn_varlen_func\n\n        return flash_attn_varlen_func\n    except ImportError:\n        pass\n"
    bridge = (
        target
        + "    try:\n"
        + "        from sgl_fa3 import flash_attn_varlen_func as _sgl_fa3_varlen_func\n\n"
        + "        def flash_attn_varlen_func(*args, **kwargs):\n"
        + "            out = _sgl_fa3_varlen_func(*args, **kwargs)\n"
        + "            return out[0] if isinstance(out, tuple) else out\n\n"
        + "        return flash_attn_varlen_func\n"
        + "    except ImportError:\n"
        + "        pass\n"
    )
    if "_sgl_fa3_varlen_func" not in qsa_src and target in qsa_src:
        with open(qsa_path, "w", encoding="utf-8") as fh:
            fh.write(qsa_src.replace(target, bridge, 1))

    ver = subprocess.check_output(
        [
            "/content/sgl_venv/bin/python",
            "-c",
            "import sglang, transformers, torch; "
            "from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration; "
            "from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod; "
            "print('SGLang Qwen4+PagedExperts OK:', sglang.__version__, 'tf=', transformers.__version__, 'torch=', torch.__version__)",
        ],
        cwd="/tmp",
        text=True,
    ).strip()
    print(f"[sglang-qwen4-setup] {ver} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
