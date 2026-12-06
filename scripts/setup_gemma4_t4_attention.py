"""Turing attention launch fix for the benchmark's vLLM 0.34.0 runtime.

The Gemma 4 full-attention kernel's default tile exceeds the T4 shared-memory
limit. Keep the attention computation and use smaller tiles and one pipeline
stage, as discussed in vLLM issue 38918.
"""

from __future__ import annotations

from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import torch

ANCHOR = "    grid: tuple[Any, ...]\n    if not use_3d:\n"
PATCH = """\
    # Gemma 4 FP16 full-attention launch on the T4 (64 KiB shared memory).
    if q.is_cuda and q.element_size() == 2 and head_size > 256 and torch.cuda.get_device_capability(q.device) == (7, 5):
        TILE_SIZE_PREFILL = min(TILE_SIZE_PREFILL, 16)
        TILE_SIZE_DECODE = min(TILE_SIZE_DECODE, 16)
        launch_num_stages = 1

"""


def main() -> None:
    if version("vllm") != "0.34.0" or torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("Expected vLLM 0.34.0 on a Turing SM75 GPU")
    package = find_spec("vllm")
    if package is None or not package.submodule_search_locations:
        raise RuntimeError("vLLM package not found")
    source = Path(package.submodule_search_locations[0]) / "v1/attention/ops/triton_unified_attention.py"
    original = source.read_text(encoding="utf-8")
    if PATCH in original:
        print("Turing attention patch already applied", flush=True)
        return
    if original.count(ANCHOR) != 1:
        raise RuntimeError("Unexpected vLLM Triton attention source")
    updated = original.replace(ANCHOR, PATCH + ANCHOR)
    compile(updated, str(source), "exec")
    source.write_text(updated, encoding="utf-8")
    print(f"Applied Turing attention tiling fix to {source}", flush=True)


if __name__ == "__main__":
    main()
