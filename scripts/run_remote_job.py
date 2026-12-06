"""Remote entrypoint invoked by `colab exec -s <session> --env BENCH_SPEC_JSON='...' -f scripts/run_remote_job.py`."""

from __future__ import annotations

import base64
import gzip
import json
import os
import sys
import traceback
from pathlib import Path

if "/content/src" not in sys.path:
    sys.path.insert(0, "/content/src")

import importlib

importlib.invalidate_caches()

# Evict cached modules in persistent IPython kernel so updated src/ always takes effect
for mod_key in [k for k in list(sys.modules) if k == "mm_colab_bench" or k.startswith("mm_colab_bench.")]:
    del sys.modules[mod_key]

from mm_colab_bench.runner import cleanup_gpu_processes, execute_single_benchmark_run


def main() -> None:
    raw = os.environ.get("BENCH_SPEC_JSON", "").strip()
    if not raw:
        raise ValueError("Missing BENCH_SPEC_JSON environment variable")
    spec = json.loads(raw)
    fallback = spec.pop("fallback_spec", None)
    run_id = spec["run_id"]

    try:
        rec = execute_single_benchmark_run(spec)
    except Exception as exc:
        if not fallback:
            raise
        print(f"[runner] Primary spec for {run_id} failed ({exc}); retrying with fallback_spec...", flush=True)
        traceback.print_exc()
        cleanup_gpu_processes()
        rec = execute_single_benchmark_run(fallback)

    if os.environ.get("BENCH_NO_INLINE_ARTIFACTS") == "1":
        return
    payload = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
    print(f"===BEGIN_RESULT_JSON:{run_id}===", flush=True)
    print(payload, flush=True)
    print(f"===END_RESULT_JSON:{run_id}===", flush=True)

    items_p = Path(f"/content/results/{run_id}_items.jsonl")
    if items_p.exists():
        gz_b64 = base64.b64encode(gzip.compress(items_p.read_bytes())).decode("ascii")
        print(f"===BEGIN_ITEMS_GZ_B64:{run_id}===", flush=True)
        print(gz_b64, flush=True)
        print(f"===END_ITEMS_GZ_B64:{run_id}===", flush=True)


if __name__ == "__main__":
    main()
