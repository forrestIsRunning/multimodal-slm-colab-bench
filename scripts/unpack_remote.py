import os
import sys
import tarfile

for candidate in ["/content/src_pkg.tar.gz", "/src_pkg.tar.gz"]:
    if os.path.exists(candidate):
        with tarfile.open(candidate, "r:gz") as tf:
            tf.extractall("/content", filter="data")
        print(f"Extracted {candidate} -> /content/src contents:", os.listdir("/content/src"))

for b_cand in ["/content/eval_bundle.tar.gz", "/eval_bundle.tar.gz"]:
    if os.path.exists(b_cand) and not os.path.exists("/content/eval_bundle/manifest.json"):
        with tarfile.open(b_cand, "r:gz") as tf:
            tf.extractall("/content", filter="data")
        print(f"Extracted {b_cand}")

if "/content/src" not in sys.path:
    sys.path.insert(0, "/content/src")

import importlib

importlib.invalidate_caches()

for mod_key in [k for k in list(sys.modules) if k == "mm_colab_bench" or k.startswith("mm_colab_bench.")]:
    del sys.modules[mod_key]

from mm_colab_bench import runner
print("Verified fresh import mm_colab_bench.runner (_run_coro_sync present:", hasattr(runner, "_run_coro_sync"), ")")
