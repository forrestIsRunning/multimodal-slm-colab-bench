"""CLI script to regenerate SVG charts and REPORT.md from `results/*.json`."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mm_colab_bench.report_gen import generate_scientific_report


def main() -> None:
    results_dir = REPO_ROOT / "results"
    report_path = generate_scientific_report(results_dir=results_dir, repo_root=REPO_ROOT)
    print(f"Generated scientific report -> {report_path}")


if __name__ == "__main__":
    main()
