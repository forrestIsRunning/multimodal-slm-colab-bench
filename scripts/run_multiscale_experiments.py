"""Run the registered multi-scale benchmarks on Colab nodes with the frozen bundle installed.

Install the engines with setup_vllm_node.py and setup_sglang_venv.py as needed.
For Gemma 4 E4B on a T4, also run setup_gemma4_t4_attention.py on that node.
Distribute the original 150-item seed-42 archive, then use one --worker argument
per node, for example --worker l4=qwen3_vl_4b_sglang_bf16.
The original archive SHA-256 is 6a94f04d75d70b29332728bee7bc13e9cab282e5e96b2fed434ab5441b92090a.
The caller manages the sessions. After downloading the artifacts, use
`colab stop --all` and check `colab sessions`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mm_colab_bench.config import EVAL_DIMENSIONS, MULTISCALE_DIAGNOSTIC_SPECS, MULTISCALE_MODEL_SPECS
from mm_colab_bench.orchestrator import run_colab_cmd

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_SPECS = MULTISCALE_MODEL_SPECS | MULTISCALE_DIAGNOSTIC_SPECS

# The manifest used by the original nine runs.
FROZEN_MANIFEST_SHA256 = "9e39b960433c27088925c0b25166116cde8e76a3c8cfacdaff787d5f3ed2f405"
FROZEN_ARCHIVE_SHA256 = "6a94f04d75d70b29332728bee7bc13e9cab282e5e96b2fed434ab5441b92090a"

# Separate the GPU workload from the notebook kernel and reconnectable websocket.
LAUNCH_REMOTE = '''\
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

root = Path("/content")
output = root / "results"
output.mkdir(exist_ok=True)
config = json.loads(os.environ["BENCH_SPEC_JSON"])
run_id = config["run_id"]
state = output / f"{run_id}.status"
archive = root / "eval_bundle.tar.gz"
if not archive.exists():
    archive = root / "eval_bundle_150.tar.gz"
if hashlib.sha256(archive.read_bytes()).hexdigest() != config["bundle_archive_sha256"]:
    raise ValueError("Colab archive does not match the frozen bundle")
if state.exists():
    previous = state.read_text().split()
    if previous[0] == "running" and Path(f"/proc/{previous[1]}").exists():
        print("Job already running", run_id, previous[1], flush=True)
        raise SystemExit(0)
    if previous[0] == "done" and previous[1] == "0":
        print("Job already completed", run_id, flush=True)
        raise SystemExit(0)
with tarfile.open(archive, "r:gz") as frozen_bundle:
    frozen_bundle.extractall(root, filter="data")
env = os.environ.copy()
env["BENCH_NO_INLINE_ARTIFACTS"] = "1"
supervisor = """
import os
import subprocess
import sys
from pathlib import Path

state = Path(sys.argv[1])
tmp = state.with_suffix(".tmp")
tmp.write_text(f"running {os.getpid()}")
tmp.replace(state)
status = subprocess.call([sys.executable, "-u", "/content/mmbench_remote_job.py"])
tmp.write_text(f"done {status}")
tmp.replace(state)
"""
with (output / f"{run_id}.log").open("w") as log:
    job = subprocess.Popen(
        [sys.executable, "-c", supervisor, str(state)], cwd=root, env=env,
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
    )
print("Detached benchmark", run_id, job.pid, flush=True)
'''


def build_run_config(run_id: str) -> dict[str, Any]:
    spec = RUN_SPECS[run_id]
    config = asdict(spec)
    model_name = spec.model_id.rsplit("/", 1)[-1].split("-AWQ")[0].removesuffix("-awq-sym")
    config.update(
        display_name=f"{model_name} ({spec.engine} {spec.precision_label} · {spec.gpu_type})",
        bundle_manifest_sha256=FROZEN_MANIFEST_SHA256,
        bundle_archive_sha256=FROZEN_ARCHIVE_SHA256,
        startup_timeout_s=1200,
        eval_concurrency=8,
        eval_max_tokens=512,
        eval_request_timeout_s=420,
    )
    if spec.engine == "sglang":
        config.update(python_bin="/content/sgl_venv/bin/python", server_cwd="/tmp")
    return config


def download(session: str, name: str, destination: Path) -> bool:
    try:
        result = run_colab_cmd(
            ["download", "-s", session, f"/content/results/{name}", str(destination)],
            timeout=45,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def validate_artifacts(run_id: str, result_path: Path, items_path: Path) -> None:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    config = result["run_config"]
    if result["run_id"] != run_id or config["model_id"] != RUN_SPECS[run_id].model_id:
        raise ValueError(f"Artifacts do not belong to {run_id}")
    if (
        config.get("bundle_manifest_sha256") != FROZEN_MANIFEST_SHA256
        or config.get("bundle_archive_sha256") != FROZEN_ARCHIVE_SHA256
    ):
        raise ValueError(f"{run_id} artifact has a different frozen bundle")
    stages = [row["stage"] for row in result["serving_performance"]["stages"]]
    expected_stages = {
        *(f"concurrency_c{c}" for c in (1, 4, 8, 16)),
        *(f"resolution_{p}p" for p in (384, 768, 1280)),
        "prefix_cache_cold_turn1", "prefix_cache_warm_turns2_4",
    }
    if len(stages) != len(expected_stages) or set(stages) != expected_stages:
        raise ValueError(f"{run_id} has missing or duplicate Track A stages")
    capability = result["capability_evaluation"]
    expected_dimensions = dict.fromkeys(EVAL_DIMENSIONS, 25)
    if not capability["native_audio_supported"]:
        expected_dimensions["audio_asr_cascade"] = 25
    rows = [json.loads(line) for line in items_path.read_text(encoding="utf-8").splitlines()]
    counts = Counter(row["dimension"] for row in rows)
    summary = {dim: record["n"] for dim, record in capability["dimensions"].items()}
    if counts != expected_dimensions or summary != expected_dimensions:
        raise ValueError(f"{run_id} has an incomplete Track B dimension set")
    if len({(row["dimension"], row["id"]) for row in rows}) != len(rows):
        raise ValueError(f"{run_id} has duplicate Track B items")


def run_on_session(session: str, run_id: str) -> bool:
    local = REPO_ROOT / "results"
    logs = local / "logs"
    logs.mkdir(exist_ok=True)
    result_path = local / f"{run_id}.json"
    items_path = local / f"{run_id}_items.jsonl"
    log_path = logs / f"{run_id}.log"
    if all(path.exists() for path in (result_path, items_path, log_path)):
        validate_artifacts(run_id, result_path, items_path)
        print(f"[{session}] Already collected {run_id}", flush=True)
        return True

    config = build_run_config(run_id)
    with tempfile.TemporaryDirectory() as work_dir:
        working = Path(work_dir)
        launcher = working / "launch.py"
        launcher.write_text(LAUNCH_REMOTE, encoding="utf-8")
        status = working / "status"
        for attempt in range(3):
            try:
                start = run_colab_cmd([
                    "exec", "-s", session, "--timeout", "30",
                    "--env", f"BENCH_SPEC_JSON={json.dumps(config, separators=(',', ':'))}",
                    "-f", str(launcher),
                ], timeout=60)
                if start.returncode == 0:
                    break
                if "Colab archive does not match the frozen bundle" in start.stdout + start.stderr:
                    raise RuntimeError(f"[{session}] Wrong frozen archive on {session}")
            except subprocess.TimeoutExpired:
                pass
            if download(session, f"{run_id}.status", status):
                state, value = status.read_text(encoding="utf-8").split()
                if state == "running" or (state == "done" and value == "0"):
                    break
            print(f"[{session}] Launch connection failed for {run_id} (attempt {attempt + 1}/3)", flush=True)
        else:
            return False

        print(f"[{session}] Waiting for {run_id}", flush=True)
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            if download(session, f"{run_id}.status", status):
                state, value = status.read_text(encoding="utf-8").split()
                if state == "done":
                    collected = download(session, f"{run_id}.log", log_path)
                    if value != "0":
                        print(f"[{session}] {run_id} failed with exit status {value}", flush=True)
                        return False
                    downloaded_result = working / result_path.name
                    downloaded_items = working / items_path.name
                    collected = download(session, result_path.name, downloaded_result) and collected
                    collected = download(session, items_path.name, downloaded_items) and collected
                    if collected:
                        validate_artifacts(run_id, downloaded_result, downloaded_items)
                        downloaded_items.replace(items_path)
                        downloaded_result.replace(result_path)
                        print(f"[{session}] Collected {run_id}", flush=True)
                        return True
            time.sleep(20)
        download(session, f"{run_id}.log", log_path)
        print(f"[{session}] Timed out waiting for {run_id}", flush=True)
        return False


def run_worker(session: str, run_ids: list[str]) -> bool:
    upload = run_colab_cmd([
        "upload", "-s", session, str(REPO_ROOT / "scripts" / "run_remote_job.py"),
        "/content/mmbench_remote_job.py",
    ], timeout=120)
    if upload.returncode != 0:
        raise RuntimeError(f"[{session}] Benchmark script upload failed: {upload.stderr}")
    results = [run_on_session(session, run_id) for run_id in run_ids]
    return all(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worker", action="append", required=True, metavar="SESSION=RUN_ID[,RUN_ID...]",
    )
    args = parser.parse_args()
    workers: dict[str, list[str]] = {}
    all_ids: set[str] = set()
    for worker in args.worker:
        session, separator, run_ids = worker.partition("=")
        ids = run_ids.split(",")
        if not separator or not session or not all(rid in RUN_SPECS for rid in ids):
            parser.error(f"Invalid worker {worker!r}. Run IDs: {', '.join(RUN_SPECS)}")
        if session in workers or len(set(ids)) != len(ids) or all_ids.intersection(ids):
            parser.error(f"Duplicate session or run ID in {worker!r}")
        workers[session] = ids
        all_ids.update(ids)

    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        jobs = [pool.submit(run_worker, session, run_ids) for session, run_ids in workers.items()]
        finished = [job.result() for job in jobs]
    raise SystemExit(0 if all(finished) else 1)


if __name__ == "__main__":
    main()
