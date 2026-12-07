"""Detached multi-node Colab orchestrator for Batch 1 exploration models.

Designed to survive local laptop sleep/shutdown:
  - `launch` uploads frozen bundle/src verification and spawns a detached queue
    supervisor (`start_new_session=True`) inside each remote Colab VM in parallel.
  - `status` polls lightweight `/content/results/_queue_status.json` across nodes.
  - `collect` downloads completed artifacts, validates frozen SHA-256 & item
    counts, and persists them into `results/`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mm_colab_bench.config import BATCH1_EXPLORATION_SPECS, EVAL_DIMENSIONS
from mm_colab_bench.orchestrator import refresh_sessions, run_colab_cmd

FROZEN_MANIFEST_SHA256 = "9e39b960433c27088925c0b25166116cde8e76a3c8cfacdaff787d5f3ed2f405"
FROZEN_ARCHIVE_SHA256 = "6a94f04d75d70b29332728bee7bc13e9cab282e5e96b2fed434ab5441b92090a"

DEFAULT_ASSIGNMENTS: dict[str, list[str]] = {
    "b1_l4_1": ["step3_vl_10b_vllm_fp8", "molmo2_8b_vllm_bf16"],
    "b1_l4_2": ["nemotron_nano_12b_v2_vl_fp8", "ui_tars_15_7b_vllm_bf16"],
    "b1_t4_1": ["deepseek_vl2_tiny_vllm_fp16"],
    "b1_t4_2": ["phi4_multimodal_vllm_fp16"],
}

REMOTE_SUPERVISOR_TEMPLATE = r'''
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path("/content")
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
QUEUE = json.loads(__QUEUE_JSON__)
ARCHIVE_SHA = "__ARCHIVE_SHA__"

archive = ROOT / "eval_bundle.tar.gz"
if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
    raise RuntimeError("Frozen eval_bundle.tar.gz SHA-256 mismatch!")

if not (ROOT / "eval_bundle" / "manifest.json").exists():
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(ROOT, filter="data")

status_file = RESULTS / "_queue_status.json"


def write_status(state: dict) -> None:
    tmp = status_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(status_file)


queue_state = {
    "pid": os.getpid(),
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "runs": {cfg["run_id"]: "pending" for cfg in QUEUE},
}
write_status(queue_state)

for cfg in QUEUE:
    rid = cfg["run_id"]
    out_json = RESULTS / f"{rid}.json"
    out_items = RESULTS / f"{rid}_items.jsonl"
    if out_json.exists() and out_items.exists():
        queue_state["runs"][rid] = "done_0"
        write_status(queue_state)
        continue

    queue_state["runs"][rid] = "running"
    write_status(queue_state)

    env = os.environ.copy()
    env["BENCH_NO_INLINE_ARTIFACTS"] = "1"
    env["BENCH_SPEC_JSON"] = json.dumps(cfg, separators=(",", ":"))
    log_path = RESULTS / f"{rid}.log"
    with log_path.open("w", encoding="utf-8") as lf:
        rc = subprocess.call(
            [sys.executable, "-u", "/content/mmbench_remote_job.py"],
            cwd=str(ROOT),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    queue_state["runs"][rid] = f"done_{rc}"
    write_status(queue_state)

    # Reclaim HF model cache between runs so 70GB Colab disk never fills up
    for p in glob.glob("/root/.cache/huggingface/hub/models--*"):
        shutil.rmtree(p, ignore_errors=True)

queue_state["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
write_status(queue_state)
'''


def build_run_config(run_id: str) -> dict[str, Any]:
    spec = BATCH1_EXPLORATION_SPECS[run_id]
    cfg = asdict(spec)
    short_name = spec.model_id.rsplit("/", 1)[-1]
    cfg.update(
        display_name=f"{short_name} ({spec.engine} {spec.precision_label} · {spec.gpu_type})",
        bundle_manifest_sha256=FROZEN_MANIFEST_SHA256,
        bundle_archive_sha256=FROZEN_ARCHIVE_SHA256,
        startup_timeout_s=1200,
        eval_concurrency=8,
        eval_max_tokens=512,
        eval_request_timeout_s=420,
    )
    return cfg


def _launch_one(session: str, run_ids: list[str]) -> str:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        st_local = tmp / "status.json"
        chk = run_colab_cmd(["download", "-s", session, "/content/results/_queue_status.json", str(st_local)], timeout=30)
        if chk.returncode == 0 and st_local.exists():
            try:
                st_obj = json.loads(st_local.read_text(encoding="utf-8"))
                if any(v == "running" for v in st_obj.get("runs", {}).values()):
                    return f"[{session}] ALREADY RUNNING pid={st_obj.get('pid')} runs={st_obj.get('runs')}"
            except json.JSONDecodeError:
                pass

        queue = [build_run_config(rid) for rid in run_ids]
        sup_code = (
            REMOTE_SUPERVISOR_TEMPLATE.replace("__QUEUE_JSON__", repr(json.dumps(queue)))
            .replace("__ARCHIVE_SHA__", FROZEN_ARCHIVE_SHA256)
        )
        sup_path = tmp / f"sup_{session}.py"
        sup_path.write_text(sup_code, encoding="utf-8")

        for attempt in range(3):
            try:
                up = run_colab_cmd(["upload", "-s", session, str(sup_path), "/content/batch1_supervisor.py"], timeout=45)
                if up.returncode != 0:
                    refresh_sessions()
                    continue

                launcher = (
                    "import os, subprocess, sys\n"
                    "from pathlib import Path\n"
                    "st = Path('/content/results/_queue_status.json')\n"
                    "if st.exists():\n"
                    "    import json\n"
                    "    d = json.loads(st.read_text())\n"
                    "    pid = d.get('pid')\n"
                    "    has_running = any(v == 'running' for v in d.get('runs', {}).values())\n"
                    "    if has_running and pid and Path(f'/proc/{pid}').exists():\n"
                    "        print('ALREADY_RUNNING_PID=', pid)\n"
                    "        raise SystemExit(0)\n"
                    "log = Path('/content/results/_supervisor.log')\n"
                    "log.parent.mkdir(parents=True, exist_ok=True)\n"
                    "with log.open('w') as f:\n"
                    "    p = subprocess.Popen([sys.executable, '-u', '/content/batch1_supervisor.py'], "
                    "cwd='/content', stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, "
                    "close_fds=True, start_new_session=True)\n"
                    "print('DETACHED_SUPERVISOR_PID=', p.pid)\n"
                )
                lp = tmp / f"launch_{session}.py"
                lp.write_text(launcher, encoding="utf-8")
                res = run_colab_cmd(["exec", "-s", session, "--timeout", "30", "-f", str(lp)], timeout=45)
                return f"[{session}] ({run_ids}) -> {(res.stdout + res.stderr).strip()}"
            except subprocess.TimeoutExpired:
                refresh_sessions()
                chk2 = run_colab_cmd(["download", "-s", session, "/content/results/_queue_status.json", str(st_local)], timeout=25)
                if chk2.returncode == 0 and st_local.exists():
                    return f"[{session}] ({run_ids}) -> RUNNING (recovered after timeout): {st_local.read_text(encoding='utf-8').strip()}"
                print(f"[{session}] launch attempt {attempt + 1} timed out, retrying...", flush=True)
        return f"[{session}] FAILED to launch {run_ids}"


def launch_all(assignments: dict[str, list[str]]) -> None:
    refresh_sessions()
    with ThreadPoolExecutor(max_workers=len(assignments)) as pool:
        futs = [pool.submit(_launch_one, s, rids) for s, rids in assignments.items()]
        for fut in futs:
            print(fut.result(), flush=True)


def check_status(assignments: dict[str, list[str]]) -> None:
    refresh_sessions()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for session, run_ids in assignments.items():
            st_local = tmp / f"{session}_status.json"
            try:
                res = run_colab_cmd(["download", "-s", session, "/content/results/_queue_status.json", str(st_local)], timeout=25)
            except subprocess.TimeoutExpired:
                print(f"[{session}] status timed out")
                continue
            if res.returncode != 0 or not st_local.exists():
                print(f"[{session}] status unavailable (rc={res.returncode})")
                continue
            print(f"[{session}] {st_local.read_text(encoding='utf-8').strip()}")
            for rid in run_ids:
                log_local = tmp / f"{rid}.log"
                try:
                    lres = run_colab_cmd(["download", "-s", session, f"/content/results/{rid}.log", str(log_local)], timeout=25)
                    if lres.returncode == 0 and log_local.exists():
                        lines = [ln for ln in log_local.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                        print(f"  [{rid}] tail: {' | '.join(lines[-4:])}")
                except subprocess.TimeoutExpired:
                    print(f"  [{rid}] log download timed out")


def validate_artifacts(run_id: str, result_path: Path, items_path: Path) -> None:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    cfg = result["run_config"]
    if result["run_id"] != run_id or cfg["model_id"] != BATCH1_EXPLORATION_SPECS[run_id].model_id:
        raise ValueError(f"Mismatch in {run_id}")
    if cfg.get("bundle_archive_sha256") != FROZEN_ARCHIVE_SHA256:
        raise ValueError(f"{run_id} bundle checksum mismatch")
    rows = [json.loads(line) for line in items_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = {dim: 25 for dim in EVAL_DIMENSIONS}
    if not result["capability_evaluation"]["native_audio_supported"]:
        expected["audio_asr_cascade"] = 25
    counts = Counter(r["dimension"] for r in rows)
    if dict(counts) != expected:
        raise ValueError(f"{run_id} incomplete Track B items: {dict(counts)}")


def collect_all(assignments: dict[str, list[str]]) -> None:
    refresh_sessions()
    res_dir = REPO_ROOT / "results"
    logs_dir = res_dir / "logs"
    res_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    for session, run_ids in assignments.items():
        for rid in run_ids:
            rj = res_dir / f"{rid}.json"
            ri = res_dir / f"{rid}_items.jsonl"
            rl = logs_dir / f"{rid}.log"
            try:
                run_colab_cmd(["download", "-s", session, f"/content/results/{rid}.log", str(rl)], timeout=45)
                ok_j = run_colab_cmd(["download", "-s", session, f"/content/results/{rid}.json", str(rj)], timeout=60).returncode == 0
                ok_i = run_colab_cmd(["download", "-s", session, f"/content/results/{rid}_items.jsonl", str(ri)], timeout=60).returncode == 0
            except subprocess.TimeoutExpired:
                ok_j, ok_i = False, False
            if ok_j and ok_i and rj.exists() and ri.exists():
                try:
                    validate_artifacts(rid, rj, ri)
                    print(f"[COLLECTED OK] {rid} from {session}")
                except Exception as exc:
                    print(f"[WARN] {rid} collected with validation warning: {exc}")
            else:
                print(f"[PENDING/MISSING] {rid} on {session} (json={ok_j}, items={ok_i})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["launch", "status", "collect"])
    args = parser.parse_args()
    if args.action == "launch":
        launch_all(DEFAULT_ASSIGNMENTS)
    elif args.action == "status":
        check_status(DEFAULT_ASSIGNMENTS)
    else:
        collect_all(DEFAULT_ASSIGNMENTS)


if __name__ == "__main__":
    main()
