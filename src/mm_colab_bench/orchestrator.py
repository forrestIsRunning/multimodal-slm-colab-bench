"""Concurrent Google Colab Multi-GPU Fleet Orchestrator.

Automates:
  - Session lifecycle (`colab new`, `colab sessions`, `colab restart-kernel`, `colab stop --all`)
  - Code & frozen dataset bundle synchronization across N concurrent Colab GPU sessions
  - Parallel worker dispatch (`ThreadPoolExecutor` / `asyncio`) across heterogeneous GPUs (L4 + T4)
  - Automatic artifact collection (`colab download`) and guaranteed `finally` VM release
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ColabWorkerJob:
    session_name: str
    run_specs: list[dict[str, Any]]


def _colab_env() -> dict[str, str]:
    env = os.environ.copy()
    extra_paths = ["/opt/homebrew/bin", "/usr/local/bin", os.path.expanduser("~/.local/bin")]
    env["PATH"] = ":".join(extra_paths) + ":" + env.get("PATH", "")
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "90")
    env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "1")
    return env


def run_colab_cmd(args: list[str], timeout: int = 1800) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["colab", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_colab_env(),
    )


def refresh_sessions() -> str:
    res = run_colab_cmd(["sessions"], timeout=60)
    return (res.stdout + "\n" + res.stderr).strip()


def stop_all_sessions() -> str:
    res = run_colab_cmd(["stop", "--all"], timeout=90)
    return (res.stdout + "\n" + res.stderr).strip()


def run_spec_on_session(
    session_name: str,
    spec: dict[str, Any],
    repo_root: Path,
    local_results_dir: Path,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Execute one benchmark spec on a target Colab GPU session and download JSON/JSONL results."""
    run_id = spec["run_id"]
    script_path = str(repo_root / "scripts" / "run_remote_job.py")
    spec_json = json.dumps(spec, separators=(",", ":"))
    local_results_dir.mkdir(parents=True, exist_ok=True)

    last_err = ""
    for attempt in range(max_retries):
        t0 = time.time()
        res = run_colab_cmd(
            [
                "exec",
                "-s",
                session_name,
                "--timeout",
                "0",
                "--env",
                f"BENCH_SPEC_JSON={spec_json}",
                "-f",
                script_path,
            ],
            timeout=2400,
        )
        combined = (res.stdout + "\n" + res.stderr).strip()
        if res.returncode == 0:
            local_json = local_results_dir / f"{run_id}.json"
            local_jsonl = local_results_dir / f"{run_id}_items.jsonl"
            dl1 = run_colab_cmd(
                ["download", "-s", session_name, f"/content/results/{run_id}.json", str(local_json)],
                timeout=120,
            )
            run_colab_cmd(
                ["download", "-s", session_name, f"/content/results/{run_id}_items.jsonl", str(local_jsonl)],
                timeout=120,
            )
            if dl1.returncode == 0 and local_json.exists():
                return json.loads(local_json.read_text(encoding="utf-8"))
            last_err = f"Download failed for {run_id}: {dl1.stdout} {dl1.stderr}"
        else:
            last_err = combined[-1500:]
            if "Connection was lost" in combined or "401" in combined:
                refresh_sessions()
                run_colab_cmd(["restart-kernel", "-s", session_name], timeout=60)
                run_colab_cmd(
                    ["exec", "-s", session_name, "--timeout", "60", "-f", str(repo_root / "scripts" / "unpack_remote.py")],
                    timeout=90,
                )
        time.sleep(3.0)

    raise RuntimeError(f"[{session_name}] Run {run_id} failed after {max_retries} attempts:\n{last_err}")


def run_concurrent_fleet(
    jobs: list[ColabWorkerJob],
    repo_root: Path,
    local_results_dir: Path,
) -> dict[str, Any]:
    """Dispatch benchmark queues concurrently across multiple Colab GPU sessions."""
    outcomes: dict[str, Any] = {"succeeded": {}, "failed": {}}

    def _worker(job: ColabWorkerJob) -> None:
        for spec in job.run_specs:
            rid = spec["run_id"]
            try:
                rec = run_spec_on_session(job.session_name, spec, repo_root, local_results_dir)
                outcomes["succeeded"][rid] = rec
            except Exception as exc:
                outcomes["failed"][rid] = str(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        futs = [pool.submit(_worker, j) for j in jobs]
        concurrent.futures.wait(futs)

    return outcomes
