"""Run a sequential V2 benchmark queue on an existing Colab session."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = REPO_ROOT / ".colab_state/eval_bundle_seed42_150.tar.gz"
SETUP_SCRIPT = REPO_ROOT / "scripts/setup_vllm_node.py"
ARCHIVE_SHA256 = "6a94f04d75d70b29332728bee7bc13e9cab282e5e96b2fed434ab5441b92090a"
MANIFEST_SHA256 = "9e39b960433c27088925c0b25166116cde8e76a3c8cfacdaff787d5f3ed2f405"
REMOTE_ROOT = Path("/content/mmbench_v2")
REMOTE_WORKER = REMOTE_ROOT / "run_v2_worker.py"
REMOTE_BUNDLE = REMOTE_ROOT / "eval_bundle"
ORIGINAL_BUNDLE_DIR = "/content/eval_bundle"
REMOTE_ARCHIVE = REMOTE_ROOT / ARCHIVE.name
POLL_SECONDS = 25
CHUNK_BYTES = 6 * 1024 * 1024
REPLY_PREFIX = "MMBENCH_V2: "
PROVISION_JOB = "_provision"


class RemoteJobFailed(RuntimeError):
    """A detached process exited and reported a failure."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_run_config(spec: Any) -> dict[str, Any]:
    config = asdict(spec)
    if config.get("server_env") is None:
        config.pop("server_env", None)
    config.update(
        display_name=f"{spec.model_id.rsplit('/', 1)[-1]} ({spec.engine} {spec.precision_label} · {spec.gpu_type})",
        bundle_archive_sha256=ARCHIVE_SHA256,
        bundle_manifest_sha256=MANIFEST_SHA256,
        startup_timeout_s=1200,
        eval_concurrency=8,
        eval_request_timeout_s=420,
    )
    return json.loads(json.dumps(config))


def artifact_paths(folder: Path, run_id: str) -> tuple[Path, Path]:
    return folder / f"{run_id}.json", folder / f"{run_id}_items.jsonl"


def validate_artifacts(config: dict[str, Any], result: Path, items: Path) -> None:
    from mm_colab_bench.config import EVAL_DIMENSIONS

    record = json.loads(result.read_text(encoding="utf-8"))
    if record["run_id"] != config["run_id"] or record["run_config"] != config:
        raise ValueError("Result does not match the run configuration")
    stages = Counter(stage["stage"] for stage in record["serving_performance"]["stages"])
    expected_stages = Counter([
        *(f"concurrency_c{c}" for c in config["perf_concurrencies"]),
        *(f"resolution_{px}p" for px in config.get("perf_resolutions", [384, 768, 1280])),
        "prefix_cache_cold_turn1",
        "prefix_cache_warm_turns2_4",
    ])
    if stages != expected_stages:
        raise ValueError("Missing or duplicate Track A stages")
    with items.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    capability = record["capability_evaluation"]
    if config["skip_capability_eval"]:
        if capability is not None or rows:
            raise ValueError("Track A-only run has unexpected capability artifacts")
        return
    counts = Counter(row["dimension"] for row in rows)
    expected_counts = dict.fromkeys(EVAL_DIMENSIONS, 25)
    if not capability["native_audio_supported"]:
        expected_counts["audio_asr_cascade"] = 25
    summaries = {dim: stats["n"] for dim, stats in capability["dimensions"].items()}
    if counts != expected_counts or summaries != expected_counts:
        raise ValueError("Incomplete Track B dimensions")
    if len({(row["dimension"], row["id"]) for row in rows}) != len(rows):
        raise ValueError("Track B contains duplicate items")


def remote_reply(payload: Any) -> None:
    print(REPLY_PREFIX + json.dumps(payload, separators=(",", ":")), flush=True)


def remote_has_bundle() -> None:
    remote_reply(REMOTE_ARCHIVE.is_file() and sha256_file(REMOTE_ARCHIVE) == ARCHIVE_SHA256)


def remote_prepare_bundle(part_count: int) -> None:
    if part_count:
        parts = [REMOTE_ROOT / f"bundle.{i:02d}.part" for i in range(part_count)]
        staging = REMOTE_ARCHIVE.with_suffix(".partial")
        with staging.open("wb") as destination:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, destination)
        if sha256_file(staging) != ARCHIVE_SHA256:
            raise ValueError("Reassembled bundle SHA-256 mismatch")
        staging.replace(REMOTE_ARCHIVE)
        for part in parts:
            part.unlink(missing_ok=True)
    if sha256_file(REMOTE_ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError("Remote bundle SHA-256 mismatch")

    manifest = REMOTE_BUNDLE / "manifest.json"
    if not manifest.is_file() or sha256_file(manifest) != MANIFEST_SHA256:
        with tempfile.TemporaryDirectory(dir=REMOTE_BUNDLE.parent) as directory:
            with tarfile.open(REMOTE_ARCHIVE, "r:gz") as archive:
                archive.extractall(directory, filter="data")
            extracted = Path(directory) / "eval_bundle"
            if sha256_file(extracted / "manifest.json") != MANIFEST_SHA256:
                raise ValueError("Extracted manifest SHA-256 mismatch")
            if REMOTE_BUNDLE.exists():
                shutil.rmtree(REMOTE_BUNDLE)
            extracted.replace(REMOTE_BUNDLE)
    remote_reply(True)


def remote_deploy_source(source_hash: str) -> None:
    archive_path = REMOTE_ROOT / f"src-{source_hash}.tar.gz"
    if sha256_file(archive_path) != source_hash:
        raise ValueError("Source archive SHA-256 mismatch")
    destination = REMOTE_ROOT / f"src-{source_hash}"
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=REMOTE_ROOT) as directory:
            staging = Path(directory) / "src"
            with tarfile.open(archive_path, "r:gz") as archive:
                archive.extractall(staging, filter="data")
            staging.replace(destination)
    remote_reply(True)


def remote_job_dir(name: str) -> Path:
    return REMOTE_ROOT / "jobs" / name


def read_status(job_dir: Path) -> dict[str, Any]:
    status = job_dir / "status.json"
    return json.loads(status.read_text(encoding="utf-8")) if status.exists() else {"state": "missing"}


def write_status(job_dir: Path, state: dict[str, Any]) -> None:
    temporary = job_dir / "status.tmp"
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(job_dir / "status.json")


def remote_code(action: str, *args: Any) -> str:
    return f"import runpy\nrunpy.run_path({str(REMOTE_WORKER)!r})[{('remote_' + action)!r}](*{args!r})\n"


def completed_job(job_dir: Path, name: str, signature: str) -> dict[str, Any] | None:
    state = read_status(job_dir)
    if state.get("signature") != signature or state["state"] != "done":
        return None
    if name != PROVISION_JOB:
        try:
            artifacts = [sha256_file(path) for path in artifact_paths(job_dir, name)]
        except OSError:
            return None
        if state.get("artifact_sha256") != artifacts:
            return None
    return state


def remote_start(name: str, config: dict[str, Any], source_hash: str) -> None:
    import fcntl

    job_dir = remote_job_dir(name)
    job_dir.mkdir(parents=True, exist_ok=True)
    identity = (config, source_hash if name != PROVISION_JOB else None)
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    completed = completed_job(job_dir, name, signature)
    if completed:
        remote_reply(completed)
        return

    with (REMOTE_ROOT / "job.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            previous = read_status(job_dir)
            if previous.get("signature") == signature and previous["state"] == "running":
                remote_reply(previous)
            else:
                remote_reply({"state": "busy"})
            return
        completed = completed_job(job_dir, name, signature)
        if completed:
            remote_reply(completed)
            return
        state = {"state": "running", "signature": signature}
        write_status(job_dir, state)
        # Preserve the Colab kernel environment, including http_proxy, https_proxy and ALL_PROXY.
        env = os.environ.copy()
        no_proxy = [env.get("NO_PROXY", ""), env.get("no_proxy", ""), "127.0.0.1", "localhost", "::1"]
        env["NO_PROXY"] = env["no_proxy"] = ",".join(part for part in no_proxy if part)
        with (job_dir / "worker.log").open("w", encoding="utf-8") as log:
            subprocess.Popen(
                [sys.executable, "-u", "-c", remote_code("execute_job", name, config, source_hash, state)],
                cwd=REMOTE_ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock.fileno(),),
            )
    remote_reply(state)


def remote_execute_job(name: str, config: dict[str, Any], source_hash: str, state: dict[str, Any]) -> None:
    job_dir = remote_job_dir(name)
    try:
        if name == PROVISION_JOB:
            script = REMOTE_ROOT / SETUP_SCRIPT.name
            if sha256_file(script) != config["setup_sha256"]:
                raise ValueError("Setup script SHA-256 mismatch")
            subprocess.run([sys.executable, "-u", str(script)], check=True)
            if config["phi4"]:
                subprocess.run(["uv", "pip", "install", "--system", "peft", "backoff", "scipy", "sentencepiece"], check=True)
        else:
            try:
                sys.path.insert(0, str(REMOTE_ROOT / f"src-{source_hash}"))
                from mm_colab_bench.runner import execute_single_benchmark_run

                result, items = artifact_paths(job_dir, name)
                result.unlink(missing_ok=True)
                items.unlink(missing_ok=True)
                execute_single_benchmark_run(
                    config,
                    bundle_dir=str(REMOTE_BUNDLE),
                    results_dir=str(job_dir),
                    original_bundle_dir=ORIGINAL_BUNDLE_DIR,
                )
                validate_artifacts(config, result, items)
                state["artifact_sha256"] = [sha256_file(path) for path in (result, items)]
            finally:
                for model in Path("/root/.cache/huggingface/hub").glob("models--*"):
                    try:
                        if model.is_dir() and not model.is_symlink():
                            shutil.rmtree(model)
                        else:
                            model.unlink()
                    except OSError as exc:
                        state["cleanup_error"] = str(exc)
                        traceback.print_exc()
    except Exception:
        traceback.print_exc()
        write_status(job_dir, {**state, "state": "failed"})
    else:
        write_status(job_dir, {**state, "state": "done"})


def remote_status(name: str) -> None:
    import fcntl

    job_dir = remote_job_dir(name)
    state = read_status(job_dir)
    if state["state"] == "running":
        with (REMOTE_ROOT / "job.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                state = read_status(job_dir)
                if state["state"] == "running":
                    state["state"] = "failed"
                    state["reason"] = "Detached process exited without reporting completion"
    if state["state"] == "failed":
        log_path = job_dir / "worker.log"
        if log_path.exists():
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 4000))
                state["log"] = log.read().decode("utf-8", errors="replace")
    remote_reply(state)


def remote_artifacts(run_id: str) -> None:
    paths = artifact_paths(remote_job_dir(run_id), run_id)
    remote_reply([base64.b64encode(gzip.compress(path.read_bytes())).decode("ascii") for path in paths])


def source_member(item: tarfile.TarInfo) -> tarfile.TarInfo | None:
    if "__pycache__" in Path(item.name).parts:
        return None
    item.mtime = item.uid = item.gid = 0
    item.uname = item.gname = ""
    return item


class ColabWorker:
    def __init__(self, session: str, staging: Path) -> None:
        self.session = session
        self.staging = staging

    def command(self, args: list[str], timeout: int) -> str:
        from mm_colab_bench.orchestrator import run_colab_cmd

        # The shared CLI helper copies the local environment, including http_proxy, https_proxy and ALL_PROXY.
        for attempt in range(1, 4):
            try:
                result = run_colab_cmd([args[0], "-s", self.session, *args[1:]], timeout=timeout)
                if result.returncode == 0:
                    return result.stdout
                detail = (result.stdout + "\n" + result.stderr).strip()[-4000:]
            except subprocess.TimeoutExpired:
                detail = f"Colab CLI timed out after {timeout}s"
            if attempt < 3:
                time.sleep(3)
        raise RuntimeError(f"[{self.session}] colab {args[0]} failed: {detail}")

    def execute(self, code: str) -> str:
        script = self.staging / "colab_exec.py"
        script.write_text(code, encoding="utf-8")
        return self.command(["exec", "--timeout", "25", "-f", str(script)], timeout=45)

    def call(self, action: str, *args: Any) -> Any:
        output = self.execute(remote_code(action, *args))
        for line in output.splitlines():
            if line.startswith(REPLY_PREFIX):
                return json.loads(line[len(REPLY_PREFIX):])
        raise RuntimeError(f"[{self.session}] No {action} response from Colab")

    def upload(self, path: Path, remote: Path) -> None:
        self.command(["upload", str(path), str(remote)], timeout=120)

    def sync_inputs(self) -> str:
        if sha256_file(ARCHIVE) != ARCHIVE_SHA256:
            raise ValueError(f"Frozen bundle SHA-256 mismatch for {ARCHIVE}")
        self.execute(f"from pathlib import Path\nPath({str(REMOTE_ROOT)!r}).mkdir(parents=True, exist_ok=True)\n")
        self.upload(Path(__file__).resolve(), REMOTE_WORKER)
        self.upload(SETUP_SCRIPT, REMOTE_ROOT / SETUP_SCRIPT.name)

        part_count = 0
        if not self.call("has_bundle"):
            with ARCHIVE.open("rb") as archive:
                for index, chunk in enumerate(iter(lambda: archive.read(CHUNK_BYTES), b"")):
                    part = self.staging / f"bundle.{index:02d}.part"
                    part.write_bytes(chunk)
                    self.upload(part, REMOTE_ROOT / part.name)
                    part_count += 1
        self.call("prepare_bundle", part_count)

        source_archive = self.staging / "src.tar.gz"
        with source_archive.open("wb") as file, gzip.GzipFile(fileobj=file, mtime=0, filename="", mode="wb") as gz:
            with tarfile.open(fileobj=gz, mode="w") as archive:
                archive.add(REPO_ROOT / "src/mm_colab_bench", arcname="mm_colab_bench", filter=source_member)
        source_hash = sha256_file(source_archive)
        self.upload(source_archive, REMOTE_ROOT / f"src-{source_hash}.tar.gz")
        self.call("deploy_source", source_hash)
        return source_hash

    def run_job(self, name: str, config: dict[str, Any], source_hash: str) -> None:
        status = self.call("start", name, config, source_hash)
        if status["state"] == "busy":
            raise RuntimeError(f"[{self.session}] Another detached job owns the node")
        print(f"[{self.session}] {name} {status['state']}", flush=True)
        signature = status["signature"]
        deadline = time.monotonic() + 4 * 3600
        while status["state"] == "running" and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS)
            status = self.call("status", name)
            if status.get("signature") != signature:
                raise RuntimeError(f"[{self.session}] Detached job state changed unexpectedly for {name}")
        if status["state"] == "failed":
            detail = status.get("log") or status.get("reason") or "See the worker log on Colab"
            raise RemoteJobFailed(f"[{self.session}] {name} failed\n{detail}")
        if status["state"] != "done":
            raise RuntimeError(f"[{self.session}] {name} did not complete (state: {status['state']})")
        if status.get("cleanup_error"):
            print(f"[{self.session}] {name} cache cleanup failed: {status['cleanup_error']}", file=sys.stderr, flush=True)

    def collect(self, config: dict[str, Any], output: Path) -> None:
        run_id = config["run_id"]
        result, items = artifact_paths(output, run_id)
        with tempfile.TemporaryDirectory(dir=output) as staging:
            staging_dir = Path(staging)
            staged_result, staged_items = artifact_paths(staging_dir, run_id)
            for path, payload in zip((staged_result, staged_items), self.call("artifacts", run_id), strict=True):
                path.write_bytes(gzip.decompress(base64.b64decode(payload, validate=True)))
            validate_artifacts(config, staged_result, staged_items)
            # Publish the result JSON last, so a partial pair is never a resume candidate.
            if result.exists():
                result.replace(staging_dir / "previous.json")
            staged_items.replace(items)
            staged_result.replace(result)
        print(f"[{self.session}] Collected {run_id}", flush=True)


def run_worker(session: str, configs: list[dict[str, Any]], output: Path, skip_provision: bool) -> bool:
    output.mkdir(parents=True, exist_ok=True)
    pending = []
    for config in configs:
        run_id = config["run_id"]
        try:
            validate_artifacts(config, *artifact_paths(output, run_id))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pending.append(config)
        else:
            print(f"[{session}] Already collected {run_id}", flush=True)
    if not pending:
        return True

    with tempfile.TemporaryDirectory(prefix="colab-v2-") as staging:
        worker = ColabWorker(session, Path(staging))
        source_hash = worker.sync_inputs()
        if not skip_provision:
            phi4 = any("phi-4" in config["model_id"].lower() for config in configs)
            worker.run_job(PROVISION_JOB, {"setup_sha256": sha256_file(SETUP_SCRIPT), "phi4": phi4}, source_hash)
        succeeded = True
        for config in pending:
            try:
                worker.run_job(config["run_id"], config, source_hash)
            except RemoteJobFailed as exc:
                print(exc, file=sys.stderr, flush=True)
                succeeded = False
                continue
            worker.collect(config, output)
        return succeeded


def main() -> int:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from mm_colab_bench.config import V2_BENCHMARK_SPECS, V2_THROUGHPUT_ABLATION_SPECS

    specs = V2_BENCHMARK_SPECS | V2_THROUGHPUT_ABLATION_SPECS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="Name of an existing Colab session")
    parser.add_argument("--runs", required=True, help="Comma-separated V2 run IDs")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results_v2")
    parser.add_argument("--skip-provision", action="store_true", help="Use dependencies already installed on the node")
    args = parser.parse_args()
    run_ids = [run_id.strip() for run_id in args.runs.split(",")]
    if any(run_id not in specs for run_id in run_ids) or len(set(run_ids)) != len(run_ids):
        parser.error(f"Expected distinct V2 run IDs. Available runs: {', '.join(specs)}")
    output = args.out_dir.resolve()
    if output.is_relative_to(REPO_ROOT / "results"):
        parser.error("Use a V2 output directory outside the original results directory")
    try:
        return 0 if run_worker(args.session, [build_run_config(specs[run_id]) for run_id in run_ids], output, args.skip_provision) else 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
