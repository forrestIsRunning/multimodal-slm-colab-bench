"""End-to-End Remote Serving + Dual-Track Benchmark Runner for Google Colab VMs.

Lifecycle per run:
  1. Reclaim any lingering vLLM / SGLang GPU processes and verify clean VRAM baseline.
  2. Start vLLM (`vllm serve`) or SGLang (`python3 -m sglang.launch_server`) on `127.0.0.1:30000`.
  3. Wait for `/health` & `/v1/models` readiness and record cold-start + static VRAM footprint.
  4. Execute Track A: Serving Performance Suite (Concurrency 1/4/8/16, Resolution 384/768/1280, Prefix Cache).
  5. Execute Track B: Unified 6-Dimension Multimodal Capability Evaluation (150 items + Bootstrap 95% CIs).
  6. Tear down server process cleanly and persist `/content/results/<run_id>.json`.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from mm_colab_bench.config import DEFAULT_EVAL_MAX_TOKENS
from mm_colab_bench.evaluator import evaluate_model_on_bundle
from mm_colab_bench.perf_bench import query_gpu_memory_mib, run_serving_benchmark_suite


os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")


def _run_coro_sync(coro: Any) -> Any:
    """Execute an async coroutine safely even inside an active IPython/Jupyter event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def detect_gpu_info() -> dict[str, Any]:
    try:
        out = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
            .strip()
            .splitlines()[0]
        )
        name, mem_mib, drv, ccap = [x.strip() for x in out.split(",")]
        return {
            "gpu_name": name,
            "vram_total_mib": float(mem_mib),
            "driver_version": drv,
            "compute_capability": float(ccap),
        }
    except Exception as exc:
        return {
            "gpu_name": "unknown",
            "vram_total_mib": 0.0,
            "driver_version": "",
            "compute_capability": 0.0,
            "error": str(exc),
        }


def cleanup_gpu_processes() -> None:
    """Kill any leftover vLLM/SGLang processes and wait until GPU VRAM is released."""
    for pat in ("vllm.entrypoints", "vllm serve", "sglang.launch_server", "sglang::", "VLLM::EngineCore"):
        subprocess.run(["pkill", "-9", "-f", pat], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2.0)
    for _ in range(10):
        mem = query_gpu_memory_mib()
        if mem.get("vram_used_mib", 0.0) < 1000.0:
            break
        time.sleep(1.5)


def build_server_cmd(run_cfg: dict[str, Any], gpu_info: dict[str, Any], port: int = 30000) -> list[str]:
    engine = run_cfg["engine"]
    model_id = run_cfg["model_id"]
    max_len = int(run_cfg.get("max_model_len", 8192))
    mem_frac = float(run_cfg.get("gpu_memory_utilization", 0.88))
    quant = run_cfg.get("quantization")
    kv_dtype = run_cfg.get("kv_cache_dtype", "auto")
    ccap = float(gpu_info.get("compute_capability", 8.9))
    is_turing_or_older = ccap > 0.0 and ccap < 8.0
    extra_server_args = [arg for arg in run_cfg.get("extra_server_args", []) if arg != "--trust-remote-code"]

    if engine == "vllm":
        vllm_bin = str(run_cfg.get("vllm_bin", "vllm"))
        cmd = [
            vllm_bin,
            "serve",
            model_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-model-len",
            str(max_len),
            "--gpu-memory-utilization",
            str(mem_frac),
            "--trust-remote-code",
        ]
        if is_turing_or_older and not any(arg == "--dtype" or arg.startswith("--dtype=") for arg in extra_server_args):
            # T4 (sm_75) lacks native BF16.
            cmd.extend(["--dtype", "float16"])
        if quant:
            cmd.extend(["--quantization", str(quant)])
        if kv_dtype and kv_dtype != "auto" and not is_turing_or_older:
            cmd.extend(["--kv-cache-dtype", str(kv_dtype)])

        if not run_cfg.get("omit_limit_mm_per_prompt", False):
            mm_limits: dict[str, int] = {"image": int(run_cfg.get("max_images_per_prompt", 6))}
            if run_cfg.get("supports_native_audio"):
                mm_limits["audio"] = 1
            cmd.extend(["--limit-mm-per-prompt", json.dumps(mm_limits)])
        cmd.extend(extra_server_args)
        return cmd

    if engine == "sglang":
        py_bin = str(run_cfg.get("python_bin", "python3"))
        cmd = [
            py_bin,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--context-length",
            str(max_len),
            "--mem-fraction-static",
            str(mem_frac),
            "--trust-remote-code",
        ]
        if is_turing_or_older:
            cmd.extend(["--dtype", "float16"])
        if quant:
            cmd.extend(["--quantization", str(quant)])
        if kv_dtype and kv_dtype != "auto" and not is_turing_or_older:
            cmd.extend(["--kv-cache-dtype", str(kv_dtype)])
        cmd.extend(extra_server_args)
        return cmd

    raise ValueError(f"Unsupported engine: {engine}")


def wait_for_server_ready(proc: subprocess.Popen[Any], log_path: Path, port: int = 30000, timeout_s: int = 600) -> float:
    t0 = time.perf_counter()
    last_print = 0.0
    while (time.perf_counter() - t0) < timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"Server exited early with code {proc.returncode}.\n--- server.log tail ---\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2.5) as resp:
                if resp.status == 200:
                    return time.perf_counter() - t0
        except Exception:
            pass
        elapsed = time.perf_counter() - t0
        if elapsed - last_print >= 15.0:
            last_print = elapsed
            mem = query_gpu_memory_mib()
            print(
                f"[runner] Waiting for server ({elapsed:.0f}s elapsed, VRAM={mem.get('vram_used_mib', 0):.0f} MiB)...",
                flush=True,
            )
        time.sleep(2.5)

    tail = log_path.read_text(encoding="utf-8", errors="ignore")[-3000:] if log_path.exists() else ""
    raise TimeoutError(f"Server did not become ready within {timeout_s}s.\n--- server.log tail ---\n{tail}")


def execute_single_benchmark_run(
    run_cfg: dict[str, Any],
    bundle_dir: str = "/content/eval_bundle",
    results_dir: str = "/content/results",
    port: int = 30000,
    *,
    original_bundle_dir: str | None = None,
) -> dict[str, Any]:
    run_id = run_cfg["run_id"]
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_json = out_dir / f"{run_id}.json"
    items_jsonl = out_dir / f"{run_id}_items.jsonl"
    log_path = out_dir / f"{run_id}_server.log"

    manifest_path = Path(bundle_dir) / "manifest.json"
    expected_manifest = run_cfg.get("bundle_manifest_sha256")
    if expected_manifest and hashlib.sha256(manifest_path.read_bytes()).hexdigest() != expected_manifest:
        raise ValueError(f"{manifest_path} does not match the frozen benchmark manifest")

    cleanup_gpu_processes()
    gpu_info = detect_gpu_info()
    idle_mem = query_gpu_memory_mib()

    cmd = build_server_cmd(run_cfg, gpu_info, port=port)
    print(f"[runner] === Starting {run_id} on {gpu_info.get('gpu_name')} ===", flush=True)
    print(f"[runner] CMD: {' '.join(cmd)}", flush=True)

    log_f = open(log_path, "w", encoding="utf-8")
    proc_env = os.environ.copy()
    for ek, ev in (run_cfg.get("server_env") or {}).items():
        proc_env[str(ek)] = str(ev)
    server_cwd = run_cfg.get("server_cwd")
    if server_cwd:
        Path(server_cwd).mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
        env=proc_env,
        cwd=server_cwd,
    )

    try:
        startup_s = wait_for_server_ready(proc, log_path, port=port, timeout_s=int(run_cfg.get("startup_timeout_s", 600)))
        ready_mem = query_gpu_memory_mib()
        print(
            f"[runner] READY in {startup_s:.1f}s | Loaded VRAM: {ready_mem.get('vram_used_mib'):.0f} / "
            f"{ready_mem.get('vram_total_mib'):.0f} MiB",
            flush=True,
        )

        base_url = f"http://127.0.0.1:{port}/v1"
        model_id = run_cfg["model_id"]
        extra_body = run_cfg.get("extra_chat_body") or None

        # Track A: Serving Performance
        concs = tuple(run_cfg.get("perf_concurrencies", [1, 4, 8, 16]))
        resolutions = tuple(run_cfg.get("perf_resolutions", [384, 768, 1280]))
        print(f"[runner] Running Track A (Serving Performance: conc={concs}, res={resolutions})...", flush=True)
        perf_data = _run_coro_sync(
            run_serving_benchmark_suite(
                base_url=base_url,
                model=model_id,
                concurrencies=concs,
                resolutions=resolutions,
                max_tokens=int(run_cfg.get("perf_max_tokens", 96)),
                extra_body=extra_body,
            )
        )
        stages = perf_data.get("stages", [])
        if stages and all(int(s.get("num_ok", 0)) == 0 for s in stages):
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-50:])
            raise RuntimeError(
                f"Track A had 0 successful requests (server crashed during inference).\n--- server.log tail ---\n{tail}"
            )

        # Track B: 6-Dimension Capability Evaluation
        cap_data: dict[str, Any] | None = None
        if not run_cfg.get("skip_capability_eval", False):
            bundle = json.loads(manifest_path.read_text(encoding="utf-8"))
            if original_bundle_dir is not None:
                # Retain the frozen manifest bytes while using a separate extracted bundle.
                for item in bundle["items"]:
                    item["media_paths"] = [
                        str(Path(bundle_dir) / Path(path).relative_to(original_bundle_dir))
                        for path in item["media_paths"]
                    ]
            wt_path = Path(bundle_dir) / "whisper_transcripts.json"
            whisper_map = (
                json.loads(wt_path.read_text(encoding="utf-8")).get("transcripts", {})
                if wt_path.exists()
                else None
            )
            eval_conc = int(run_cfg.get("eval_concurrency", 8))
            eval_max_toks = int(run_cfg.get("eval_max_tokens", DEFAULT_EVAL_MAX_TOKENS))
            print(
                f"[runner] Running Track B (6-Dim Capability Eval: {bundle['total_items']} items, conc={eval_conc})...",
                flush=True,
            )
            cap_data = _run_coro_sync(
                evaluate_model_on_bundle(
                    base_url=base_url,
                    model=model_id,
                    bundle=bundle,
                    output_jsonl=items_jsonl,
                    concurrency=eval_conc,
                    max_tokens=eval_max_toks,
                    extra_body=extra_body,
                    whisper_transcripts=whisper_map,
                    supports_native_audio=run_cfg.get("supports_native_audio"),
                    request_timeout_s=int(run_cfg.get("eval_request_timeout_s", 420)),
                )
            )
            print(
                f"[runner] Capability Eval Complete | 5-Dim Avg={cap_data['macro_avg_5dim_vision_video_gui']}% | "
                f"6-Dim Omni Avg={cap_data['macro_avg_6dim_full_omni']}%",
                flush=True,
            )
        else:
            items_jsonl.write_text("", encoding="utf-8")

        ending_mem = query_gpu_memory_mib()
        peak_vram_mib = max(sample.get("vram_used_mib", 0.0) for sample in [ready_mem, *stages, ending_mem])
        full_record = {
            "run_id": run_id,
            "run_config": run_cfg,
            "hardware": gpu_info,
            "cold_start_seconds": round(startup_s, 2),
            "vram_idle_mib": idle_mem.get("vram_used_mib", 0.0),
            "vram_ready_mib": ready_mem.get("vram_used_mib", 0.0),
            "vram_peak_mib": peak_vram_mib,
            "vram_total_mib": gpu_info.get("vram_total_mib", 0.0),
            "serving_performance": perf_data,
            "capability_evaluation": cap_data,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        result_json.write_text(json.dumps(full_record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[runner] Saved unified artifact -> {result_json}", flush=True)
        return full_record

    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_f.close()
        cleanup_gpu_processes()
