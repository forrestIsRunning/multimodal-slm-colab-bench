"""Colab L4 Benchmark Orchestrator for Qwen4-35B-A3B across vLLM (W4A16 + Disk-PLE) & SGLang (FP8 + Paged Experts).

Executes on an active Colab `NVIDIA L4 24GB` session (`node_l4_q4_1`):
  1. `qwen4_35b_a3b_vllm_w4a16`:
     `JRamirez-UAB/Qwen4-35B-A3B-GPTQ-W4A16-g64-MTP-32-48GB` via vLLM nightly (`0.35.0rc1+`),
     Marlin W4A16 + NVMe disk-offloaded 20B PLE Engram table
     (`--engram-config '{"disk_offload":true}'`) + FP8 KV cache + FP8 QSA indexer + APC.
     The saved L4 benchmark used the fallback with 4 GB of CPU weight offload.
  2. `qwen4_35b_a3b_sglang_fp8_paged`:
     Official `Qwen/Qwen4-35B-A3B-FP8` checkpoint via SGLang (`PR #55182`),
     using Paged Experts (`--enable-paged-experts --paged-experts-enable-disk`) +
     Pinned-memory PLE embedding offload + RadixAttention.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mm_colab_bench.orchestrator import _colab_env, refresh_sessions, run_colab_cmd


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


QWEN4_SPECS: list[dict[str, Any]] = [
    {
        "run_id": "qwen4_35b_a3b_vllm_w4a16",
        "display_name": "Qwen4-35B-A3B (vLLM W4A16 · L4)",
        "family": "Qwen",
        "model_id": "JRamirez-UAB/Qwen4-35B-A3B-GPTQ-W4A16-g64-MTP-32-48GB",
        "arch_paradigm": "Hybrid GDN+QSA MoE + 20B Disk-Engram",
        "total_params_b": 35.0,
        "active_params_b": 3.0,
        "engine": "vllm",
        "vllm_bin": "/content/vllm_venv/bin/vllm",
        "quantization": None,
        "precision_label": "W4A16-GPTQ",
        "kv_cache_dtype": "fp8",
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.93,
        "supports_native_audio": False,
        "extra_server_args": [
            "--dtype",
            "bfloat16",
            "--enable-prefix-caching",
            "--disable-flashinfer-autotune",
            "--attention-config.indexer_kv_dtype",
            "fp8",
            "--engram-config",
            '{"disk_offload":true}',
            "--reasoning-parser",
            "qwen4",
            "--max-num-seqs",
            "16",
            "--max-num-batched-tokens",
            "2048",
            "--enforce-eager",
        ],
        "extra_chat_body": {"chat_template_kwargs": {"reasoning_effort": "low"}},
        "perf_concurrencies": [1, 4, 8, 16],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 10,
        "eval_max_tokens": 1536,
        "startup_timeout_s": 1800,
        "fallback_spec": {
            "run_id": "qwen4_35b_a3b_vllm_w4a16",
            "display_name": "Qwen4-35B-A3B (vLLM W4A16 · L4)",
            "family": "Qwen",
            "model_id": "JRamirez-UAB/Qwen4-35B-A3B-GPTQ-W4A16-g64-MTP-32-48GB",
            "arch_paradigm": "Hybrid GDN+QSA MoE + 20B Disk-Engram",
            "total_params_b": 35.0,
            "active_params_b": 3.0,
            "engine": "vllm",
            "vllm_bin": "/content/vllm_venv/bin/vllm",
            "quantization": None,
            "precision_label": "W4A16-GPTQ",
            "kv_cache_dtype": "fp8",
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.90,
            "supports_native_audio": False,
            "extra_server_args": [
                "--dtype",
                "bfloat16",
                "--cpu-offload-gb",
                "4",
                "--enable-prefix-caching",
                "--disable-flashinfer-autotune",
                "--attention-config.indexer_kv_dtype",
                "fp8",
                "--engram-config",
                '{"disk_offload":true}',
                "--reasoning-parser",
                "qwen4",
                "--max-num-seqs",
                "8",
                "--max-num-batched-tokens",
                "2048",
                "--enforce-eager",
            ],
            "extra_chat_body": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "perf_concurrencies": [1, 4, 8, 16],
            "perf_resolutions": [384, 768, 1280],
            "eval_concurrency": 8,
            "eval_max_tokens": 1536,
            "startup_timeout_s": 1800,
        },
    },
    {
        "run_id": "qwen4_35b_a3b_sglang_fp8_paged",
        "display_name": "Qwen4-35B-A3B (SGLang FP8-Paged · L4)",
        "family": "Qwen",
        "model_id": "Qwen/Qwen4-35B-A3B-FP8",
        "arch_paradigm": "Hybrid GDN+QSA MoE + Paged-Experts + Pinned-PLE",
        "total_params_b": 35.0,
        "active_params_b": 3.0,
        "engine": "sglang",
        "python_bin": "/content/sgl_venv/bin/python",
        "server_cwd": "/tmp",
        "quantization": None,
        "precision_label": "FP8-Paged",
        "kv_cache_dtype": "fp8_e4m3",
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.84,
        "supports_native_audio": False,
        "extra_server_args": [
            "--qsa-indexer-dtype",
            "bfloat16",
            "--ple-offload-embedding",
            "--ple-offload-backend",
            "pinned",
            "--enable-paged-experts",
            "--paged-experts-enable-disk",
            "--paged-experts-host-memory-gb",
            "18",
            "--disable-prefill-cuda-graph",
            "--max-running-requests",
            "8",
            "--reasoning-parser",
            "qwen4",
        ],
        "extra_chat_body": {"chat_template_kwargs": {"reasoning_effort": "low"}},
        "perf_concurrencies": [1, 4, 8, 16],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 8,
        "eval_max_tokens": 1536,
        "eval_request_timeout_s": 420,
        "startup_timeout_s": 1800,
        "fallback_spec": {
            "run_id": "qwen4_35b_a3b_sglang_fp8_paged",
            "display_name": "Qwen4-35B-A3B (SGLang FP8-Paged · L4)",
            "family": "Qwen",
            "model_id": "Qwen/Qwen4-35B-A3B-FP8",
            "arch_paradigm": "Hybrid GDN+QSA MoE + Paged-Experts + Pinned-PLE",
            "total_params_b": 35.0,
            "active_params_b": 3.0,
            "engine": "sglang",
            "python_bin": "/content/sgl_venv/bin/python",
            "server_cwd": "/tmp",
            "quantization": None,
            "precision_label": "FP8-Paged",
            "kv_cache_dtype": "fp8_e4m3",
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.80,
            "supports_native_audio": False,
            "extra_server_args": [
                "--qsa-indexer-dtype",
                "bfloat16",
                "--ple-offload-embedding",
                "--ple-offload-backend",
                "pinned",
                "--enable-paged-experts",
                "--paged-experts-enable-disk",
                "--paged-experts-host-memory-gb",
                "14",
                "--paged-experts-num-resident",
                "16",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--max-running-requests",
                "8",
                "--reasoning-parser",
                "qwen4",
            ],
            "extra_chat_body": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "perf_concurrencies": [1, 4, 8, 16],
            "perf_resolutions": [384, 768, 1280],
            "eval_concurrency": 8,
            "eval_max_tokens": 1536,
            "eval_request_timeout_s": 420,
            "startup_timeout_s": 1800,
        },
    },
]


def _extract_inline_block(log_text: str, begin_tag: str, end_tag: str) -> str | None:
    if begin_tag in log_text and end_tag in log_text:
        chunk = log_text.split(begin_tag, 1)[1].split(end_tag, 1)[0].strip()
        if chunk:
            return chunk
    return None


def reclaim_remote_hf_cache(session_name: str, pattern: str) -> None:
    code = (
        "import glob, shutil, subprocess\n"
        f"for p in glob.glob('/root/.cache/huggingface/hub/{pattern}'):\n"
        "    print('Removing cached checkpoint:', p)\n"
        "    shutil.rmtree(p, ignore_errors=True)\n"
        "print(subprocess.check_output(['df', '-h', '/content']).decode().strip())\n"
    )
    proc = subprocess.run(
        ["colab", "exec", "-s", session_name, "--timeout", "60"],
        input=code,
        capture_output=True,
        text=True,
        env=_colab_env(),
    )
    log(f"[{session_name}] Disk cleanup: {(proc.stdout + proc.stderr).strip()}")


def run_one_spec(session_name: str, spec: dict[str, Any]) -> bool:
    results_dir = REPO_ROOT / "results"
    logs_dir = results_dir / "logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    run_id = spec["run_id"]
    local_json = results_dir / f"{run_id}.json"
    local_items_jsonl = results_dir / f"{run_id}_items.jsonl"
    if local_json.exists() and local_items_jsonl.exists():
        log(f"[{session_name}] SKIP {run_id} (already exists locally)")
        return True

    log(f"[{session_name}] >>> START {run_id} ({spec['model_id']} via {spec['engine']})")
    spec_str = json.dumps(spec, separators=(",", ":"))
    run_log_path = logs_dir / f"{run_id}.log"

    for attempt in range(2):
        t0 = time.time()
        saw_conn_lost = False
        with open(run_log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                [
                    "colab",
                    "exec",
                    "-s",
                    session_name,
                    "--timeout",
                    "0",
                    "--env",
                    f"BENCH_SPEC_JSON={spec_str}",
                    "-f",
                    str(REPO_ROOT / "scripts" / "run_remote_job.py"),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=_colab_env(),
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                if any(k in line for k in ("[runner]", "Error", "RuntimeError", "TimeoutError", "Paged experts")):
                    log(f"[{session_name}:{run_id}] {line.strip()}")
                if "RuntimeError: Connection was lost." in line:
                    saw_conn_lost = True
                    proc.kill()
                    break
            rc = proc.wait()

        elapsed = time.time() - t0
        full_log = run_log_path.read_text(encoding="utf-8", errors="ignore")
        inline_json = _extract_inline_block(
            full_log, f"===BEGIN_RESULT_JSON:{run_id}===", f"===END_RESULT_JSON:{run_id}==="
        )
        inline_items_b64 = _extract_inline_block(
            full_log, f"===BEGIN_ITEMS_GZ_B64:{run_id}===", f"===END_ITEMS_GZ_B64:{run_id}==="
        )
        if inline_json:
            parsed_obj = json.loads(inline_json)
            local_json.write_text(json.dumps(parsed_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        if inline_items_b64:
            raw_items = gzip.decompress(base64.b64decode(inline_items_b64))
            local_items_jsonl.write_bytes(raw_items)

        if (rc == 0 and not saw_conn_lost) or local_json.exists():
            if not local_json.exists():
                run_colab_cmd(["download", "-s", session_name, f"/content/results/{run_id}.json", str(local_json)], timeout=120)
            if not local_items_jsonl.exists():
                run_colab_cmd(
                    ["download", "-s", session_name, f"/content/results/{run_id}_items.jsonl", str(local_items_jsonl)],
                    timeout=120,
                )
            if local_json.exists() and local_items_jsonl.exists():
                log(f"[{session_name}] <<< DONE {run_id} in {elapsed:.1f}s!")
                return True

        tail = full_log[-1200:]
        log(f"[{session_name}] WARN {run_id} attempt {attempt + 1} failed (rc={rc}):\n{tail[-500:]}")
        if saw_conn_lost or "Connection was lost" in tail or "401" in tail:
            log(f"[{session_name}] WebSocket token rotated while remote job may still be running; polling /content/results/{run_id}.json...")
            for _poll in range(36):
                time.sleep(60)
                refresh_sessions()
                result_download = run_colab_cmd(
                    ["download", "-s", session_name, f"/content/results/{run_id}.json", str(local_json)],
                    timeout=120,
                )
                if result_download.returncode == 0 and local_json.exists():
                    items_download = run_colab_cmd(
                        ["download", "-s", session_name, f"/content/results/{run_id}_items.jsonl", str(local_items_jsonl)],
                        timeout=120,
                    )
                    if items_download.returncode == 0 and local_items_jsonl.exists():
                        log(f"[{session_name}] <<< RECOVERED {run_id} after WebSocket rotation!")
                        return True
            refresh_sessions()
            run_colab_cmd(["restart-kernel", "-s", session_name], timeout=60)
            time.sleep(4)
            run_colab_cmd(
                ["exec", "-s", session_name, "--timeout", "60", "-f", str(REPO_ROOT / "scripts" / "unpack_remote.py")],
                timeout=90,
            )
            time.sleep(2)
        else:
            break

    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", "-s", default="node_l4_q4_1")
    parser.add_argument("--only", default="", help="Optional substring filter on run_id")
    args = parser.parse_args()

    refresh_sessions()
    time.sleep(2)
    results: dict[str, bool] = {}
    for idx, spec in enumerate(QWEN4_SPECS):
        rid = spec["run_id"]
        if args.only and args.only not in rid:
            continue
        ok = run_one_spec(args.session, spec)
        results[rid] = ok
        # Reclaim first checkpoint's ~60 GiB HF cache before downloading second ~56 GiB checkpoint
        if idx == 0 and ok and not args.only:
            reclaim_remote_hf_cache(args.session, "models--JRamirez-UAB*")

    print(json.dumps(results, indent=2))
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
