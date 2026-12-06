"""Master Concurrent Fleet Benchmark Runner across 3 Live Google Colab GPU Sessions.

Executes concurrently across:
  - `node_l4_1` (NVIDIA L4 24GB Ada sm_89 #1):
      1. Qwen3-VL-8B-Instruct (vLLM FP8 + FP8 KV Cache + APC)
      2. Gemma-4-12B-it (vLLM FP8 — Unified Encoder-Free Omni w/ Native Audio!)
      3. Kimi-VL-A3B-Thinking-2506 (vLLM FP8 — 16.4B Total / 2.8B Active MoE + CoT)
      4. Qwen3-VL-8B-Instruct (vLLM BF16 — Unquantized Precision Baseline on L4!)
  - `node_l4_2` (NVIDIA L4 24GB Ada sm_89 #2):
      5. Qwen3-VL-8B-Instruct (SGLang FP8 + RadixAttention — Direct Engine Duel vs #1!)
      6. Qwen3.5-9B (vLLM FP8 — Hybrid Gated-DeltaNet + Attention)
      7. MiniCPM-o-2.6 (vLLM FP8/BF16 — 8.1B Omni Vision+Video+Native Audio!)
  - `node_t4_1` (NVIDIA T4 16GB Turing sm_75 — Free-Tier Cross-Hardware Comparison):
      8. Qwen3-VL-8B-Instruct-AWQ (vLLM AWQ-INT4 float16)
      9. Qwen3.5-9B-AWQ (vLLM AWQ-INT4 float16)
     10. MiniCPM-V-4.5-AWQ (vLLM AWQ-INT4 float16 — 96x 3D-Resampler Video Compression)
"""

from __future__ import annotations

import base64
import concurrent.futures
import gzip
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mm_colab_bench.orchestrator import _colab_env, refresh_sessions, run_colab_cmd


PRINT_LOCK = threading.Lock()


def log(msg: str) -> None:
    with PRINT_LOCK:
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] {msg}", flush=True)


L4_NODE1_QUEUE: list[dict[str, Any]] = [
    {
        "run_id": "qwen3_vl_8b_vllm_fp8",
        "display_name": "Qwen3-VL-8B (vLLM FP8 · L4)",
        "family": "Qwen",
        "model_id": "Qwen/Qwen3-VL-8B-Instruct-FP8",
        "arch_paradigm": "Dense Early-Fusion + DeepStack + MRoPE",
        "total_params_b": 8.77,
        "active_params_b": 8.77,
        "engine": "vllm",
        "quantization": None,
        "precision_label": "FP8",
        "kv_cache_dtype": "fp8",
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.88,
        "supports_native_audio": False,
        "extra_server_args": ["--enable-prefix-caching"],
        "perf_concurrencies": [1, 4, 8, 16],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 10,
        "eval_max_tokens": 512,
    },
    {
        "run_id": "gemma4_12b_vllm_fp8",
        "display_name": "Gemma-4-12B-it (vLLM FP8 · L4)",
        "family": "Gemma",
        "model_id": "RedHatAI/gemma-4-12B-it-FP8-Dynamic",
        "arch_paradigm": "Unified Encoder-Free Omni (Img+Vid+Aud)",
        "total_params_b": 11.96,
        "active_params_b": 11.96,
        "engine": "vllm",
        "quantization": None,
        "precision_label": "FP8-Dynamic",
        "kv_cache_dtype": "auto",
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.90,
        "supports_native_audio": True,
        "extra_server_args": ["--enable-prefix-caching"],
        "perf_concurrencies": [1, 4, 8, 16],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 8,
        "eval_max_tokens": 1024,
        "startup_timeout_s": 720,
    },
    {
        "run_id": "kimi_vl_a3b_vllm_fp8",
        "display_name": "Kimi-VL-A3B-16B (vLLM FP8 · L4)",
        "family": "Kimi",
        "model_id": "moonshotai/Kimi-VL-A3B-Thinking-2506",
        "arch_paradigm": "Sparse MoE (16.4B / 2.8B Active) + MoonViT",
        "total_params_b": 16.41,
        "active_params_b": 2.80,
        "engine": "vllm",
        "quantization": "fp8",
        "precision_label": "FP8-Online",
        "kv_cache_dtype": "auto",
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.90,
        "supports_native_audio": False,
        "extra_server_args": ["--enable-prefix-caching"],
        "perf_concurrencies": [1, 4, 8, 16],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 10,
        "eval_max_tokens": 1536,
        "startup_timeout_s": 900,
        "fallback_spec": {
            "run_id": "kimi_vl_a3b_vllm_fp8",
            "display_name": "Kimi-VL-A3B-16B (vLLM BnB-INT4 · L4)",
            "family": "Kimi",
            "model_id": "moonshotai/Kimi-VL-A3B-Thinking-2506",
            "arch_paradigm": "Sparse MoE (16.4B / 2.8B Active) + MoonViT",
            "total_params_b": 16.41,
            "active_params_b": 2.80,
            "engine": "vllm",
            "quantization": "bitsandbytes",
            "precision_label": "BnB-INT4",
            "kv_cache_dtype": "auto",
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.90,
            "supports_native_audio": False,
            "extra_server_args": ["--enable-prefix-caching", "--load-format", "bitsandbytes", "--enforce-eager"],
            "perf_concurrencies": [1, 4, 8, 16],
            "perf_resolutions": [384, 768, 1280],
            "eval_concurrency": 8,
            "eval_max_tokens": 1536,
            "startup_timeout_s": 900,
        },
    },
    {
        "run_id": "qwen3_vl_8b_vllm_bf16",
        "display_name": "Qwen3-VL-8B (vLLM BF16 · L4)",
        "family": "Qwen",
        "model_id": "Qwen/Qwen3-VL-8B-Instruct",
        "arch_paradigm": "Dense Early-Fusion (Unquantized Baseline)",
        "total_params_b": 8.77,
        "active_params_b": 8.77,
        "engine": "vllm",
        "quantization": None,
        "precision_label": "BF16",
        "kv_cache_dtype": "auto",
        "max_model_len": 6144,
        "gpu_memory_utilization": 0.92,
        "supports_native_audio": False,
        "extra_server_args": ["--enable-prefix-caching", "--enforce-eager"],
        "perf_concurrencies": [1, 4, 8, 16],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 8,
        "eval_max_tokens": 512,
        "startup_timeout_s": 720,
    },
]

L4_NODE2_QUEUE: list[dict[str, Any]] = [
    {
        "run_id": "qwen3_vl_8b_sglang_fp8",
        "display_name": "Qwen3-VL-8B (SGLang FP8 · L4)",
        "family": "Qwen",
        "model_id": "Qwen/Qwen3-VL-8B-Instruct-FP8",
        "arch_paradigm": "Dense Early-Fusion + RadixAttention",
        "total_params_b": 8.77,
        "active_params_b": 8.77,
        "engine": "sglang",
        "python_bin": "/content/sgl_venv/bin/python",
        "quantization": None,
        "precision_label": "FP8",
        "kv_cache_dtype": "fp8_e4m3",
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.84,
        "supports_native_audio": False,
        "extra_server_args": [],
        "perf_concurrencies": [1, 4, 8, 16],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 10,
        "eval_max_tokens": 512,
        "startup_timeout_s": 720,
    },
    {
        "run_id": "qwen35_9b_vllm_fp8",
        "display_name": "Qwen3.5-9B (vLLM FP8 · L4)",
        "family": "Qwen",
        "model_id": "RedHatAI/Qwen3.5-9B-FP8-dynamic",
        "arch_paradigm": "Hybrid Gated-DeltaNet + Attention",
        "total_params_b": 9.65,
        "active_params_b": 9.65,
        "engine": "vllm",
        "quantization": None,
        "precision_label": "FP8-Dynamic",
        "kv_cache_dtype": "auto",
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.88,
        "supports_native_audio": False,
        "extra_server_args": ["--enable-prefix-caching"],
        "extra_chat_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "perf_concurrencies": [1, 4, 8, 16],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 10,
        "eval_max_tokens": 512,
        "startup_timeout_s": 720,
    },
    {
        "run_id": "minicpm_o26_8b_vllm_fp8",
        "display_name": "MiniCPM-o-2.6-8B (vLLM FP8 · L4)",
        "family": "MiniCPM",
        "model_id": "openbmb/MiniCPM-o-2_6",
        "arch_paradigm": "Omni End-to-End (Vision + Video + Audio)",
        "total_params_b": 8.10,
        "active_params_b": 8.10,
        "engine": "vllm",
        "quantization": "fp8",
        "precision_label": "FP8-Online",
        "kv_cache_dtype": "auto",
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.88,
        "supports_native_audio": True,
        "extra_server_args": ["--enable-prefix-caching"],
        "perf_concurrencies": [1, 4, 8, 16],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 8,
        "eval_max_tokens": 512,
        "startup_timeout_s": 720,
        "fallback_spec": {
            "run_id": "minicpm_o26_8b_vllm_fp8",
            "display_name": "MiniCPM-o-2.6-8B (vLLM BF16 · L4)",
            "family": "MiniCPM",
            "model_id": "openbmb/MiniCPM-o-2_6",
            "arch_paradigm": "Omni End-to-End (Vision + Video + Audio)",
            "total_params_b": 8.10,
            "active_params_b": 8.10,
            "engine": "vllm",
            "quantization": None,
            "precision_label": "BF16",
            "kv_cache_dtype": "auto",
            "max_model_len": 6144,
            "gpu_memory_utilization": 0.90,
            "supports_native_audio": True,
            "extra_server_args": ["--enable-prefix-caching", "--enforce-eager"],
            "perf_concurrencies": [1, 4, 8, 16],
            "perf_resolutions": [384, 768, 1280],
            "eval_concurrency": 8,
            "eval_max_tokens": 512,
            "startup_timeout_s": 720,
        },
    },
]

T4_NODE_QUEUE: list[dict[str, Any]] = [
    {
        "run_id": "qwen3_vl_8b_vllm_awq_t4",
        "display_name": "Qwen3-VL-8B (vLLM AWQ-INT4 · T4)",
        "family": "Qwen",
        "model_id": "OpenTensorLab/Qwen3-VL-8B-Instruct-W4A16-AutoRound-AWQ",
        "arch_paradigm": "Dense Early-Fusion (T4 Free-Tier INT4)",
        "total_params_b": 8.77,
        "active_params_b": 8.77,
        "engine": "vllm",
        "quantization": None,
        "precision_label": "AWQ-INT4",
        "max_model_len": 6144,
        "gpu_memory_utilization": 0.88,
        "supports_native_audio": False,
        "extra_server_args": ["--enforce-eager", "--max-num-seqs", "8"],
        "perf_concurrencies": [1, 4, 8],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 6,
        "eval_max_tokens": 512,
        "startup_timeout_s": 720,
    },
    {
        "run_id": "minicpm_v45_8b_vllm_awq_t4",
        "display_name": "MiniCPM-V-4.5-8B (vLLM AWQ-INT4 · T4)",
        "family": "MiniCPM",
        "model_id": "openbmb/MiniCPM-V-4_5-AWQ",
        "arch_paradigm": "Dense + 3D-Resampler 96x Video Compression",
        "total_params_b": 8.70,
        "active_params_b": 8.70,
        "engine": "vllm",
        "quantization": None,
        "precision_label": "AWQ-INT4",
        "max_model_len": 6144,
        "gpu_memory_utilization": 0.88,
        "supports_native_audio": False,
        "extra_server_args": ["--enforce-eager", "--max-num-seqs", "8"],
        "perf_concurrencies": [1, 4, 8],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 6,
        "eval_max_tokens": 512,
        "startup_timeout_s": 720,
    },
    {
        "run_id": "qwen35_9b_vllm_awq_t4",
        "display_name": "Qwen3.5-9B (vLLM AWQ-INT4 · T4)",
        "family": "Qwen",
        "model_id": "QuantTrio/Qwen3.5-9B-AWQ",
        "arch_paradigm": "Hybrid Gated-DeltaNet (T4 Free-Tier INT4)",
        "total_params_b": 9.65,
        "active_params_b": 9.65,
        "engine": "vllm",
        "quantization": None,
        "precision_label": "AWQ-INT4",
        "max_model_len": 6144,
        "gpu_memory_utilization": 0.88,
        "supports_native_audio": False,
        "extra_server_args": ["--enforce-eager", "--max-num-seqs", "8"],
        "extra_chat_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "perf_concurrencies": [1, 4, 8],
        "perf_resolutions": [384, 768, 1280],
        "eval_concurrency": 6,
        "eval_max_tokens": 512,
        "startup_timeout_s": 720,
    },
]


def _isolated_config_path(session_name: str) -> str:
    src = Path(os.path.expanduser("~/.config/colab-cli/sessions.json"))
    dst_dir = REPO_ROOT / ".colab_state"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"state_{session_name}.json"
    if src.exists():
        shutil.copy2(src, dst)
    return str(dst)


def _extract_inline_block(log_text: str, begin_tag: str, end_tag: str) -> str | None:
    if begin_tag in log_text and end_tag in log_text:
        chunk = log_text.split(begin_tag, 1)[1].split(end_tag, 1)[0].strip()
        if chunk:
            return chunk
    return None


def run_queue_on_node(session_name: str, specs: list[dict[str, Any]], stagger_s: float = 0.0) -> dict[str, str]:
    if stagger_s > 0:
        time.sleep(stagger_s)
    results_dir = REPO_ROOT / "results"
    logs_dir = results_dir / "logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    statuses: dict[str, str] = {}
    cfg_file = _isolated_config_path(session_name)

    for spec in specs:
        run_id = spec["run_id"]
        local_json = results_dir / f"{run_id}.json"
        if local_json.exists():
            log(f"[{session_name}] SKIP {run_id} (already exists at {local_json.name})")
            statuses[run_id] = "cached"
            continue

        log(f"[{session_name}] >>> START {run_id} ({spec['model_id']} via {spec['engine']})")
        spec_str = json.dumps(spec, separators=(",", ":"))
        run_log_path = logs_dir / f"{run_id}.log"

        success = False
        for attempt in range(2):
            t0 = time.time()
            saw_conn_lost = False
            with open(run_log_path, "w", encoding="utf-8") as lf:
                proc = subprocess.Popen(
                    [
                        "colab",
                        "--config",
                        cfg_file,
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
                    if any(k in line for k in ("[runner]", "Error", "RuntimeError", "TimeoutError")):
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
            local_items_jsonl = results_dir / f"{run_id}_items.jsonl"

            if inline_json:
                parsed_obj = json.loads(inline_json)
                local_json.write_text(json.dumps(parsed_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            if inline_items_b64:
                raw_items = gzip.decompress(base64.b64decode(inline_items_b64))
                local_items_jsonl.write_bytes(raw_items)

            if (rc == 0 and not saw_conn_lost) or local_json.exists():
                if not local_json.exists():
                    run_colab_cmd(
                        ["--config", cfg_file, "download", "-s", session_name, f"/content/results/{run_id}.json", str(local_json)],
                        timeout=120,
                    )
                if not local_items_jsonl.exists():
                    run_colab_cmd(
                        [
                            "--config",
                            cfg_file,
                            "download",
                            "-s",
                            session_name,
                            f"/content/results/{run_id}_items.jsonl",
                            str(local_items_jsonl),
                        ],
                        timeout=120,
                    )
                if local_json.exists():
                    log(f"[{session_name}] <<< DONE {run_id} in {elapsed:.1f}s!")
                    statuses[run_id] = f"ok ({elapsed:.1f}s)"
                    success = True
                    break

            tail = full_log[-1000:]
            log(f"[{session_name}] WARN {run_id} attempt {attempt+1} failed (rc={rc}): {tail[-350:]}")
            if saw_conn_lost or "Connection was lost" in tail or "401" in tail:
                refresh_sessions()
                cfg_file = _isolated_config_path(session_name)
                run_colab_cmd(["--config", cfg_file, "restart-kernel", "-s", session_name], timeout=60)
                run_colab_cmd(
                    ["--config", cfg_file, "exec", "-s", session_name, "--timeout", "60", "-f", str(REPO_ROOT / "scripts" / "unpack_remote.py")],
                    timeout=90,
                )
            else:
                break

        if not success:
            statuses[run_id] = "failed"

    return statuses


def main() -> None:
    t0 = time.time()
    refresh_sessions()
    node_map = [
        ("node_l4_1", L4_NODE1_QUEUE, 0.0),
        ("node_l4_2", L4_NODE2_QUEUE, 3.0),
        ("node_t4_1", T4_NODE_QUEUE, 6.0),
    ]
    log(f"Dispatching concurrent benchmark queues across {len(node_map)} Colab GPU sessions...")
    summary: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        fut_map = {pool.submit(run_queue_on_node, s, q, st): s for s, q, st in node_map}
        for fut in concurrent.futures.as_completed(fut_map):
            sess = fut_map[fut]
            summary[sess] = fut.result()
            log(f"Session {sess} finished queue: {summary[sess]}")

    log(f"=== ALL CONCURRENT FLEET QUEUES FINISHED in {time.time() - t0:.1f}s ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
