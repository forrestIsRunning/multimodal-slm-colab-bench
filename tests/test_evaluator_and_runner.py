"""Unit tests for evaluator message construction, item scoring, and server CLI builder."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from mm_colab_bench.config import (
    BATCH1_EXPLORATION_SPECS,
    FRONTIER_MOE_SPECS,
    GOLDEN_MODEL_SPECS,
    MULTISCALE_MODEL_SPECS,
)
from mm_colab_bench.evaluator import build_openai_messages, score_single_item
from mm_colab_bench.runner import _run_coro_sync, build_server_cmd, execute_single_benchmark_run


class TestEvaluatorAndRunner(unittest.TestCase):
    def test_multiscale_specs_cover_new_families_and_parameter_tiers(self) -> None:
        specs = MULTISCALE_MODEL_SPECS
        self.assertEqual(len(specs), 5)
        self.assertTrue(specs.keys().isdisjoint(GOLDEN_MODEL_SPECS | FRONTIER_MOE_SPECS))
        self.assertEqual(len({spec.model_id for spec in specs.values()}), 5)
        self.assertEqual({spec.engine for spec in specs.values()}, {"vllm", "sglang"})
        self.assertGreaterEqual(len({spec.family for spec in specs.values()}), 4)
        self.assertTrue(any(spec.total_params_b < 7 for spec in specs.values()))
        self.assertTrue(any(spec.total_params_b >= 24 and spec.supports_native_video for spec in specs.values()))
        for run_id, spec in specs.items():
            with self.subTest(run_id=run_id):
                self.assertEqual(run_id, spec.run_id)
                self.assertTrue(spec.precision_label)
                ccap = 7.5 if spec.gpu_type == "T4" else 8.9
                self.assertIn(spec.model_id, build_server_cmd(asdict(spec), {"compute_capability": ccap}))

    def test_runner_rejects_a_different_frozen_manifest_before_gpu_startup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "manifest.json").write_text('{"total_items": 149}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match the frozen benchmark manifest"):
                execute_single_benchmark_run(
                    {"run_id": "wrong_bundle", "bundle_manifest_sha256": "0" * 64},
                    bundle_dir=tmp,
                    results_dir=tmp,
                )

    def test_build_server_cmd_l4_vs_t4_hardware_guards(self) -> None:
        l4_gpu = {"gpu_name": "NVIDIA L4", "compute_capability": 8.9, "vram_total_mib": 23034.0}
        t4_gpu = {"gpu_name": "Tesla T4", "compute_capability": 7.5, "vram_total_mib": 15360.0}

        cfg_omni = {
            "run_id": "gemma4_l4_fp8",
            "engine": "vllm",
            "model_id": "RedHatAI/gemma-4-12B-it-FP8-Dynamic",
            "quantization": None,
            "kv_cache_dtype": "fp8",
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.90,
            "supports_native_audio": True,
            "extra_server_args": ["--enable-prefix-caching"],
        }
        cmd_l4 = build_server_cmd(cfg_omni, l4_gpu)
        self.assertNotIn("--dtype", cmd_l4)
        self.assertIn("--kv-cache-dtype", cmd_l4)
        mm_idx = cmd_l4.index("--limit-mm-per-prompt")
        self.assertEqual(json.loads(cmd_l4[mm_idx + 1]), {"image": 6, "audio": 1})

        # On T4 (sm_75 < 8.0), float16 must be forced and fp8 kv-cache suppressed
        cfg_t4 = {
            "run_id": "qwen_t4_awq",
            "engine": "vllm",
            "model_id": "cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit",
            "quantization": None,
            "kv_cache_dtype": "fp8",
            "max_model_len": 4096,
            "gpu_memory_utilization": 0.88,
            "supports_native_audio": False,
        }
        cmd_t4 = build_server_cmd(cfg_t4, t4_gpu)
        self.assertIn("--dtype", cmd_t4)
        self.assertEqual(cmd_t4[cmd_t4.index("--dtype") + 1], "float16")
        self.assertNotIn("--kv-cache-dtype", cmd_t4)
        mm_idx_t4 = cmd_t4.index("--limit-mm-per-prompt")
        self.assertEqual(json.loads(cmd_t4[mm_idx_t4 + 1]), {"image": 6})

        # SGLang command builder + --trust-remote-code deduplication
        cfg_sgl = {
            "run_id": "qwen_sglang",
            "engine": "sglang",
            "model_id": "Qwen/Qwen3-VL-8B-Instruct-FP8",
            "quantization": None,
            "kv_cache_dtype": "fp8_e4m3",
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.85,
            "extra_server_args": ["--trust-remote-code"],
        }
        cmd_sgl = build_server_cmd(cfg_sgl, l4_gpu)
        self.assertEqual(cmd_sgl[:3], ["python3", "-m", "sglang.launch_server"])
        self.assertIn("--kv-cache-dtype", cmd_sgl)
        self.assertEqual(cmd_sgl.count("--trust-remote-code"), 1)
        self.assertEqual(len(GOLDEN_MODEL_SPECS), 9)

    def test_multimodal_message_builders_and_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "f1.jpg"
            p2 = Path(tmp) / "f2.jpg"
            wav = Path(tmp) / "a.wav"
            p1.write_bytes(b"img1")
            p2.write_bytes(b"img2")
            wav.write_bytes(b"RIFF....WAVE")

            vid_item = {
                "id": "v0",
                "dimension": "video_understanding",
                "modality": "video_frames",
                "media_paths": [str(p1), str(p2)],
                "prompt": "What happened?",
                "eval_type": "mcq",
                "choices": ["jump", "sit"],
                "answer": "sit",
                "answer_letter": "B",
            }
            v_msgs = build_openai_messages(vid_item)
            self.assertEqual(len(v_msgs[0]["content"]), 5)  # 2*(label+img) + prompt
            sc = score_single_item(vid_item, "<think>frame 1 to 2 shows sitting</think>\nAnswer: B")
            self.assertEqual(sc["score"], 1.0)

            aud_item = {
                "id": "a0",
                "dimension": "audio_multimodal",
                "modality": "audio",
                "media_paths": [str(wav)],
                "prompt": "Identify sound.",
                "eval_type": "mcq",
                "choices": ["dog", "piano"],
                "answer": "piano",
                "answer_letter": "B",
            }
            native_msgs = build_openai_messages(aud_item)
            self.assertEqual(native_msgs[0]["content"][0]["type"], "input_audio")
            casc_msgs = build_openai_messages(aud_item, cascaded_transcript="piano melody")
            self.assertEqual(casc_msgs[0]["content"][0]["type"], "text")
            self.assertIn("piano melody", casc_msgs[0]["content"][0]["text"])

    def test_run_coro_sync_inside_and_outside_running_loop(self) -> None:
        async def _sample_coro(x: int) -> int:
            await asyncio.sleep(0.001)
            return x * 3

        # 1. Outside running loop
        self.assertEqual(_run_coro_sync(_sample_coro(7)), 21)

        # 2. Inside an active asyncio event loop (simulating IPython/Colab kernel)
        async def _jupyter_host_loop() -> int:
            return _run_coro_sync(_sample_coro(9))

        self.assertEqual(asyncio.run(_jupyter_host_loop()), 27)

    def test_qwen4_frontier_specs_and_custom_vllm_bin(self) -> None:
        l4_gpu = {"gpu_name": "NVIDIA L4", "compute_capability": 8.9, "vram_total_mib": 23034.0}
        self.assertIn("qwen4_35b_a3b_vllm_w4a16", FRONTIER_MOE_SPECS)
        self.assertIn("qwen4_35b_a3b_sglang_fp8_paged", FRONTIER_MOE_SPECS)

        vllm_spec = FRONTIER_MOE_SPECS["qwen4_35b_a3b_vllm_w4a16"]
        cmd_v = build_server_cmd(
            {
                "run_id": vllm_spec.run_id,
                "engine": vllm_spec.engine,
                "vllm_bin": "/content/vllm_venv/bin/vllm",
                "model_id": vllm_spec.model_id,
                "quantization": vllm_spec.quantization,
                "kv_cache_dtype": vllm_spec.kv_cache_dtype,
                "max_model_len": vllm_spec.max_model_len,
                "gpu_memory_utilization": vllm_spec.gpu_memory_utilization,
                "supports_native_audio": vllm_spec.supports_native_audio,
                "extra_server_args": list(vllm_spec.extra_server_args),
            },
            l4_gpu,
        )
        self.assertEqual(cmd_v[0], "/content/vllm_venv/bin/vllm")
        self.assertIn("--engram-config", cmd_v)
        self.assertIn('{"disk_offload":true}', cmd_v)
        self.assertIn("--kv-cache-dtype", cmd_v)

        sgl_spec = FRONTIER_MOE_SPECS["qwen4_35b_a3b_sglang_fp8_paged"]
        cmd_s = build_server_cmd(
            {
                "run_id": sgl_spec.run_id,
                "engine": sgl_spec.engine,
                "python_bin": "/content/sgl_venv/bin/python",
                "model_id": sgl_spec.model_id,
                "quantization": sgl_spec.quantization,
                "kv_cache_dtype": sgl_spec.kv_cache_dtype,
                "max_model_len": sgl_spec.max_model_len,
                "gpu_memory_utilization": sgl_spec.gpu_memory_utilization,
                "extra_server_args": list(sgl_spec.extra_server_args),
            },
            l4_gpu,
        )
        self.assertEqual(cmd_s[0], "/content/sgl_venv/bin/python")
        self.assertIn("--enable-paged-experts", cmd_s)
        self.assertIn("--ple-offload-backend", cmd_s)

    def test_batch1_exploration_specs_and_server_cmds(self) -> None:
        self.assertEqual(len(BATCH1_EXPLORATION_SPECS), 6)
        self.assertTrue(
            BATCH1_EXPLORATION_SPECS.keys().isdisjoint(
                GOLDEN_MODEL_SPECS | FRONTIER_MOE_SPECS | MULTISCALE_MODEL_SPECS
            )
        )
        l4_gpu = {"gpu_name": "NVIDIA L4", "compute_capability": 8.9, "vram_total_mib": 23034.0}
        t4_gpu = {"gpu_name": "Tesla T4", "compute_capability": 7.5, "vram_total_mib": 15360.0}
        for run_id, spec in BATCH1_EXPLORATION_SPECS.items():
            gpu = t4_gpu if spec.gpu_type == "T4" else l4_gpu
            cmd = build_server_cmd(asdict(spec), gpu)
            self.assertEqual(cmd[0], "vllm")
            self.assertIn(spec.model_id, cmd)
            if run_id == "phi4_multimodal_vllm_fp16":
                self.assertIn("--enable-lora", cmd)
                self.assertTrue(spec.supports_native_audio)
            if run_id == "deepseek_vl2_tiny_vllm_fp16":
                self.assertIn("--hf-overrides", cmd)
                self.assertEqual(spec.active_params_b, 1.0)

    def test_batch1_detached_supervisor_template_compiles_cleanly(self) -> None:
        import ast
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "run_batch1_detached",
            Path(__file__).resolve().parents[1] / "scripts" / "run_batch1_detached.py",
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        queue = [mod.build_run_config(rid) for rid in BATCH1_EXPLORATION_SPECS]
        code = (
            mod.REMOTE_SUPERVISOR_TEMPLATE
            .replace("__QUEUE_JSON__", repr(json.dumps(queue)))
            .replace("__ARCHIVE_SHA__", mod.FROZEN_ARCHIVE_SHA256)
        )
        ast.parse(code)


if __name__ == "__main__":
    unittest.main()
