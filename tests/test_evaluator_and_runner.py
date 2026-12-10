"""Unit tests for evaluator message construction, item scoring, and server CLI builder."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from mm_colab_bench import runner
from mm_colab_bench.config import (
    BATCH1_EXPLORATION_SPECS,
    FRONTIER_MOE_SPECS,
    GOLDEN_MODEL_SPECS,
    MULTISCALE_MODEL_SPECS,
)
from mm_colab_bench.evaluator import build_openai_messages, evaluate_model_on_bundle, score_single_item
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

    def test_runner_reports_the_highest_vram_sample_and_passes_eval_budget(self) -> None:
        cases = (
            ({}, (18_000, 12_000, 15_000), 2048),
            ({"eval_max_tokens": 3072}, (12_000, 18_000, 15_000), 3072),
            ({"skip_capability_eval": True}, (12_000, 15_000, 18_000), None),
        )
        for config, (ready_mib, stage_mib, ending_mib), token_budget in cases:
            with self.subTest(config=config), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                manifest_path = root / "manifest.json"
                frozen_media = "/content/eval_bundle/media/image.jpg"
                manifest = {"total_items": 1, "items": [{"media_paths": [frozen_media]}]}
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                items_path = root / "v2_sample_items.jsonl"
                if token_budget is None:
                    items_path.write_text('{"id": "stale"}\n', encoding="utf-8")
                with (
                    patch.object(runner, "cleanup_gpu_processes"),
                    patch.object(runner, "detect_gpu_info", return_value={"gpu_name": "L4"}),
                    patch.object(runner.subprocess, "Popen"),
                    patch.object(runner.os, "getpgid", return_value=42),
                    patch.object(runner.os, "killpg"),
                    patch.object(runner, "wait_for_server_ready", return_value=1.5),
                    patch.object(runner, "query_gpu_memory_mib", side_effect=[
                        {"vram_used_mib": 100},
                        {"vram_used_mib": ready_mib, "vram_total_mib": 23_034},
                        {"vram_used_mib": ending_mib},
                    ]),
                    patch.object(runner, "run_serving_benchmark_suite", return_value={
                        "stages": [{"num_ok": 8, "vram_used_mib": stage_mib}, {"num_ok": 8}],
                    }) as perf,
                    patch.object(runner, "evaluate_model_on_bundle", return_value={
                        "macro_avg_5dim_vision_video_gui": 10,
                        "macro_avg_6dim_full_omni": 8,
                    }) as evaluate,
                ):
                    result = execute_single_benchmark_run(
                        {
                            "run_id": "v2_sample",
                            "model_id": "test-model",
                            "engine": "vllm",
                            "perf_concurrencies": [1, 4, 8, 16, 32],
                            **config,
                        },
                        bundle_dir=tmp,
                        results_dir=tmp,
                        original_bundle_dir="/content/eval_bundle" if token_budget == 3072 else None,
                    )

                self.assertEqual(result["vram_ready_mib"], ready_mib)
                self.assertEqual(result["vram_peak_mib"], 18_000)
                self.assertEqual(json.loads(root.joinpath("v2_sample.json").read_text()), result)
                self.assertEqual(perf.await_args.kwargs["concurrencies"], (1, 4, 8, 16, 32))
                if token_budget is None:
                    evaluate.assert_not_called()
                    self.assertIsNone(result["capability_evaluation"])
                    self.assertEqual(items_path.read_bytes(), b"")
                else:
                    self.assertEqual(evaluate.await_args.kwargs["max_tokens"], token_budget)
                    expected_media = str(root / "media/image.jpg") if token_budget == 3072 else frozen_media
                    self.assertEqual(evaluate.await_args.kwargs["bundle"]["items"][0]["media_paths"], [expected_media])
                    self.assertEqual(json.loads(manifest_path.read_text(encoding="utf-8")), manifest)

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
        for extra_args in (["--dtype", "float16"], ["--dtype=float16"]):
            cmd_explicit = build_server_cmd({**cfg_t4, "extra_server_args": extra_args}, t4_gpu)
            self.assertEqual([arg for arg in cmd_explicit if arg.startswith("--dtype")], extra_args[:1])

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


class TestEvaluationFinishReasons(unittest.IsolatedAsyncioTestCase):
    async def test_jsonl_finish_reasons_and_dimension_truncation_counts(self) -> None:
        from aiohttp import web
        from aiohttp.test_utils import TestServer

        sent_max_tokens = []

        async def completions(request: web.Request) -> web.Response:
            payload = await request.json()
            sent_max_tokens.append(payload["max_tokens"])
            content = payload["messages"][0]["content"]
            if content[0]["type"] == "input_audio":
                return web.Response(status=400, text="unsupported audio modality")
            if content[0]["type"] == "text":
                return web.json_response({"choices": [{"message": {"content": "A"}, "finish_reason": "length"}]})
            prompt = content[-1]["text"]
            if prompt == "rejected":
                return web.Response(status=400, text="invalid request")
            choice = {"message": {"content": "A"}}
            if prompt != "missing":
                choice["finish_reason"] = prompt
            return web.json_response({"choices": [choice]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", completions)
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp, "sample.jpg")
            image_path.write_bytes(b"image content")
            audio_path = Path(tmp, "sample.wav")
            audio_path.write_bytes(b"audio content")
            items = [
                {
                    "id": reason,
                    "dimension": "mmmu_stem" if reason != "missing" else "ocr_chart",
                    "subtask": "test",
                    "modality": "image",
                    "media_paths": [str(image_path)],
                    "prompt": reason,
                    "eval_type": "mcq",
                    "answer_letter": "A",
                }
                for reason in ("length", "stop", "rejected", "missing")
            ]
            items.append({
                **items[0],
                "id": "audio",
                "dimension": "audio_multimodal",
                "modality": "audio",
                "media_paths": [str(audio_path)],
            })
            items_path = Path(tmp, "items.jsonl")
            async with TestServer(app) as server:
                result = await evaluate_model_on_bundle(
                    str(server.make_url("/v1")), "test-model", {"items": items}, items_path,
                    whisper_transcripts={"audio": "transcribed audio"},
                )
            rows = list(map(json.loads, items_path.read_text(encoding="utf-8").splitlines()))

        self.assertEqual(sent_max_tokens, [2048] * (len(items) + 1))
        visual = {row["id"]: row for row in rows if row["id"] != "audio"}
        audio = {row["dimension"]: row for row in rows if row["id"] == "audio"}
        self.assertEqual(
            {item_id: row["finish_reason"] for item_id, row in visual.items()},
            {"length": "length", "stop": "stop", "rejected": None, "missing": None},
        )
        self.assertTrue(visual["length"]["ok"])
        self.assertEqual(visual["length"]["score"], 1.0)
        self.assertFalse(visual["rejected"]["ok"])
        self.assertEqual(audio["audio_multimodal"]["audio_mode"], "native_unsupported")
        self.assertIsNone(audio["audio_multimodal"]["finish_reason"])
        self.assertEqual(audio["audio_asr_cascade"]["finish_reason"], "length")
        self.assertEqual(result["dimensions"]["mmmu_stem"]["length_truncated_count"], 1)
        self.assertEqual(result["dimensions"]["ocr_chart"]["length_truncated_count"], 0)
        self.assertEqual(result["dimensions"]["audio_multimodal"]["length_truncated_count"], 0)
        self.assertEqual(result["dimensions"]["audio_asr_cascade"]["length_truncated_count"], 1)


if __name__ == "__main__":
    unittest.main()
