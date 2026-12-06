"""Unit tests for evaluator message construction, item scoring, and server CLI builder."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from mm_colab_bench.config import GOLDEN_MODEL_SPECS
from mm_colab_bench.evaluator import build_openai_messages, score_single_item
from mm_colab_bench.runner import _run_coro_sync, build_server_cmd


class TestEvaluatorAndRunner(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
