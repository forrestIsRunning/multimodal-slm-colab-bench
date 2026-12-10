import json
import unittest
from dataclasses import asdict

from mm_colab_bench.config import V2_BENCHMARK_SPECS, V2_THROUGHPUT_ABLATION_SPECS
from mm_colab_bench.runner import build_server_cmd
from scripts.run_v2_worker import build_run_config


class TestV2Config(unittest.TestCase):
    def test_full_benchmark_commands(self):
        # Model, GPU, context limit, sequence cap, output limit, native audio.
        expected = {
            "v2_molmo2_8b_a100_bf16": ("allenai/Molmo2-8B", "A100", 16384, 32, 2048, False),
            "v2_step3_vl_10b_l4_fp8": ("stepfun-ai/Step3-VL-10B-FP8", "L4", 12288, 32, 3072, False),
            "v2_kimi_vl_a3b_l4_fp8": ("moonshotai/Kimi-VL-A3B-Thinking-2506", "L4", 16384, 32, 3072, False),
            "v2_qwen35_9b_l4_fp8": ("RedHatAI/Qwen3.5-9B-FP8-dynamic", "L4", 12288, 32, 2048, False),
            "v2_qwen3_vl_8b_l4_fp8": ("Qwen/Qwen3-VL-8B-Instruct-FP8", "L4", 12288, 64, 2048, False),
            "v2_qwen3_vl_4b_l4_bf16": ("Qwen/Qwen3-VL-4B-Instruct", "L4", 12288, 64, 2048, False),
            "v2_gemma4_12b_l4_fp8": ("RedHatAI/gemma-4-12B-it-FP8-Dynamic", "L4", 12288, 32, 2048, True),
            "v2_nemotron_nano_12b_l4_fp8": ("nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-FP8", "L4", 12288, 32, 2048, False),
            "v2_ui_tars_15_7b_a100_bf16": ("ByteDance-Seed/UI-TARS-1.5-7B", "A100", 12288, 32, 2048, False),
            "v2_phi4_multimodal_l4_fp16": ("microsoft/Phi-4-multimodal-instruct", "L4", 8192, 16, 2048, True),
            "v2_glm46v_flash_t4_awq": ("cyankiwi/GLM-4.6V-Flash-AWQ-4bit", "T4", 8192, 16, 2048, False),
            "v2_minicpm_v45_8b_t4_awq": ("openbmb/MiniCPM-V-4_5-AWQ", "T4", 8192, 16, 2048, False),
            "v2_minicpm_o26_8b_l4_bf16": ("openbmb/MiniCPM-o-2_6", "L4", 8192, 16, 2048, True),
        }
        gpu_cap = {"T4": 7.5, "L4": 8.9, "A100": 8.0}
        self.assertEqual(V2_BENCHMARK_SPECS.keys(), expected.keys())
        for run_id, (model, gpu, context, seqs, tokens, audio) in expected.items():
            with self.subTest(run_id=run_id):
                spec = V2_BENCHMARK_SPECS[run_id]
                cmd = build_server_cmd(asdict(spec), {"compute_capability": gpu_cap[gpu]})
                self.assertEqual(spec.run_id, run_id)
                self.assertEqual(spec.gpu_type, gpu)
                self.assertEqual(spec.eval_max_tokens, tokens)
                self.assertEqual(spec.perf_concurrencies, (1, 4, 8, 16, 32))
                self.assertFalse(spec.skip_capability_eval)
                self.assertEqual(cmd[:3], ["vllm", "serve", model])
                self.assertEqual(cmd.count("--max-num-seqs"), 1)
                self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], str(seqs))
                self.assertEqual(cmd[cmd.index("--max-model-len") + 1], str(context))
                self.assertEqual("--enforce-eager" in cmd, gpu == "T4")
                limits = json.loads(cmd[cmd.index("--limit-mm-per-prompt") + 1])
                self.assertEqual(limits.get("audio", 0), int(audio))
                if run_id.endswith("_bf16"):
                    self.assertEqual(cmd[cmd.index("--dtype") + 1], "bfloat16")
                if "kimi" in run_id:
                    self.assertEqual(cmd[cmd.index("--quantization") + 1], "fp8")
                    self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], "2304")

    def test_nemotron_sets_the_verified_http_keep_alive(self):
        nemotron = build_run_config(V2_BENCHMARK_SPECS["v2_nemotron_nano_12b_l4_fp8"])
        self.assertEqual(nemotron["server_env"], {"VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "30"})
        kimi = build_run_config(V2_BENCHMARK_SPECS["v2_kimi_vl_a3b_l4_fp8"])
        self.assertNotIn("server_env", kimi)

    def test_phi4_uses_fp16_with_native_audio_on_l4_and_t4(self):
        spec = V2_BENCHMARK_SPECS["v2_phi4_multimodal_l4_fp16"]
        for compute_capability in (8.9, 7.5):
            with self.subTest(compute_capability=compute_capability):
                cmd = build_server_cmd(asdict(spec), {"compute_capability": compute_capability})
                self.assertIn("--enable-lora", cmd)
                self.assertEqual(cmd.count("--dtype"), 1)
                self.assertEqual(cmd[cmd.index("--dtype") + 1], "float16")

    def test_throughput_commands(self):
        expected = {
            "v2_tp_qwen3vl8b_eager_seq8": ("8", "auto", True, False),
            "v2_tp_qwen3vl8b_cudagraph_seq8": ("8", "auto", False, False),
            "v2_tp_qwen3vl8b_cudagraph_seq64_fp8kv": ("64", "fp8", False, False),
            "v2_tp_qwen3vl8b_chunked_seq64_fp8kv": ("64", "fp8", False, True),
        }
        self.assertEqual(V2_THROUGHPUT_ABLATION_SPECS.keys(), expected.keys())
        commands = {}
        for run_id, (seqs, kv, eager, chunked) in expected.items():
            with self.subTest(run_id=run_id):
                spec = V2_THROUGHPUT_ABLATION_SPECS[run_id]
                cmd = build_server_cmd(asdict(spec), {"compute_capability": 8.9})
                commands[run_id] = cmd
                self.assertEqual(spec.run_id, run_id)
                self.assertEqual(spec.gpu_type, "L4")
                self.assertTrue(spec.skip_capability_eval)
                self.assertEqual(spec.perf_concurrencies, (1, 4, 8, 16, 32))
                self.assertEqual(cmd[:3], ["vllm", "serve", "Qwen/Qwen3-VL-8B-Instruct-FP8"])
                self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], seqs)
                self.assertEqual(cmd.count("--kv-cache-dtype"), 1)
                self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], kv)
                self.assertEqual("--enforce-eager" in cmd, eager)
                self.assertEqual("--enable-chunked-prefill" in cmd, chunked)
                self.assertEqual("--disable-chunked-prefill" in cmd, not chunked)
                self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], "8192")
                self.assertIn("--enable-prefix-caching", cmd)

        eager = commands["v2_tp_qwen3vl8b_eager_seq8"]
        self.assertEqual(
            [arg for arg in eager if arg != "--enforce-eager"], commands["v2_tp_qwen3vl8b_cudagraph_seq8"],
        )
        unchunked = commands["v2_tp_qwen3vl8b_cudagraph_seq64_fp8kv"]
        self.assertEqual(
            ["--enable-chunked-prefill" if arg == "--disable-chunked-prefill" else arg for arg in unchunked],
            commands["v2_tp_qwen3vl8b_chunked_seq64_fp8kv"],
        )
