"""Declarative configuration for 7B-21B multimodal SLMs, serving engines, and Colab GPUs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ServingSpec:
    run_id: str
    family: str
    model_id: str
    total_params_b: float
    active_params_b: float
    arch_paradigm: str
    engine: str  # "vllm" or "sglang"
    quantization: str | None  # None (bf16), "fp8", "awq", "bitsandbytes"
    kv_cache_dtype: str = "auto"
    gpu_type: str = "L4"
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.88
    supports_native_audio: bool = False
    supports_native_video: bool = True
    supports_gui_grounding: bool = True
    extra_server_args: tuple[str, ...] = field(default_factory=tuple)
    extra_chat_body: dict[str, Any] = field(default_factory=dict)


GOLDEN_MODEL_SPECS: dict[str, ServingSpec] = {
    "qwen3_vl_8b_vllm_bf16": ServingSpec(
        run_id="qwen3_vl_8b_vllm_bf16",
        family="Qwen",
        model_id="Qwen/Qwen3-VL-8B-Instruct",
        total_params_b=8.77,
        active_params_b=8.77,
        arch_paradigm="Dense Early-Fusion (Unquantized Baseline)",
        engine="vllm",
        quantization=None,
        gpu_type="L4",
        max_model_len=6144,
        gpu_memory_utilization=0.92,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching", "--enforce-eager"),
    ),
    "qwen3_vl_8b_vllm_fp8": ServingSpec(
        run_id="qwen3_vl_8b_vllm_fp8",
        family="Qwen",
        model_id="Qwen/Qwen3-VL-8B-Instruct-FP8",
        total_params_b=8.77,
        active_params_b=8.77,
        arch_paradigm="Dense Early-Fusion + DeepStack + MRoPE",
        engine="vllm",
        quantization=None,
        kv_cache_dtype="fp8",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching",),
    ),
    "qwen3_vl_8b_sglang_fp8": ServingSpec(
        run_id="qwen3_vl_8b_sglang_fp8",
        family="Qwen",
        model_id="Qwen/Qwen3-VL-8B-Instruct-FP8",
        total_params_b=8.77,
        active_params_b=8.77,
        arch_paradigm="Dense Early-Fusion + RadixAttention",
        engine="sglang",
        quantization=None,
        kv_cache_dtype="fp8_e4m3",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.84,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=(),
    ),
    "qwen35_9b_vllm_fp8": ServingSpec(
        run_id="qwen35_9b_vllm_fp8",
        family="Qwen",
        model_id="RedHatAI/Qwen3.5-9B-FP8-dynamic",
        total_params_b=9.65,
        active_params_b=9.65,
        arch_paradigm="Hybrid Gated-DeltaNet + Attention",
        engine="vllm",
        quantization=None,
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching",),
        extra_chat_body={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "gemma4_12b_vllm_fp8": ServingSpec(
        run_id="gemma4_12b_vllm_fp8",
        family="Gemma",
        model_id="RedHatAI/gemma-4-12B-it-FP8-Dynamic",
        total_params_b=11.96,
        active_params_b=11.96,
        arch_paradigm="Unified Encoder-Free Omni (Img+Vid+Aud)",
        engine="vllm",
        quantization=None,
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        supports_native_audio=True,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching",),
    ),
    "kimi_vl_a3b_vllm_fp8": ServingSpec(
        run_id="kimi_vl_a3b_vllm_fp8",
        family="Kimi",
        model_id="moonshotai/Kimi-VL-A3B-Thinking-2506",
        total_params_b=16.41,
        active_params_b=2.80,
        arch_paradigm="Sparse MoE (16.4B / 2.8B Active) + MoonViT",
        engine="vllm",
        quantization="fp8",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching",),
    ),
    "minicpm_o26_8b_vllm_fp8": ServingSpec(
        run_id="minicpm_o26_8b_vllm_fp8",
        family="MiniCPM",
        model_id="openbmb/MiniCPM-o-2_6",
        total_params_b=8.10,
        active_params_b=8.10,
        arch_paradigm="Omni End-to-End (Vision + Video + Audio)",
        engine="vllm",
        quantization=None,
        gpu_type="L4",
        max_model_len=6144,
        gpu_memory_utilization=0.90,
        supports_native_audio=True,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching", "--enforce-eager"),
    ),
    "qwen3_vl_8b_vllm_awq_t4": ServingSpec(
        run_id="qwen3_vl_8b_vllm_awq_t4",
        family="Qwen",
        model_id="OpenTensorLab/Qwen3-VL-8B-Instruct-W4A16-AutoRound-AWQ",
        total_params_b=8.77,
        active_params_b=8.77,
        arch_paradigm="Dense Early-Fusion (T4 Free-Tier INT4)",
        engine="vllm",
        quantization=None,
        gpu_type="T4",
        max_model_len=6144,
        gpu_memory_utilization=0.88,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enforce-eager", "--max-num-seqs", "8"),
    ),
    "minicpm_v45_8b_vllm_awq_t4": ServingSpec(
        run_id="minicpm_v45_8b_vllm_awq_t4",
        family="MiniCPM",
        model_id="openbmb/MiniCPM-V-4_5-AWQ",
        total_params_b=8.70,
        active_params_b=8.70,
        arch_paradigm="Dense + 3D-Resampler 96x Video Compression",
        engine="vllm",
        quantization=None,
        gpu_type="T4",
        max_model_len=6144,
        gpu_memory_utilization=0.88,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enforce-eager", "--max-num-seqs", "8"),
    ),
}


EVAL_DIMENSIONS: dict[str, dict[str, str]] = {
    "mmmu_stem": {
        "title": "跨学科大学推理 (MMMU)",
        "dataset": "MMMU/MMMU (validation)",
        "metric": "Accuracy (%)",
    },
    "math_vista": {
        "title": "视觉数学思维链 (MathVista)",
        "dataset": "AI4Math/MathVista (testmini)",
        "metric": "Accuracy (%)",
    },
    "ocr_chart": {
        "title": "高密度 OCR 与图表 (OCRBench)",
        "dataset": "echo840/OCRBench (test)",
        "metric": "Accuracy (%)",
    },
    "gui_grounding": {
        "title": "GUI 屏幕元素定位 (ScreenSpot)",
        "dataset": "rootsautomation/ScreenSpot (test)",
        "metric": "Point-in-BBox (%)",
    },
    "video_understanding": {
        "title": "多帧时序视频理解 (TaskMeAnything-VideoQA)",
        "dataset": "weikaih/TaskMeAnything-v1-videoqa-2024",
        "metric": "Accuracy (%)",
    },
    "audio_multimodal": {
        "title": "音频多模态理解 (MMAU + VoiceBench)",
        "dataset": "gamma-lab-umd/MMAU-test-mini + hlt-lab/voicebench",
        "metric": "Accuracy (%)",
    },
}
