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
        arch_paradigm="Dense Early-Fusion + DeepStack ViT + MRoPE",
        engine="vllm",
        quantization=None,
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching", "--trust-remote-code"),
    ),
    "qwen3_vl_8b_vllm_fp8": ServingSpec(
        run_id="qwen3_vl_8b_vllm_fp8",
        family="Qwen",
        model_id="Qwen/Qwen3-VL-8B-Instruct",
        total_params_b=8.77,
        active_params_b=8.77,
        arch_paradigm="Dense Early-Fusion + DeepStack ViT + MRoPE",
        engine="vllm",
        quantization="fp8",
        kv_cache_dtype="fp8",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching", "--trust-remote-code"),
    ),
    "qwen3_vl_8b_sglang_fp8": ServingSpec(
        run_id="qwen3_vl_8b_sglang_fp8",
        family="Qwen",
        model_id="Qwen/Qwen3-VL-8B-Instruct",
        total_params_b=8.77,
        active_params_b=8.77,
        arch_paradigm="Dense Early-Fusion + DeepStack ViT + MRoPE",
        engine="sglang",
        quantization="fp8",
        kv_cache_dtype="fp8_e4m3",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.85,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--trust-remote-code",),
    ),
    "qwen35_9b_vllm_fp8": ServingSpec(
        run_id="qwen35_9b_vllm_fp8",
        family="Qwen",
        model_id="Qwen/Qwen3.5-9B",
        total_params_b=9.65,
        active_params_b=9.65,
        arch_paradigm="Hybrid Gated-DeltaNet + Attention Multimodal",
        engine="vllm",
        quantization="fp8",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching", "--trust-remote-code"),
    ),
    "gemma4_12b_vllm_fp8": ServingSpec(
        run_id="gemma4_12b_vllm_fp8",
        family="Gemma",
        model_id="google/gemma-4-12b-it",
        total_params_b=11.96,
        active_params_b=11.96,
        arch_paradigm="Unified Encoder-Free Omni (Image + Audio + Text)",
        engine="vllm",
        quantization="fp8",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        supports_native_audio=True,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching", "--trust-remote-code"),
    ),
    "kimi_vl_a3b_vllm_fp8": ServingSpec(
        run_id="kimi_vl_a3b_vllm_fp8",
        family="Kimi",
        model_id="moonshotai/Kimi-VL-A3B-Thinking-2506",
        total_params_b=16.41,
        active_params_b=2.80,
        arch_paradigm="Sparse MoE (16.4B Total / 2.8B Active) + MoonViT 2D-RoPE",
        engine="vllm",
        quantization="fp8",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching", "--trust-remote-code"),
    ),
    "minicpm_v45_8b_vllm_fp8": ServingSpec(
        run_id="minicpm_v45_8b_vllm_fp8",
        family="MiniCPM",
        model_id="openbmb/MiniCPM-V-4_5",
        total_params_b=8.70,
        active_params_b=8.70,
        arch_paradigm="Dense + 3D-Resampler (96x Video Token Compression)",
        engine="vllm",
        quantization="fp8",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching", "--trust-remote-code"),
    ),
    "minicpm_o26_8b_vllm_fp8": ServingSpec(
        run_id="minicpm_o26_8b_vllm_fp8",
        family="MiniCPM",
        model_id="openbmb/MiniCPM-o-2_6",
        total_params_b=8.10,
        active_params_b=8.10,
        arch_paradigm="Omni-Modal End-to-End (Vision + Audio + Speech + Text)",
        engine="vllm",
        quantization="fp8",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        supports_native_audio=True,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=("--enable-prefix-caching", "--trust-remote-code"),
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
        "title": "GUI 屏幕元素定位 (ScreenSpot-v2)",
        "dataset": "OS-Copilot/ScreenSpot-v2",
        "metric": "Point-in-Box (%)",
    },
    "video_understanding": {
        "title": "多帧时序视频理解 (VideoBench-Temporal)",
        "dataset": "NExTQA / Multi-Frame Temporal QA",
        "metric": "Accuracy (%)",
    },
    "audio_multimodal": {
        "title": "原生音频多模态理解 (VoiceBench / MMAU)",
        "dataset": "gamma-lab-umd/MMAU-test-mini + VoiceBench",
        "metric": "Accuracy (%)",
    },
}
