"""Declarative configuration for multi-scale multimodal models, serving engines, and Colab GPUs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any


DEFAULT_EVAL_MAX_TOKENS = 2048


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
    precision_label: str | None = None
    runtime_notes: str | None = None


@dataclass(frozen=True)
class V2ServingSpec(ServingSpec):
    eval_max_tokens: int = DEFAULT_EVAL_MAX_TOKENS
    perf_concurrencies: tuple[int, ...] = (1, 4, 8, 16, 32)
    skip_capability_eval: bool = False
    server_env: dict[str, str] | None = None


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


FRONTIER_MOE_SPECS: dict[str, ServingSpec] = {
    "qwen4_35b_a3b_vllm_w4a16": ServingSpec(
        run_id="qwen4_35b_a3b_vllm_w4a16",
        family="Qwen",
        model_id="JRamirez-UAB/Qwen4-35B-A3B-GPTQ-W4A16-g64-MTP-32-48GB",
        total_params_b=35.0,
        active_params_b=3.0,
        arch_paradigm="Hybrid GDN+QSA MoE + 20B Disk-Engram",
        engine="vllm",
        quantization=None,
        kv_cache_dtype="fp8",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=(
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
        ),
        extra_chat_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
        precision_label="W4A16-GPTQ",
    ),
    "qwen4_35b_a3b_sglang_fp8_paged": ServingSpec(
        run_id="qwen4_35b_a3b_sglang_fp8_paged",
        family="Qwen",
        model_id="Qwen/Qwen4-35B-A3B-FP8",
        total_params_b=35.0,
        active_params_b=3.0,
        arch_paradigm="Hybrid GDN+QSA MoE + Paged-Experts + Pinned-PLE",
        engine="sglang",
        quantization=None,
        kv_cache_dtype="fp8_e4m3",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.84,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=(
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
        ),
        extra_chat_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
        precision_label="FP8-Paged",
    ),
}


MULTISCALE_MODEL_SPECS: dict[str, ServingSpec] = {
    "qwen3_vl_4b_sglang_bf16": ServingSpec(
        run_id="qwen3_vl_4b_sglang_bf16",
        family="Qwen",
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        total_params_b=4.44,
        active_params_b=4.44,
        arch_paradigm="Dense · DeepStack + MRoPE",
        engine="sglang",
        quantization=None,
        gpu_memory_utilization=0.80,
        precision_label="BF16",
    ),
    "gemma4_e4b_vllm_w4a16": ServingSpec(
        run_id="gemma4_e4b_vllm_w4a16",
        family="Gemma",
        model_id="axteam/gemma-4-E4B-it-AWQ-4bit",
        total_params_b=8.0,
        active_params_b=4.5,
        arch_paradigm="Dense omni with per-layer embeddings · 4.5B effective",
        engine="vllm",
        quantization=None,
        gpu_memory_utilization=0.90,
        supports_native_audio=True,
        extra_server_args=(
            "--dtype", "bfloat16", "--enable-prefix-caching", "--enforce-eager",
            "--max-num-seqs", "8", "--max-num-batched-tokens", "4096",
        ),
        precision_label="W4A16-AWQ",
    ),
    "glm46v_flash_vllm_w4a16_t4": ServingSpec(
        run_id="glm46v_flash_vllm_w4a16_t4",
        family="GLM",
        model_id="cyankiwi/GLM-4.6V-Flash-AWQ-4bit",
        total_params_b=10.29,
        active_params_b=10.29,
        arch_paradigm="Dense vision-language",
        engine="vllm",
        quantization=None,
        gpu_type="T4",
        gpu_memory_utilization=0.92,
        extra_server_args=(
            "--enable-prefix-caching", "--enforce-eager", "--max-num-seqs", "8",
            "--max-num-batched-tokens", "4096", "--skip-mm-profiling",
            "--kv-cache-memory-bytes", "2147483648",
        ),
        extra_chat_body={"chat_template_kwargs": {"enable_thinking": False}},
        precision_label="W4A16-AWQ",
    ),
    "gemma4_26b_a4b_vllm_w4a16": ServingSpec(
        run_id="gemma4_26b_a4b_vllm_w4a16",
        family="Gemma",
        model_id="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit",
        total_params_b=25.81,
        active_params_b=3.8,
        arch_paradigm="Sparse MoE · shared and routed experts",
        engine="vllm",
        quantization=None,
        gpu_memory_utilization=0.93,
        extra_server_args=(
            "--enable-prefix-caching", "--enforce-eager", "--max-num-seqs", "8",
            "--max-num-batched-tokens", "4096",
        ),
        precision_label="W4A16-AWQ",
    ),
    "mistral_small32_24b_vllm_w4a16": ServingSpec(
        run_id="mistral_small32_24b_vllm_w4a16",
        family="Mistral",
        model_id="jeffcookio/Mistral-Small-3.2-24B-Instruct-2506-awq-sym",
        total_params_b=24.01,
        active_params_b=24.01,
        arch_paradigm="Dense · Pixtral vision encoder",
        engine="vllm",
        quantization=None,
        gpu_memory_utilization=0.93,
        supports_native_video=False,
        extra_server_args=(
            "--enable-prefix-caching", "--enforce-eager", "--max-num-seqs", "8",
            "--max-num-batched-tokens", "4096", "--tokenizer-mode", "hf",
        ),
        precision_label="W4A16-AWQ",
    ),
}


MULTISCALE_DIAGNOSTIC_SPECS: dict[str, ServingSpec] = {
    "gemma4_e4b_vllm_w4a16_t4": replace(
        MULTISCALE_MODEL_SPECS["gemma4_e4b_vllm_w4a16"],
        run_id="gemma4_e4b_vllm_w4a16_t4",
        gpu_type="T4",
        gpu_memory_utilization=0.94,
        extra_server_args=(
            "--enable-prefix-caching", "--enforce-eager", "--max-num-seqs", "8",
            "--max-num-batched-tokens", "4096", "--skip-mm-profiling",
            "--kv-cache-memory-bytes", "1610612736",
        ),
        runtime_notes="vLLM 0.34.0 with 16-token Triton tiles and one pipeline stage for FP16 heads >256 on SM75",
    ),
}


BATCH1_EXPLORATION_SPECS: dict[str, ServingSpec] = {
    "step3_vl_10b_vllm_fp8": ServingSpec(
        run_id="step3_vl_10b_vllm_fp8",
        family="StepFun",
        model_id="stepfun-ai/Step3-VL-10B-FP8",
        total_params_b=10.0,
        active_params_b=10.0,
        arch_paradigm="Dense · Perception Encoder + Qwen3-8B + PaCoRe",
        engine="vllm",
        quantization=None,
        kv_cache_dtype="fp8",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=(
            "--enable-prefix-caching",
            "--enforce-eager",
            "--max-num-seqs",
            "8",
            "--max-num-batched-tokens",
            "4096",
        ),
        precision_label="FP8",
    ),
    "phi4_multimodal_vllm_fp16": ServingSpec(
        run_id="phi4_multimodal_vllm_fp16",
        family="Phi",
        model_id="microsoft/Phi-4-multimodal-instruct",
        total_params_b=5.6,
        active_params_b=3.8,
        arch_paradigm="Mixture-of-LoRAs Omni (Img + Native Audio)",
        engine="vllm",
        quantization=None,
        gpu_type="T4",
        max_model_len=4096,
        gpu_memory_utilization=0.92,
        supports_native_audio=True,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=(
            "--enable-lora",
            "--max-lora-rank",
            "320",
            "--enforce-eager",
            "--max-num-seqs",
            "4",
            "--max-num-batched-tokens",
            "2048",
        ),
        precision_label="FP16",
    ),
    "ui_tars_15_7b_vllm_bf16": ServingSpec(
        run_id="ui_tars_15_7b_vllm_bf16",
        family="UI-TARS",
        model_id="ByteDance-Seed/UI-TARS-1.5-7B",
        total_params_b=8.29,
        active_params_b=8.29,
        arch_paradigm="GUI Agent Specialist (Qwen2.5-VL RL)",
        engine="vllm",
        quantization=None,
        kv_cache_dtype="auto",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=(
            "--dtype",
            "bfloat16",
            "--enable-prefix-caching",
            "--enforce-eager",
            "--max-num-seqs",
            "8",
            "--max-num-batched-tokens",
            "4096",
        ),
        precision_label="BF16",
    ),
    "deepseek_vl2_tiny_vllm_fp16": ServingSpec(
        run_id="deepseek_vl2_tiny_vllm_fp16",
        family="DeepSeek",
        model_id="deepseek-ai/deepseek-vl2-tiny",
        total_params_b=3.4,
        active_params_b=1.0,
        arch_paradigm="Sparse MoE (3.4B / 1.0B Active) + MLA",
        engine="vllm",
        quantization=None,
        gpu_type="T4",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=(
            "--hf-overrides",
            '{"architectures":["DeepseekVLV2ForCausalLM"]}',
            "--enforce-eager",
            "--max-num-seqs",
            "8",
            "--max-num-batched-tokens",
            "2048",
        ),
        precision_label="FP16",
    ),
    "nemotron_nano_12b_v2_vl_fp8": ServingSpec(
        run_id="nemotron_nano_12b_v2_vl_fp8",
        family="Nemotron",
        model_id="nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-FP8",
        total_params_b=12.6,
        active_params_b=12.6,
        arch_paradigm="Hybrid Mamba-2 + Transformer VL",
        engine="vllm",
        quantization=None,
        kv_cache_dtype="fp8",
        gpu_type="L4",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=(
            "--video-pruning-rate",
            "0",
            "--enforce-eager",
            "--max-num-seqs",
            "8",
            "--max-num-batched-tokens",
            "4096",
        ),
        precision_label="FP8-ModelOpt",
    ),
    "molmo2_8b_vllm_bf16": ServingSpec(
        run_id="molmo2_8b_vllm_bf16",
        family="Molmo2",
        model_id="allenai/Molmo2-8B",
        total_params_b=9.0,
        active_params_b=9.0,
        arch_paradigm="Dense Pointing & Spatio-Temporal (Qwen3-8B + SigLIP2)",
        engine="vllm",
        quantization=None,
        kv_cache_dtype="auto",
        gpu_type="A100",
        max_model_len=16384,
        gpu_memory_utilization=0.90,
        supports_native_audio=False,
        supports_native_video=True,
        supports_gui_grounding=True,
        extra_server_args=(
            "--dtype",
            "bfloat16",
            "--enable-prefix-caching",
            "--enforce-eager",
            "--max-num-seqs",
            "8",
            "--max-num-batched-tokens",
            "16384",
        ),
        precision_label="BF16",
    ),
}


def _v2_spec(
    base: ServingSpec,
    run_id: str,
    *,
    max_model_len: int,
    max_num_seqs: int,
    server_args: tuple[str, ...],
    **overrides: Any,
) -> V2ServingSpec:
    fields = asdict(base) | overrides
    fields.update(
        run_id=run_id,
        max_model_len=max_model_len,
        extra_server_args=("--max-num-seqs", str(max_num_seqs), *server_args),
    )
    return V2ServingSpec(**fields)


V2_BENCHMARK_SPECS: dict[str, V2ServingSpec] = {
    spec.run_id: spec
    for spec in (
        _v2_spec(
            BATCH1_EXPLORATION_SPECS["molmo2_8b_vllm_bf16"],
            "v2_molmo2_8b_a100_bf16",
            max_model_len=16384,
            max_num_seqs=32,
            server_args=("--dtype", "bfloat16", "--enable-prefix-caching", "--max-num-batched-tokens", "16384"),
        ),
        _v2_spec(
            BATCH1_EXPLORATION_SPECS["step3_vl_10b_vllm_fp8"],
            "v2_step3_vl_10b_l4_fp8",
            max_model_len=12288,
            max_num_seqs=32,
            server_args=("--enable-prefix-caching", "--max-num-batched-tokens", "4096"),
            eval_max_tokens=3072,
        ),
        _v2_spec(
            GOLDEN_MODEL_SPECS["kimi_vl_a3b_vllm_fp8"],
            "v2_kimi_vl_a3b_l4_fp8",
            max_model_len=16384,
            max_num_seqs=32,
            server_args=("--enable-prefix-caching", "--max-num-batched-tokens", "2304"),
            precision_label="FP8-Online",
            eval_max_tokens=3072,
        ),
        _v2_spec(
            GOLDEN_MODEL_SPECS["qwen35_9b_vllm_fp8"],
            "v2_qwen35_9b_l4_fp8",
            max_model_len=12288,
            max_num_seqs=32,
            server_args=("--enable-prefix-caching",),
            precision_label="FP8-Dynamic",
        ),
        _v2_spec(
            GOLDEN_MODEL_SPECS["qwen3_vl_8b_vllm_fp8"],
            "v2_qwen3_vl_8b_l4_fp8",
            max_model_len=12288,
            max_num_seqs=64,
            server_args=("--enable-prefix-caching",),
            precision_label="FP8",
        ),
        _v2_spec(
            MULTISCALE_MODEL_SPECS["qwen3_vl_4b_sglang_bf16"],
            "v2_qwen3_vl_4b_l4_bf16",
            max_model_len=12288,
            max_num_seqs=64,
            server_args=("--dtype", "bfloat16", "--enable-prefix-caching"),
            engine="vllm",
        ),
        _v2_spec(
            GOLDEN_MODEL_SPECS["gemma4_12b_vllm_fp8"],
            "v2_gemma4_12b_l4_fp8",
            max_model_len=12288,
            max_num_seqs=32,
            server_args=("--enable-prefix-caching",),
            precision_label="FP8-Dynamic",
        ),
        _v2_spec(
            BATCH1_EXPLORATION_SPECS["nemotron_nano_12b_v2_vl_fp8"],
            "v2_nemotron_nano_12b_l4_fp8",
            max_model_len=12288,
            max_num_seqs=32,
            server_args=("--video-pruning-rate", "0", "--max-num-batched-tokens", "4096"),
            server_env={"VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "30"},
        ),
        _v2_spec(
            BATCH1_EXPLORATION_SPECS["ui_tars_15_7b_vllm_bf16"],
            "v2_ui_tars_15_7b_a100_bf16",
            max_model_len=12288,
            max_num_seqs=32,
            server_args=("--dtype", "bfloat16", "--enable-prefix-caching", "--max-num-batched-tokens", "4096"),
            gpu_type="A100",
        ),
        _v2_spec(
            BATCH1_EXPLORATION_SPECS["phi4_multimodal_vllm_fp16"],
            "v2_phi4_multimodal_l4_fp16",
            max_model_len=8192,
            max_num_seqs=16,
            server_args=("--dtype", "float16", "--enable-lora", "--max-lora-rank", "320"),
            gpu_type="L4",
        ),
        _v2_spec(
            MULTISCALE_MODEL_SPECS["glm46v_flash_vllm_w4a16_t4"],
            "v2_glm46v_flash_t4_awq",
            max_model_len=8192,
            max_num_seqs=16,
            server_args=(
                "--enable-prefix-caching", "--enforce-eager", "--max-num-batched-tokens", "4096",
                "--skip-mm-profiling", "--kv-cache-memory-bytes", "2147483648",
            ),
        ),
        _v2_spec(
            GOLDEN_MODEL_SPECS["minicpm_v45_8b_vllm_awq_t4"],
            "v2_minicpm_v45_8b_t4_awq",
            max_model_len=8192,
            max_num_seqs=16,
            server_args=("--enforce-eager",),
            precision_label="AWQ-INT4",
        ),
        _v2_spec(
            GOLDEN_MODEL_SPECS["minicpm_o26_8b_vllm_fp8"],
            "v2_minicpm_o26_8b_l4_bf16",
            max_model_len=8192,
            max_num_seqs=16,
            server_args=("--dtype", "bfloat16", "--enable-prefix-caching"),
            precision_label="BF16",
        ),
    )
}


def _throughput_spec(
    name: str, max_num_seqs: int, kv_cache_dtype: str, prefill_flag: str, *extra_args: str,
) -> V2ServingSpec:
    # vLLM defaults to chunked prefill on supported models. Pin it and the
    # batch budget explicitly so the seq64 pair isolates the scheduling change.
    kv_args = ("--kv-cache-dtype", "auto") if kv_cache_dtype == "auto" else ()
    return _v2_spec(
        GOLDEN_MODEL_SPECS["qwen3_vl_8b_vllm_fp8"],
        f"v2_tp_qwen3vl8b_{name}",
        max_model_len=8192,
        max_num_seqs=max_num_seqs,
        server_args=("--enable-prefix-caching", "--max-num-batched-tokens", "8192", prefill_flag, *kv_args, *extra_args),
        kv_cache_dtype=kv_cache_dtype,
        precision_label="FP8",
        skip_capability_eval=True,
    )


V2_THROUGHPUT_ABLATION_SPECS: dict[str, V2ServingSpec] = {
    spec.run_id: spec
    for spec in (
        _throughput_spec("eager_seq8", 8, "auto", "--disable-chunked-prefill", "--enforce-eager"),
        _throughput_spec("cudagraph_seq8", 8, "auto", "--disable-chunked-prefill"),
        _throughput_spec("cudagraph_seq64_fp8kv", 64, "fp8", "--disable-chunked-prefill"),
        _throughput_spec("chunked_seq64_fp8kv", 64, "fp8", "--enable-chunked-prefill"),
    )
}


EVAL_DIMENSIONS: dict[str, dict[str, str]] = {
    "mmmu_stem": {
        "title": "College-Level Cross-Disciplinary Reasoning (MMMU)",
        "dataset": "MMMU/MMMU (validation)",
        "metric": "Accuracy (%)",
    },
    "math_vista": {
        "title": "Visual Mathematical Reasoning (MathVista)",
        "dataset": "AI4Math/MathVista (testmini)",
        "metric": "Accuracy (%)",
    },
    "ocr_chart": {
        "title": "Dense OCR & Document Parsing (OCRBench)",
        "dataset": "echo840/OCRBench (test)",
        "metric": "Accuracy (%)",
    },
    "gui_grounding": {
        "title": "GUI Screen Element Grounding (ScreenSpot)",
        "dataset": "rootsautomation/ScreenSpot (test)",
        "metric": "Point-in-BBox (%)",
    },
    "video_understanding": {
        "title": "Multi-Frame Temporal Video QA (TaskMeAnything-VideoQA)",
        "dataset": "weikaih/TaskMeAnything-v1-videoqa-2024",
        "metric": "Accuracy (%)",
    },
    "audio_multimodal": {
        "title": "Audio Multimodal Understanding (MMAU + VoiceBench)",
        "dataset": "gamma-lab-umd/MMAU-test-mini + hlt-lab/voicebench",
        "metric": "Accuracy (%)",
    },
}
