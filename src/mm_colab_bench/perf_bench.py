"""OpenAI-compatible SSE streaming performance profiler for SGLang & vLLM.

Measures:
  - TTFT (Time to First Token, ms): mean, P50, P95, P99
  - TPOT / ITL (Time Per Output Token, ms/tok): mean, P50, P95
  - E2E Latency (ms)
  - Output Token Throughput (tokens/s) & Request Throughput (req/s)
  - Concurrency Sweep (c = 1, 4, 8, 16)
  - Multi-turn Prefix Cache Reuse (Cold Turn 1 vs Warm Turns 2..4)
  - Visual Resolution / Token Budget Scaling (384p vs 768p vs 1280p)
  - GPU Memory Telemetry via nvidia-smi
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import aiohttp


@dataclass
class StreamRequestMetrics:
    ok: bool
    ttft_ms: float
    e2e_ms: float
    tpot_ms: float
    prompt_tokens: int
    completion_tokens: int
    chunk_count: int
    error: str = ""


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def parse_sse_line(line: str) -> dict[str, Any] | None:
    """Parse a single `data: {...}` SSE frame from `/v1/chat/completions`."""
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return None
    payload = stripped[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def make_synthetic_bench_image_b64(width: int = 768, height: int = 768, seed: int = 0) -> str:
    """Create a deterministic structured chart+text benchmark image at controlled resolution."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    # Grid & synthetic bar chart so ViT extracts non-trivial high-frequency patches
    step = max(32, width // 16)
    for x in range(0, width, step):
        draw.line([(x, 0), (x, height)], fill=(226, 232, 240), width=1)
    for y in range(0, height, step):
        draw.line([(0, y), (width, y)], fill=(226, 232, 240), width=1)

    bars = [((seed * 37 + i * 53) % 70) + 20 for i in range(8)]
    bw = max(16, (width - 120) // 10)
    for i, val in enumerate(bars):
        x0 = 60 + i * int(bw * 1.2)
        bh = int((height - 140) * (val / 100.0))
        y0 = height - 70 - bh
        color = ((40 + i * 25) % 220, (90 + seed * 17 + i * 19) % 200, (180 - i * 15) % 240)
        draw.rectangle([x0, y0, x0 + bw, height - 70], fill=color, outline=(30, 41, 59))
        draw.text((x0 + 4, max(10, y0 - 18)), f"Q{i+1}:{val}", fill=(15, 23, 42))

    draw.text((40, 20), f"Colab VLM Serving Bench #{seed} ({width}x{height})", fill=(15, 23, 42))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def query_gpu_memory_mib() -> dict[str, float]:
    try:
        out = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                timeout=5,
            )
            .decode()
            .strip()
            .splitlines()[0]
        )
        used, total, util = [float(x.strip()) for x in out.split(",")]
        return {"vram_used_mib": used, "vram_total_mib": total, "gpu_util_pct": util}
    except Exception:
        return {"vram_used_mib": 0.0, "vram_total_mib": 0.0, "gpu_util_pct": 0.0}


async def send_streaming_chat(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 128,
    extra_body: dict[str, Any] | None = None,
) -> StreamRequestMetrics:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)

    t_start = time.perf_counter()
    t_first: float | None = None
    chunk_count = 0
    prompt_tokens = 0
    completion_tokens = 0
    char_accum = 0

    try:
        async with session.post(f"{base_url.rstrip('/')}/chat/completions", json=payload) as resp:
            if resp.status != 200:
                err_txt = await resp.text()
                return StreamRequestMetrics(
                    ok=False,
                    ttft_ms=0.0,
                    e2e_ms=(time.perf_counter() - t_start) * 1000.0,
                    tpot_ms=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    chunk_count=0,
                    error=f"HTTP {resp.status}: {err_txt[:240]}",
                )

            async for raw_bytes in resp.content:
                line = raw_bytes.decode("utf-8", errors="ignore")
                for subline in line.splitlines():
                    obj = parse_sse_line(subline)
                    if not obj:
                        continue
                    if "error" in obj and obj["error"]:
                        return StreamRequestMetrics(
                            ok=False,
                            ttft_ms=0.0,
                            e2e_ms=(time.perf_counter() - t_start) * 1000.0,
                            tpot_ms=0.0,
                            prompt_tokens=0,
                            completion_tokens=0,
                            chunk_count=0,
                            error=f"SSE error: {str(obj['error'])[:200]}",
                        )
                    usage = obj.get("usage")
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens", prompt_tokens) or prompt_tokens
                        completion_tokens = (
                            usage.get("completion_tokens", completion_tokens) or completion_tokens
                        )
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        content = (
                            delta.get("content")
                            or delta.get("reasoning_content")
                            or delta.get("reasoning")
                            or ""
                        )
                        if content:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunk_count += 1
                            char_accum += len(content)

        t_end = time.perf_counter()
        if chunk_count == 0 and prompt_tokens == 0 and completion_tokens == 0:
            return StreamRequestMetrics(
                ok=False,
                ttft_ms=0.0,
                e2e_ms=(t_end - t_start) * 1000.0,
                tpot_ms=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                chunk_count=0,
                error="Empty SSE stream (0 chunks and 0 usage tokens; likely context-length overflow)",
            )
        if t_first is None:
            t_first = t_end
        ttft_ms = (t_first - t_start) * 1000.0
        e2e_ms = (t_end - t_start) * 1000.0
        if completion_tokens <= 0:
            completion_tokens = max(chunk_count, max(1, char_accum // 4))
        decode_window_ms = max(0.0, e2e_ms - ttft_ms)
        tpot_ms = decode_window_ms / max(1, completion_tokens - 1) if completion_tokens > 1 else 0.0
        return StreamRequestMetrics(
            ok=True,
            ttft_ms=ttft_ms,
            e2e_ms=e2e_ms,
            tpot_ms=tpot_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            chunk_count=chunk_count,
        )
    except Exception as exc:
        return StreamRequestMetrics(
            ok=False,
            ttft_ms=0.0,
            e2e_ms=(time.perf_counter() - t_start) * 1000.0,
            tpot_ms=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            chunk_count=0,
            error=str(exc)[:240],
        )


def summarize_stage(
    stage_name: str,
    concurrency: int,
    wall_time_s: float,
    results: list[StreamRequestMetrics],
    gpu_mem: dict[str, float],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ok_res = [r for r in results if r.ok]
    ttfts = [r.ttft_ms for r in ok_res]
    tpots = [r.tpot_ms for r in ok_res if r.tpot_ms > 0]
    e2es = [r.e2e_ms for r in ok_res]
    total_out_toks = sum(r.completion_tokens for r in ok_res)
    total_in_toks = sum(r.prompt_tokens for r in ok_res)

    summary = {
        "stage": stage_name,
        "concurrency": concurrency,
        "num_requests": len(results),
        "num_ok": len(ok_res),
        "wall_time_s": round(wall_time_s, 3),
        "req_per_s": round(len(ok_res) / max(wall_time_s, 1e-6), 3),
        "output_tok_per_s": round(total_out_toks / max(wall_time_s, 1e-6), 2),
        "avg_prompt_tokens": round(total_in_toks / max(len(ok_res), 1), 1),
        "avg_output_tokens": round(total_out_toks / max(len(ok_res), 1), 1),
        "avg_Output_tokens": round(total_out_toks / max(len(ok_res), 1), 1),
        "ttft_mean_ms": round(sum(ttfts) / max(len(ttfts), 1), 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(percentile(ttfts, 95), 2),
        "ttft_p99_ms": round(percentile(ttfts, 99), 2),
        "tpot_mean_ms": round(sum(tpots) / max(len(tpots), 1), 2),
        "tpot_p50_ms": round(percentile(tpots, 50), 2),
        "tpot_p95_ms": round(percentile(tpots, 95), 2),
        "e2e_p50_ms": round(percentile(e2es, 50), 2),
        "e2e_p95_ms": round(percentile(e2es, 95), 2),
        **gpu_mem,
    }
    if extra_meta:
        summary.update(extra_meta)
    if len(ok_res) < len(results):
        errs = [r.error for r in results if not r.ok]
        summary["sample_error"] = errs[0] if errs else ""
    return summary


async def run_serving_benchmark_suite(
    base_url: str,
    model: str,
    concurrencies: tuple[int, ...] = (1, 4, 8, 16),
    resolutions: tuple[int, ...] = (384, 768, 1280),
    max_tokens: int = 96,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full multimodal serving benchmark: warmup, concurrency sweep, resolution sweep, prefix cache."""
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=300)
    connector = aiohttp.TCPConnector(limit=64)
    stages: list[dict[str, Any]] = []

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        # Warmup (2 requests so CUDA graphs / JIT kernels settle)
        warm_b64 = make_synthetic_bench_image_b64(512, 512, seed=999)
        warm_msg = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{warm_b64}"}},
                    {"type": "text", "text": "Briefly describe the bar heights in 2 sentences."},
                ],
            }
        ]
        for _ in range(2):
            await send_streaming_chat(session, base_url, model, warm_msg, max_tokens=32, extra_body=extra_body)

        # 1. Concurrency Sweep at 768x768 (unique images to prevent trivial cache hits)
        for conc in concurrencies:
            n_reqs = max(8, conc * 2)
            sem = asyncio.Semaphore(conc)
            payloads = []
            for i in range(n_reqs):
                b64 = make_synthetic_bench_image_b64(768, 768, seed=100 + conc * 30 + i)
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {
                                "type": "text",
                                "text": (
                                    f"Request #{i}: Identify the tallest and shortest bars Q1-Q8, "
                                    "compute their difference, and summarize the trend clearly."
                                ),
                            },
                        ],
                    }
                ]
                payloads.append(msgs)

            async def _worker(m: list[dict[str, Any]]) -> StreamRequestMetrics:
                async with sem:
                    return await send_streaming_chat(
                        session, base_url, model, m, max_tokens=max_tokens, extra_body=extra_body
                    )

            t0 = time.perf_counter()
            res = await asyncio.gather(*[_worker(m) for m in payloads])
            wall = time.perf_counter() - t0
            stages.append(
                summarize_stage(
                    f"concurrency_c{conc}",
                    concurrency=conc,
                    wall_time_s=wall,
                    results=list(res),
                    gpu_mem=query_gpu_memory_mib(),
                    extra_meta={"resolution": "768x768"},
                )
            )

        # 2. Visual Resolution / Token Budget Scaling at c=4
        for res_px in resolutions:
            n_reqs = 8
            sem = asyncio.Semaphore(4)
            payloads = []
            for i in range(n_reqs):
                b64 = make_synthetic_bench_image_b64(res_px, res_px, seed=500 + res_px + i)
                payloads.append(
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                {"type": "text", "text": "Read all Q1..Q8 bar labels and rank the top 3."},
                            ],
                        }
                    ]
                )

            async def _res_worker(m: list[dict[str, Any]]) -> StreamRequestMetrics:
                async with sem:
                    return await send_streaming_chat(
                        session, base_url, model, m, max_tokens=max_tokens, extra_body=extra_body
                    )

            t0 = time.perf_counter()
            res_list = await asyncio.gather(*[_res_worker(m) for m in payloads])
            wall = time.perf_counter() - t0
            stages.append(
                summarize_stage(
                    f"resolution_{res_px}p",
                    concurrency=4,
                    wall_time_s=wall,
                    results=list(res_list),
                    gpu_mem=query_gpu_memory_mib(),
                    extra_meta={"resolution": f"{res_px}x{res_px}"},
                )
            )

        # 3. Multi-turn Multimodal Prefix Cache Test (Turn 1 Cold vs Turns 2-5 Warm on 1024x1024 image)
        cold_results: list[StreamRequestMetrics] = []
        warm_results: list[StreamRequestMetrics] = []
        followups = [
            "What is the exact value of Q1 and Q2?",
            "Now compare Q3, Q4, and Q5 from the same chart.",
            "Which bar is the minimum across Q1 to Q8?",
            "Compute the sum of Q7 and Q8.",
        ]
        for doc_idx in range(3):
            shared_b64 = make_synthetic_bench_image_b64(1024, 1024, seed=900 + doc_idx)
            base_prefix = [
                {
                    "role": "system",
                    "content": "You are a precise financial chart analyst. Answer concisely.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{shared_b64}"}},
                        {"type": "text", "text": followups[0]},
                    ],
                },
            ]
            r_cold = await send_streaming_chat(
                session, base_url, model, base_prefix, max_tokens=48, extra_body=extra_body
            )
            cold_results.append(r_cold)
            for q in followups[1:]:
                warm_msgs = [
                    base_prefix[0],
                    base_prefix[1],
                    {"role": "assistant", "content": "Noted the chart values."},
                    {"role": "user", "content": q},
                ]
                r_warm = await send_streaming_chat(
                    session, base_url, model, warm_msgs, max_tokens=48, extra_body=extra_body
                )
                warm_results.append(r_warm)

        stages.append(
            summarize_stage(
                "prefix_cache_cold_turn1",
                concurrency=1,
                wall_time_s=sum(r.e2e_ms for r in cold_results) / 1000.0,
                results=cold_results,
                gpu_mem=query_gpu_memory_mib(),
                extra_meta={"resolution": "1024x1024"},
            )
        )
        stages.append(
            summarize_stage(
                "prefix_cache_warm_turns2_4",
                concurrency=1,
                wall_time_s=sum(r.e2e_ms for r in warm_results) / 1000.0,
                results=warm_results,
                gpu_mem=query_gpu_memory_mib(),
                extra_meta={"resolution": "1024x1024"},
            )
        )

    return {
        "model": model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stages": stages,
    }
