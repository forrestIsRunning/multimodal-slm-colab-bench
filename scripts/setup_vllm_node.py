import subprocess
import sys
import time

t0 = time.time()
print("[setup] Installing vllm + multimodal deps via uv...", flush=True)
cmd = [
    "uv",
    "pip",
    "install",
    "--system",
    "vllm",
    "qwen-vl-utils",
    "av",
    "soundfile",
    "librosa",
    "accelerate",
    "timm",
    "einops",
]
p = subprocess.run(cmd, text=True)
if p.returncode != 0:
    print(f"[setup] FAILED rc={p.returncode}", flush=True)
    sys.exit(p.returncode)

print(f"[setup] Done in {time.time() - t0:.1f}s!", flush=True)
v = subprocess.check_output(["python3", "-c", "import vllm, transformers; print('vllm=', vllm.__version__, 'transformers=', transformers.__version__)"]).decode().strip()
print("[setup] Versions:", v, flush=True)
