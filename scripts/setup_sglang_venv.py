import shutil
import subprocess
import time

t0 = time.time()
shutil.rmtree("/content/sgl_venv", ignore_errors=True)
subprocess.run(["uv", "python", "install", "3.12"], check=True)
subprocess.run(["uv", "venv", "--python", "3.12", "/content/sgl_venv"], check=True)
print("[sglang-setup] Installing sglang[all] into Python 3.12 /content/sgl_venv...", flush=True)
p = subprocess.run(
    [
        "uv",
        "pip",
        "install",
        "--python",
        "/content/sgl_venv/bin/python",
        "sglang[all]",
        "qwen-vl-utils",
        "soundfile",
        "av",
    ],
    capture_output=True,
    text=True,
)
if p.returncode != 0:
    print("[sglang-setup] stderr:", p.stderr[-1500:], flush=True)
    raise SystemExit(p.returncode)
ver = subprocess.check_output(
    ["/content/sgl_venv/bin/python", "-c", "import sglang, torch; print('sglang=', sglang.__version__, 'torch=', torch.__version__)"],
    text=True,
).strip()
print(f"[sglang-setup] Ready in {time.time()-t0:.1f}s: {ver}", flush=True)
