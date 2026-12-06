import subprocess

for cmd in [
    ["uv", "pip", "install", "--system", "--dry-run", "vllm"],
    ["uv", "pip", "install", "--system", "--dry-run", "sglang[all]"],
    ["uv", "pip", "install", "--system", "--dry-run", "datasets", "pillow", "soundfile", "librosa", "openai", "aiohttp"],
]:
    print("=== CMD:", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    print("RC:", p.returncode)
    lines = (p.stdout + "\n" + p.stderr).strip().splitlines()
    print("\n".join(lines[:15]))
    if len(lines) > 15:
        print("... total lines:", len(lines))
        print("\n".join(lines[-8:]))
