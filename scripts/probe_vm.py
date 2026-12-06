import shutil
import subprocess
import sys
import torch

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print(
    subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv"]
    )
    .decode()
    .strip()
)
print(subprocess.check_output(["df", "-h", "/content"]).decode().strip())
print(subprocess.check_output(["free", "-h"]).decode().strip())
print("uv:", shutil.which("uv"), "ffmpeg:", shutil.which("ffmpeg"))
