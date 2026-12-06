import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
from datasets import load_dataset

for name, cfg, sp in [
    ("weikaih/TaskMeAnything-v1-videoqa-2024", None, "test"),
    ("weikaih/TaskMeAnything-v1-videoqa-random", None, "train"),
    ("longhoang01/video-frame-qa-v5", None, "train"),
    ("hlt-lab/voicebench", "mmsu", "physics"),
]:
    try:
        ds = load_dataset(name, cfg, split=sp, streaming=True)
        row = next(iter(ds))
        print("OK", name, sp, {k: f"{type(v).__name__}:{str(v)[:60]}" for k, v in row.items()}, flush=True)
    except Exception as e:
        print("ERR", name, sp, e, flush=True)
