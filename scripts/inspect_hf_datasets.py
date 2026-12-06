import json
import urllib.request

from datasets import load_dataset

def check_ds(name, config=None, split="test"):
    try:
        ds = load_dataset(name, config, split=split, streaming=True)
        row = next(iter(ds))
        summary = {}
        for k, v in row.items():
            t = type(v).__name__
            if hasattr(v, "size"):
                summary[k] = f"{t}(size={v.size})"
            elif isinstance(v, dict) and "array" in v:
                summary[k] = f"Audio(sr={v.get('sampling_rate')}, len={len(v['array'])})"
            elif isinstance(v, (list, tuple)):
                summary[k] = f"{t}(len={len(v)}, sample={str(v[:3])[:80]})"
            else:
                summary[k] = f"{t}({str(v)[:80]})"
        print(f"OK {name} [{config}/{split}] -> {summary}", flush=True)
    except Exception as e:
        print(f"ERR {name} [{config}/{split}] -> {e}", flush=True)

check_ds("MMMU/MMMU", "Computer_Science", "validation")
check_ds("AI4Math/MathVista", None, "testmini")
check_ds("echo840/OCRBench", None, "test")
check_ds("rootsautomation/ScreenSpot", None, "test")
check_ds("OS-Copilot/ScreenSpot-v2", None, "train")
check_ds("hlt-lab/voicebench", "mmsu", "test")
check_ds("hlt-lab/voicebench", "sd-qa", "test")
check_ds("gamma-lab-umd/MMAU-test-mini", None, "test")

# Search HF for video QA datasets with embedded video/frames
url = "https://huggingface.co/api/datasets?search=video+qa&sort=downloads&direction=-1&limit=12"
with urllib.request.urlopen(url, timeout=8) as r:
    for it in json.loads(r.read().decode()):
        print("VIDEO_CAND:", it["id"], "dl=", it.get("downloads"), "gated=", it.get("gated"), flush=True)

for vds, cfg, sp in [
    ("lmms-lab/AISBench", None, "test"),
    ("lmms-lab/TempCompass", "multi-choice", "test"),
    ("tomg-group-umd/cinepile", None, "test"),
    ("lmms-lab/PerceptionTest", "mc_question_val", "validation"),
    ("HuggingFaceM4/Video-MME", None, "test"),
]:
    check_ds(vds, cfg, sp)
