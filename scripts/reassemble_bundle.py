import glob
import os
import tarfile

chunks = sorted(glob.glob("/content/eb_part_*"))
if chunks and not os.path.exists("/content/eval_bundle/manifest.json"):
    with open("/content/eval_bundle.tar.gz", "wb") as out:
        for ch in chunks:
            with open(ch, "rb") as inp:
                out.write(inp.read())
            os.remove(ch)
    with tarfile.open("/content/eval_bundle.tar.gz", "r:gz") as tf:
        tf.extractall("/content", filter="data")
    print("Reassembled and extracted /content/eval_bundle! Items:", os.path.exists("/content/eval_bundle/manifest.json"))
