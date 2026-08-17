"""Unpack the original ProducerLite (exp48) planner source from the notebook
archive so we can clone it faithfully. Read-only: extracts to ./_plite_src/."""
import base64
import io
import json
import os
import re
import tarfile

NB = "public_notebooks/orbit-wars-producerlite-micro-logistics.ipynb"
nb = json.load(open(NB))
src = "".join(nb["cells"][7]["source"])

# Each archive entry is  "b64": "....."  (a long string, possibly with \n)
blocks = re.findall(r'"b64"\s*:\s*"([^"]*)"', src, re.S)
keys = re.findall(r'"(exp48_[a-z0-9_]+)"\s*:\s*\{', src)
print("archives:", keys, "blobs:", len(blocks))

out_root = "_plite_src"
os.makedirs(out_root, exist_ok=True)
for key, b64 in zip(keys, blocks):
    clean = re.sub(r"\s|\\n", "", b64)   # drop real newlines AND literal \n
    raw = base64.b64decode(clean)
    tf = tarfile.open(fileobj=io.BytesIO(raw))
    dest = os.path.join(out_root, key)
    tf.extractall(dest)
    print(f"\n=== {key} -> {dest} ({len(raw)} bytes) ===")
    for n in sorted(tf.getnames()):
        m = tf.getmember(n)
        print(("  %7d  " % m.size) + n if m.isfile() else "  <dir>    " + n)
