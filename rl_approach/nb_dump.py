"""Dump code cells of public notebooks (truncated) for review."""
import json
import sys

path = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
nb = json.load(open(path, encoding="utf-8"))
total = 0
for i, c in enumerate(nb.get("cells", [])):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    print(f"\n#======== cell {i} ({len(src)} chars) ========")
    print(src[:limit])
    if len(src) > limit:
        print(f"... [TRUNCATED {len(src)-limit} chars]")
    total += len(src)
print(f"\n# total code chars: {total}")
