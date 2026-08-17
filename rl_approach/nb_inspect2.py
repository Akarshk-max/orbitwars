"""Inspect micro-logistics + vnext12: what do their big cells contain?"""
import json

for name in ("orbit-wars-producerlite-micro-logistics", "vnext12-orbit-wars"):
    nb = json.load(open(f"public_notebooks/{name}.ipynb", encoding="utf-8"))
    src = "".join("".join(c["source"]) for c in nb["cells"]
                  if c["cell_type"] == "code")
    print("=" * 20, name)
    print(src[:1200])
    print("\n--- lines mentioning .py files or write_text:")
    hits = [l.strip()[:100] for l in src.splitlines()
            if "write_text" in l or (".py" in l and "import" not in l)]
    for h in hits[:25]:
        print(" ", h)
    print(f"  ({len(hits)} total)")
