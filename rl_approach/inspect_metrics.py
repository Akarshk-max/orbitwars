"""Phase summary of a training metrics.jsonl: 60-update buckets."""
import json
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "metrics.jsonl"
L = [json.loads(l) for l in open(path)]
spu = L[0]["env_steps"]  # env steps per update (B*T)
print(f"steps/update: {spu}")
hdr = ("upd", "entropy", "hold", "frac", "fleets", "eplen", "win%", "loss%", "tie%")
print(("{:>5} " * len(hdr)).format(*hdr))
for lo in range(0, L[-1]["update"] + 1, 60):
    c = [m for m in L if lo <= m["update"] < lo + 60]
    if not c:
        continue
    eps = sum(m["episodes"] for m in c) or 1
    row = (lo,
           np.mean([m["entropy"] for m in c]),
           np.mean([m["hold"] for m in c]),
           np.mean([m["frac_mean"] for m in c]),
           np.mean([m["fleets_max"] for m in c]),
           spu * len(c) / eps,
           100 * sum(m["win"] for m in c) / eps,
           100 * sum(m.get("loss_n", 0) for m in c) / eps,
           100 * sum(m["tie"] for m in c) / eps)
    print("{:>5} {:>5.2f} {:>5.2f} {:>5.2f} {:>5.0f} {:>5.0f} {:>5.1f} {:>5.1f} {:>5.1f}".format(*row))
