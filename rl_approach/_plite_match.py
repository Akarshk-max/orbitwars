"""Fidelity check for the ProducerLite val-pool clone.

(1) Verify eval_pool/producerlite_exp48 is byte-identical to the extracted
    original _plite_src/exp48_public (proves the clone is a faithful copy).
(2) Play CLONE vs ORIGINAL for 10 games in the real orbit_wars engine,
    5 with the clone as player 0 and 5 as player 1 (seat-balanced). A
    faithful clone should net ~even.

Run:  python _plite_match.py
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CLONE = os.path.join(HERE, "eval_pool", "producerlite_exp48", "main.py")
ORIG = os.path.join(HERE, "_plite_src", "exp48_public", "main.py")


def _digest(root):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in sorted(fs):
            if f.endswith(".py"):
                p = os.path.join(dp, f)
                rel = os.path.relpath(p, root).replace(os.sep, "/")
                out[rel] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def verify_identity():
    o = _digest(os.path.dirname(ORIG))
    c = _digest(os.path.dirname(CLONE))
    same = o == c
    print(f"[fidelity] {len(c)} source files | byte-identical: {same}")
    for k in sorted(c):
        if o.get(k) != c[k]:
            print(f"   DIFF  {k}")
    return same


def run_match(games=10):
    from kaggle_environments import make
    wins = {"clone": 0, "orig": 0, "tie": 0}
    rows = []
    for g in range(games):
        seat = g % 2                      # alternate: clone is p0 then p1
        agents = [CLONE, ORIG] if seat == 0 else [ORIG, CLONE]
        env = make("orbit_wars", configuration={"seed": 70001 + g}, debug=False)
        env.run(agents)
        rewards = [s["reward"] for s in env.state]
        statuses = [s["status"] for s in env.state]
        steps = env.steps[-1][0]["observation"]["step"]
        r_clone = rewards[seat]
        r_orig = rewards[1 - seat]
        if r_clone > r_orig:
            res = "clone"
        elif r_orig > r_clone:
            res = "orig"
        else:
            res = "tie"
        wins[res] += 1
        rows.append((g + 1, seat, r_clone, r_orig, steps, statuses, res))
        print(f"game {g+1:2d}/{games}  clone=seat{seat}  "
              f"reward clone={r_clone:+.0f} orig={r_orig:+.0f}  "
              f"{steps} steps  status={statuses}  -> {res.upper()}",
              flush=True)
        if "ERROR" in statuses or "TIMEOUT" in statuses:
            print("   !! engine reported ERROR/TIMEOUT — clone may be broken")
    print(f"\n[result] clone {wins['clone']}  -  {wins['orig']} orig   "
          f"(ties {wins['tie']})  over {games} games")
    # seat split
    c0 = sum(1 for r in rows if r[1] == 0 and r[6] == "clone")
    c1 = sum(1 for r in rows if r[1] == 1 and r[6] == "clone")
    print(f"[seat split] clone wins as p0: {c0}/5   as p1: {c1}/5")
    return wins


if __name__ == "__main__":
    ok = verify_identity()
    if not ok:
        print("WARNING: clone differs from original; not a faithful copy.")
    print()
    run_match()
