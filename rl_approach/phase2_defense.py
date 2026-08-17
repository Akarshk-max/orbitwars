"""Gate 3 diagnostic: lost-planet rate, phase2 vs run-2 head-to-head.
A planet is 'lost' when it transitions from owned-by-me to owned-by-opp."""
import os, sys
import numpy as np
from kaggle_environments import make

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anchor_eval as AE

OUT = os.path.join(HERE, "run_2_outputs", "run2_phase_2_outputs")
p2 = AE.load_params(os.path.join(OUT, "ckpt_phase2.pkl"))
r2 = AE.load_params(os.path.join(OUT, "ckpt_000890.pkl"))


def play_count(seed, agents, seats):
    """seats: dict idx->label. Returns per-seat (lost, ever_owned)."""
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.reset(num_agents=2)
    prev = {}             # planet_id -> owner
    lost = {0: 0, 1: 0}
    ever = {0: set(), 1: set()}
    while not env.done:
        obs = env.steps[-1][0]["observation"]
        for p in obs["planets"]:
            pid, owner = p[0], p[1]
            if owner in (0, 1):
                ever[owner].add(pid)
            if pid in prev and prev[pid] in (0, 1) and owner != prev[pid] \
               and owner in (0, 1):
                lost[prev[pid]] += 1     # prev owner lost it
            prev[pid] = owner
        acts = [ag(obs, i) for i, ag in enumerate(agents)]
        env.step(acts)
    return {seats[i]: (lost[i], len(ever[i])) for i in seats}


tot = {"phase2": [0, 0], "run2": [0, 0]}
N = 20
for g in range(N):
    seed = 30001 + g
    seat = g % 2
    a = AE.RLAgent(p2, sample_seed=seed)
    b = AE.RLAgent(r2, sample_seed=seed)
    if seat == 0:
        agents, seats = [a, b], {0: "phase2", 1: "run2"}
    else:
        agents, seats = [b, a], {0: "run2", 1: "phase2"}
    res = play_count(seed, agents, seats)
    for k, (l, e) in res.items():
        tot[k][0] += l
        tot[k][1] += e
    print(f"g{g+1:>2} seed{seed} seat{seat}: "
          f"phase2 lost {res['phase2'][0]}/{res['phase2'][1]}  "
          f"run2 lost {res['run2'][0]}/{res['run2'][1]}", flush=True)

print(f"\n=== {N} head-to-head games ===")
for k in ("phase2", "run2"):
    l, e = tot[k]
    print(f"  {k:<7} lost {l}/{e} owned planets  "
          f"({100*l/max(e,1):.1f}% loss rate)")
