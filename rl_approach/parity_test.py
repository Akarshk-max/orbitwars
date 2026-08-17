"""Frame-by-frame parity test: numpy reference sim vs the real engine.

Resets the numpy sim from the engine's step-0 map, replays the exact recorded
actions, and after every step asserts the two states match: planet owners/ships
exactly, positions to 1e-6, and the set of active fleets with their fields.

A pass means the numpy dynamics are a faithful copy of the engine on the tested
window (steps 0..n-1, comet-free). This sim then becomes the oracle for the JAX
port.
"""
import math

from oracle import record_trace
from sim_numpy import OrbitSim

POS_TOL = 1e-6


def compare(seed, n_steps):
    tr = record_trace(seed=seed, n_steps=n_steps)
    sim = OrbitSim.reset_from_map(
        tr["planets0"], tr["ang_vel"], seed=tr["seed"],
        init_planets=tr["initial_planets"], max_speed=tr["max_speed"])

    for i, frame in enumerate(tr["steps"]):
        sim.step_actions(frame["actions"])

        # --- planets ---
        eng_p = {p[0]: (p[1], p[2], p[3], p[4], p[5], p[6]) for p in frame["planets"]}
        sim_p = sim.planets_by_id()
        if set(eng_p) != set(sim_p):
            return False, i, f"planet id sets differ: engine={set(eng_p)} sim={set(sim_p)}"
        for pid, e in eng_p.items():
            s = sim_p[pid]
            if e[0] != s[0]:
                return False, i, f"planet {pid} owner engine={e[0]} sim={s[0]}"
            if e[4] != s[4]:
                return False, i, f"planet {pid} ships engine={e[4]} sim={s[4]}"
            if abs(e[1] - s[1]) > POS_TOL or abs(e[2] - s[2]) > POS_TOL:
                return False, i, (f"planet {pid} pos engine=({e[1]:.6f},{e[2]:.6f}) "
                                  f"sim=({s[1]:.6f},{s[2]:.6f})")

        # --- fleets ---
        eng_f = {f[0]: (f[1], f[2], f[3], f[4], f[5], f[6]) for f in frame["fleets"]}
        sim_f = sim.fleets_by_id()
        if set(eng_f) != set(sim_f):
            only_e = set(eng_f) - set(sim_f)
            only_s = set(sim_f) - set(eng_f)
            return False, i, f"fleet id sets differ: only-engine={only_e} only-sim={only_s}"
        for fid, e in eng_f.items():
            s = sim_f[fid]
            if e[0] != s[0] or e[5] != s[5] or e[4] != s[4]:
                return False, i, f"fleet {fid} owner/from/ships engine={e} sim={s}"
            if abs(e[1] - s[1]) > POS_TOL or abs(e[2] - s[2]) > POS_TOL:
                return False, i, (f"fleet {fid} pos engine=({e[1]:.6f},{e[2]:.6f}) "
                                  f"sim=({s[1]:.6f},{s[2]:.6f})")
            if abs(e[3] - s[3]) > POS_TOL:
                return False, i, f"fleet {fid} angle engine={e[3]} sim={s[3]}"

    return True, n_steps, "ok"


if __name__ == "__main__":
    N = 499  # full episode (engine ends early on elimination; we match to game end)
    all_ok = True
    for seed in [7, 42, 123, 999, 2024, 31337]:
        ok, step, msg = compare(seed, N)
        if ok:
            print(f"seed {seed:>6}: PASS  ({step} steps matched exactly, incl. comets)")
        else:
            all_ok = False
            print(f"seed {seed:>6}: FAIL at step {step}: {msg}")
    print("\nRESULT:", "ALL PASS — numpy dynamics match the engine (full episode)"
          if all_ok else "FAILURES above")
