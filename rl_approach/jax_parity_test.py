"""Validate the JAX port's LOGIC against the engine, in float64 — full episode
WITH COMETS. Resets from the same baked map + comet schedule, replays the
oracle's actions, checks state every frame. Fleets compared by content multiset.
"""
import jax
jax.config.update("jax_enable_x64", True)  # before any array is made

import numpy as np
import jax.numpy as jnp

from oracle import record_trace
from map_bank import make_map, map_to_arrays, bake_comets
import sim_jax as SJ

POS_TOL = 1e-6


def actions_to_slots(p_id, actions):
    """Map [from_id,angle,ships] -> per-slot (angle, ships). p_id is the full
    MAX_P id array (comet ids included), so launches from comets map correctly."""
    id_to_slot = {int(pid): i for i, pid in enumerate(p_id) if pid >= 0}
    ang = np.zeros(SJ.MAX_P)
    shp = np.zeros(SJ.MAX_P)
    for a_player in actions:
        for fid, angle, ships in a_player:
            slot = id_to_slot[fid]
            ang[slot] = angle
            shp[slot] = int(ships)
    return jnp.asarray(ang), jnp.asarray(shp)


def compare(seed, n_steps):
    tr = record_trace(seed=seed, n_steps=n_steps)
    ang_vel, planets0 = make_map(seed, num_agents=2)
    marr = map_to_arrays(ang_vel, planets0, fdtype=np.float64)
    sched = bake_comets(seed, ang_vel, planets0, T=510, fdtype=np.float64)
    s = SJ.init_state(marr, ang_vel, tr["max_speed"], fdtype=jnp.float64, idtype=jnp.int64)
    cs = SJ.make_sched(sched, fdtype=jnp.float64)
    step_fn = jax.jit(SJ.step)

    for i, frame in enumerate(tr["steps"]):
        ang, shp = actions_to_slots(marr["p_id"], frame["actions"])
        s = step_fn(s, ang, shp, cs)

        eng_p = {p[0]: (p[1], p[2], p[3], p[5]) for p in frame["planets"]}
        sim_p = SJ.planets_by_id(s)
        if set(eng_p) != set(sim_p):
            return False, i, (f"planet id sets differ "
                              f"only-eng={set(eng_p)-set(sim_p)} only-jax={set(sim_p)-set(eng_p)}")
        for pid, (o, x, y, sh) in eng_p.items():
            so, sx, sy, _, ssh, _ = sim_p[pid]
            if o != so:
                return False, i, f"planet {pid} owner eng={o} jax={so}"
            if sh != ssh:
                return False, i, f"planet {pid} ships eng={sh} jax={ssh}"
            if abs(x - sx) > POS_TOL or abs(y - sy) > POS_TOL:
                return False, i, f"planet {pid} pos eng=({x:.6f},{y:.6f}) jax=({sx:.6f},{sy:.6f})"

        eng_f = sorted((f[1], round(f[2], 5), round(f[3], 5), round(f[4], 6), f[5], f[6])
                       for f in frame["fleets"])
        jax_f = sorted((o, round(x, 5), round(y, 5), round(an, 6), fr, sh)
                       for (o, x, y, an, fr, sh) in SJ.fleets_content(s))
        if len(eng_f) != len(jax_f):
            return False, i, f"fleet count eng={len(eng_f)} jax={len(jax_f)}"
        for e, j in zip(eng_f, jax_f):
            if e[0] != j[0] or e[4] != j[4] or e[5] != j[5]:
                return False, i, f"fleet owner/from/ships mismatch eng={e} jax={j}"
            if abs(e[1] - j[1]) > 1e-4 or abs(e[2] - j[2]) > 1e-4:
                return False, i, f"fleet pos mismatch eng={e} jax={j}"

    return True, n_steps, "ok"


if __name__ == "__main__":
    print("backend:", jax.default_backend(), "| x64:", jax.config.read("jax_enable_x64"))
    all_ok = True
    for seed in [7, 42, 123, 999, 2024, 31337]:
        ok, step, msg = compare(seed, 499)
        print(f"seed {seed:>6}: " + ("PASS (full episode, incl. comets)"
              if ok else f"FAIL @step {step}: {msg}"))
        all_ok &= ok
    print("\nRESULT:", "JAX logic matches the engine (full episode)" if all_ok else "FAILURES above")
