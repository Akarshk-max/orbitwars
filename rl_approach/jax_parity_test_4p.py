"""4-PLAYER parity: prove the fast sim reproduces the REAL Kaggle engine for
4v4 games, frame-by-frame, in float64 WITH COMETS — the same golden-rule
standard the 2p port already meets (jax_parity_test.py).

Two things are checked per seed:
  (A) MAP REPRO  — make_map(seed, num_agents=4) reproduces the engine's step-0
      4-player map exactly (ang_vel + every planet's owner/pos/ships/prod).
      The engine assigns owners 0,1,2,3 to the chosen symmetric home group;
      map geometry is identical to 2p (same RNG order), only ownership differs.
  (B) DYNAMICS   — resetting the JAX sim from that baked map + comet schedule
      and replaying the engine's own recorded 4-player actions reproduces the
      engine state (planets + fleets) every frame for a full episode.

Combat in sim_jax sums ships across NUM_AGENTS owner columns; for a 4p game we
MUST run with 4 columns or owners 2,3 are ignored. We therefore set
SJ.NUM_AGENTS = 4 HERE (module-local, before the first array/jit) rather than
flipping the shared default — features.py / train.py still build 2p tensors and
2p reward off SJ.NUM_AGENTS, so the global stays 2 until the 4p trainer lands.
"""
import jax
jax.config.update("jax_enable_x64", True)  # before any array is made

import numpy as np
import jax.numpy as jnp

import sim_jax as SJ
SJ.NUM_AGENTS = 4  # 4p combat: sum ships across all four owners (must precede jit)

from oracle import record_trace
from map_bank import make_map, map_to_arrays, bake_comets

POS_TOL = 1e-6


def actions_to_slots(p_id, actions):
    """Map [from_id,angle,ships] (for ALL players) -> per-slot (angle, ships).
    Each launch is keyed by its from-planet slot, and a planet has one owner, so
    the four players' actions never collide on a slot."""
    id_to_slot = {int(pid): i for i, pid in enumerate(p_id) if pid >= 0}
    ang = np.zeros(SJ.MAX_P)
    shp = np.zeros(SJ.MAX_P)
    for a_player in actions:
        for fid, angle, ships in a_player:
            slot = id_to_slot[fid]
            ang[slot] = angle
            shp[slot] = int(ships)
    return jnp.asarray(ang), jnp.asarray(shp)


def check_map_repro(seed, tr):
    """(A) baked 4p map == engine 4p step-0 map."""
    ang_vel, planets0 = make_map(seed, num_agents=4)
    if abs(ang_vel - tr["ang_vel"]) > 1e-9:
        return False, f"ang_vel {ang_vel} vs {tr['ang_vel']}", (ang_vel, planets0)
    eng = {p[0]: tuple(p) for p in tr["planets0"]}
    mine = {p[0]: tuple(p) for p in planets0}
    if eng != mine:
        only_e = set(eng) - set(mine)
        diffs = [pid for pid in eng if pid in mine and eng[pid] != mine[pid]]
        return False, f"planet mismatch only-eng={only_e} differing={diffs[:5]}", (ang_vel, planets0)
    # sanity: exactly four homes, owners 0..3, garrison 10 each
    homes = sorted(p[1] for p in planets0 if p[1] != -1)
    if homes != [0, 1, 2, 3]:
        return False, f"home owners {homes} != [0,1,2,3]", (ang_vel, planets0)
    return True, f"{len(planets0)} planets, 4 homes, ang_vel={ang_vel:.5f}", (ang_vel, planets0)


def check_dynamics(seed, tr, ang_vel, planets0, n_steps):
    """(B) full-episode dynamics parity vs the real 4p engine."""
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


def compare(seed, n_steps):
    tr = record_trace(seed=seed, n_steps=n_steps, num_agents=4)
    ok_map, msg_map, (ang_vel, planets0) = check_map_repro(seed, tr)
    if not ok_map:
        return False, -1, f"MAP REPRO: {msg_map}"
    ok_dyn, step, msg_dyn = check_dynamics(seed, tr, ang_vel, planets0, n_steps)
    if not ok_dyn:
        return False, step, f"DYNAMICS: {msg_dyn}"
    return True, n_steps, f"map[{msg_map}] + dynamics"


if __name__ == "__main__":
    print("backend:", jax.default_backend(), "| x64:", jax.config.read("jax_enable_x64"),
          "| NUM_AGENTS:", SJ.NUM_AGENTS)
    all_ok = True
    for seed in [7, 42, 123, 999, 2024, 31337]:
        ok, step, msg = compare(seed, 499)
        if ok:
            print(f"seed {seed:>6}: PASS (full 4p episode, incl. comets) | {msg}")
        else:
            print(f"seed {seed:>6}: FAIL @step {step}: {msg}")
        all_ok &= ok
    print("\nRESULT:", "JAX 4p sim matches the real engine (full episode)"
          if all_ok else "FAILURES above")
