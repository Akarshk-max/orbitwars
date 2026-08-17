"""Ladder rung 1: does the action translation actually hit what it aims at?

For every (my planet -> target planet) pair on several real maps (including
mid-game states where orbiting planets have rotated), translate (target,
fraction) -> (angle, ships), launch it, and read back the sim's OWN impact
annotation (f_target) — an independent exact forward simulation of the fleet.

Aiming correctness is judged GEOMETRICALLY: a shot is a true MISS only if the
fleet's unobstructed straight path never comes within the target's radius
(closest continuous approach vs the target's orbit). Everything else is
physics, not aim:
  INTENDED   — annotation == chosen target
  OBSTRUCTED — path DOES enter the target radius, but something intercepted
               first (another planet in the way, or the sun) — legitimate
               consequences the policy learns about; not an aiming error
  MISS       — path never reaches the target: the aiming bug bucket

PASS: MISS rate <= 0.5%. Intended-rate is reported for context (it reflects
board congestion, not solver quality).
Run:  python action_test.py
"""
import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import jax.numpy as jnp

from map_bank import make_map, map_to_arrays, bake_comets
import sim_jax as SJ
import features as F
import actions as A

SEEDS = [7, 11, 42, 123]
WARMUPS = [0, 60, 140]      # test at game start and mid-game (planets rotated)
FRACS = [0, 4, 9]           # 10%, 50%, 100%


CENTER = 50.0


def _geometric_miss(s, src, tgt, angle, ships):
    """Closest continuous approach of the unobstructed fleet line to the
    target's (possibly orbiting) trajectory, minus the target radius.
    Negative => the path enters the target; positive => true aiming miss."""
    x = np.asarray(s.p_x); y = np.asarray(s.p_y)
    r = np.asarray(s.p_r); rot = np.asarray(s.p_rot)
    spd = float(A._speed(jnp.asarray(ships), s.max_speed))
    sx = x[src] + np.cos(angle) * (r[src] + 0.1)
    sy = y[src] + np.sin(angle) * (r[src] + 0.1)
    tt = np.linspace(0.0, float(A.HORIZON), 8001)
    fx = sx + np.cos(angle) * spd * tt
    fy = sy + np.sin(angle) * spd * tt
    if rot[tgt]:
        base = np.arctan2(y[tgt] - CENTER, x[tgt] - CENTER)
        orb = np.hypot(x[tgt] - CENTER, y[tgt] - CENTER)
        pa = base + float(s.ang_vel) * tt
        px = CENTER + orb * np.cos(pa); py = CENTER + orb * np.sin(pa)
    else:
        px, py = x[tgt], y[tgt]
    return float(np.min(np.hypot(fx - px, fy - py)) - r[tgt])


def run():
    step_fn = jax.jit(SJ.step)
    stats = {"intended": 0, "obstructed": 0, "miss": 0}
    orb_stats = {"intended": 0, "total": 0}
    worst_miss = 0.0

    for seed in SEEDS:
        av, pl = make_map(seed, 2)
        marr = map_to_arrays(av, pl, fdtype=np.float64)
        sched = bake_comets(seed, av, pl, T=510, fdtype=np.float64)
        cs = SJ.make_sched(sched, fdtype=jnp.float64)
        s0 = SJ.init_state(marr, av, fdtype=jnp.float64, idtype=jnp.int64)

        for warm in WARMUPS:
            s = s0
            for _ in range(warm):   # idle warmup: planets rotate, garrisons grow
                s = step_fn(s, jnp.zeros(SJ.MAX_P), jnp.zeros(SJ.MAX_P), cs)

            pm = np.asarray(s.p_active & F.NON_COMET)
            mine = np.asarray(s.p_active & (s.p_owner == 0)) & pm
            p_rot = np.asarray(s.p_rot)

            for src in np.where(mine)[0]:
                for tgt in np.where(pm)[0]:
                    if tgt == src:
                        continue
                    for fb in FRACS:
                        target = jnp.full(SJ.MAX_P, A.HOLD).at[src].set(int(tgt))
                        fracb = jnp.zeros(SJ.MAX_P, jnp.int64).at[src].set(fb)
                        ang, shp = A.translate(s, target, fracb, 0)
                        if float(shp[src]) < 1.0:
                            continue
                        s1 = step_fn(s, ang, shp, cs)
                        fmask = np.asarray(s1.f_active) & (
                            np.asarray(s1.f_from) == int(marr["p_id"][src]))
                        hit = (int(np.asarray(s1.f_target)[fmask][-1])
                               if fmask.any() else -9)
                        if p_rot[tgt]:
                            orb_stats["total"] += 1
                        if hit == tgt:
                            stats["intended"] += 1
                            if p_rot[tgt]:
                                orb_stats["intended"] += 1
                            continue
                        gm = _geometric_miss(s, src, tgt, float(ang[src]),
                                             float(shp[src]))
                        if gm <= 0.0:
                            stats["obstructed"] += 1
                        else:
                            stats["miss"] += 1
                            worst_miss = max(worst_miss, gm)

    total = sum(stats.values())
    miss_rate = stats["miss"] / max(total, 1)
    print(f"shots: {total} | intended {stats['intended']} "
          f"({100*stats['intended']/max(total,1):.1f}%) | obstructed "
          f"{stats['obstructed']} | true MISS {stats['miss']} "
          f"({100*miss_rate:.2f}%, worst {worst_miss:.3f}u)")
    if orb_stats["total"]:
        print(f"orbiting targets intended: {orb_stats['intended']}/"
              f"{orb_stats['total']} "
              f"({100*orb_stats['intended']/orb_stats['total']:.1f}%)")
    ok = miss_rate <= 0.005
    print("VERDICT:", "AIM OK ✓" if ok else "AIMING PROBLEM ✗")
    return ok


if __name__ == "__main__":
    run()
