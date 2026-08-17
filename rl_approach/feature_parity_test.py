"""Feature parity: features.py (JAX, from EnvState) == features_np.py (numpy,
from Kaggle obs) — frame-by-frame against REAL engine traces.

This is the gate that prevents the silently-fatal failure mode: a network
trained on one set of numbers being deployed on a subtly different set.
Same golden rule as the sim: prove parity, then trust it.

For each seed:  real engine trace (stress policy, comets exercised)
                -> replay actions into the JAX sim (float64)
                -> per step, per player: JAX features from EnvState
                   vs numpy features from the obs lists -> must match.

Fleet rows are compared as multisets (the sim compacts fleet order):
both sides sorted by (x, y, ships, owner) before elementwise comparison.

Run:  python feature_parity_test.py            (default: seeds 7, 11, 42)
      python feature_parity_test.py 5          (first 5 of the seed list)
"""
import sys
import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import jax.numpy as jnp

from oracle import record_trace, stress_actions
from map_bank import make_map, map_to_arrays, bake_comets
import sim_jax as SJ
import features as F
import features_np as FNP

ATOL = 1e-8
SEEDS = [7, 11, 42, 123, 999]


def _slots(p_id, actions):
    id2 = {int(pid): i for i, pid in enumerate(p_id) if pid >= 0}
    ang = np.zeros(SJ.MAX_P); shp = np.zeros(SJ.MAX_P)
    for ap in actions:
        for fid, a, s in ap:
            ang[id2[fid]] = a; shp[id2[fid]] = int(s)
    return jnp.asarray(ang), jnp.asarray(shp)


def _sorted_rows(rows):
    """Sort fleet feature rows by a stable geometric key (x, y, ships, owner)."""
    key = np.round(rows[:, [3, 4, 2, 0]], 6)
    order = np.lexsort(key.T[::-1])
    return rows[order]


def run_seed(seed, n_steps):
    tr = record_trace(seed=seed, n_steps=n_steps, policy=stress_actions)
    av, pl = make_map(seed, 2)
    marr = map_to_arrays(av, pl, fdtype=np.float64)
    sched = bake_comets(seed, av, pl, T=510, fdtype=np.float64)
    s = SJ.init_state(marr, av, tr["max_speed"], fdtype=jnp.float64, idtype=jnp.int64)
    cs = SJ.make_sched(sched, fdtype=jnp.float64)
    step_fn = jax.jit(SJ.step)
    def _feats(st, m):
        o_traj, s_traj = F.garrison_projection(st)
        return (F.planet_features(st, m, o_traj, s_traj),
                F.fleet_features(st, m),
                F.edge_features(st, m, o_traj, s_traj))
    feat_fns = {me: jax.jit(lambda st, m=me: _feats(st, m))
                for me in (0, 1)}
    id2slot = {int(pid): i for i, pid in enumerate(marr["p_id"]) if pid >= 0}
    ex = {me: FNP.KaggleFeatureExtractor(me, id2slot, av, tr["max_speed"])
          for me in (0, 1)}

    worst = {"planet": 0.0, "fleet": 0.0, "edge": 0.0}
    frames = 0
    for i, fr in enumerate(tr["steps"]):
        ang, shp = _slots(marr["p_id"], fr["actions"])
        s = step_fn(s, ang, shp, cs)
        frames += 1
        for me in (0, 1):
            (pf, pm), (ff, fm), E = feat_fns[me](s)
            npf, npm, nff, nE = ex[me].extract(fr["planets"], fr["fleets"], fr["step"])

            if not np.array_equal(np.asarray(pm), npm):
                return False, frames, f"step{i} me{me}: planet mask differs", worst
            e = float(np.abs(np.asarray(pf) - npf).max())
            worst["planet"] = max(worst["planet"], e)
            if e > ATOL:
                col = int(np.unravel_index(np.argmax(np.abs(np.asarray(pf) - npf)), npf.shape)[1])
                return False, frames, f"step{i} me{me}: planet feat err {e:.2e} (col {col})", worst

            e = float(np.abs(np.asarray(E) - nE).max())
            worst["edge"] = max(worst["edge"], e)
            if e > ATOL:
                return False, frames, f"step{i} me{me}: edge feat err {e:.2e}", worst

            jff = np.asarray(ff)[np.asarray(fm)]
            if jff.shape[0] != nff.shape[0]:
                return False, frames, (f"step{i} me{me}: fleet count "
                                       f"{jff.shape[0]} vs {nff.shape[0]}"), worst
            if jff.shape[0]:
                a, b = _sorted_rows(jff), _sorted_rows(nff)
                e = float(np.abs(a - b).max())
                worst["fleet"] = max(worst["fleet"], e)
                if e > ATOL:
                    col = int(np.unravel_index(np.argmax(np.abs(a - b)), a.shape)[1])
                    return False, frames, f"step{i} me{me}: fleet feat err {e:.2e} (col {col})", worst
    return True, frames, "ok", worst


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    seeds = SEEDS[:n]
    n_steps = 160  # past the step-50/150 comet spawns
    print(f"backend: {jax.default_backend()} | seeds {seeds} | {n_steps} steps each")
    print("=" * 70)
    allok = True
    for sd in seeds:
        ok, fr, msg, worst = run_seed(sd, n_steps)
        allok &= ok
        tag = "PASS" if ok else f"FAIL — {msg}"
        print(f"  seed {sd}: {tag} | {fr} frames x 2 seats | worst err "
              f"planet {worst['planet']:.2e} fleet {worst['fleet']:.2e} "
              f"edge {worst['edge']:.2e}")
    print("=" * 70)
    print("VERDICT:", "FEATURE PARITY ✓" if allok else "MISMATCH ✗")


if __name__ == "__main__":
    main()
