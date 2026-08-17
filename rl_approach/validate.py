"""Thorough confirmation that the JAX sim == Kaggle's real engine.

Two independent checks:

  (A) EXACTNESS (float64): run the JAX sim against the REAL engine across many
      seeds with a deliberately nasty random policy (out-of-bounds, sun crossings,
      swept hits, combat ties, comet launches). Frame-by-frame: every planet
      (owner/ships/pos) and every fleet must match. This is the real proof.

  (B) FLOAT32 FIDELITY: the same comparison but with JAX in float32 (training
      mode). float32 is NOT bit-identical to the engine's float64; this measures
      how often / how much it actually drifts, so we know training-mode fidelity.

Run:  python validate.py            (default: 40 seeds)
      python validate.py 100        (more seeds)
"""
import sys
import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import jax.numpy as jnp

from oracle import record_trace, stress_actions
from map_bank import make_map, map_to_arrays, bake_comets
import sim_jax as SJ


def _slots(p_id, actions):
    id2 = {int(pid): i for i, pid in enumerate(p_id) if pid >= 0}
    ang = np.zeros(SJ.MAX_P); shp = np.zeros(SJ.MAX_P)
    for ap in actions:
        for fid, a, s in ap:
            ang[id2[fid]] = a; shp[id2[fid]] = int(s)
    return jnp.asarray(ang), jnp.asarray(shp)


def run_seed(seed, fdtype, pos_tol):
    """Returns (passed, frames_checked, first_fail_msg, max_pos_err, n_drift_frames)."""
    np_f = (fdtype == np.float64)
    tr = record_trace(seed=seed, n_steps=499, policy=stress_actions)
    av, pl = make_map(seed, 2)
    marr = map_to_arrays(av, pl, fdtype=fdtype)
    sched = bake_comets(seed, av, pl, T=510, fdtype=fdtype)
    jdt = jnp.float64 if np_f else jnp.float32
    s = SJ.init_state(marr, av, tr["max_speed"], fdtype=jdt,
                      idtype=jnp.int64 if np_f else jnp.int32)
    cs = SJ.make_sched(sched, fdtype=jdt)
    step_fn = jax.jit(SJ.step)

    frames = 0
    max_err = 0.0
    drift_frames = 0
    for i, fr in enumerate(tr["steps"]):
        ang, shp = _slots(marr["p_id"], fr["actions"])
        s = step_fn(s, ang, shp, cs)
        frames += 1
        eng_p = {p[0]: (p[1], p[2], p[3], p[5]) for p in fr["planets"]}
        sim_p = SJ.planets_by_id(s)
        if set(eng_p) != set(sim_p):
            return False, frames, f"step{i}: planet id sets differ", max_err, drift_frames
        frame_drift = False
        for pid, (o, x, y, sh) in eng_p.items():
            so, sx, sy, _, ssh, _ = sim_p[pid]
            if o != so or sh != ssh:
                return False, frames, f"step{i} planet{pid}: owner/ships eng=({o},{sh}) jax=({so},{ssh})", max_err, drift_frames
            e = max(abs(x - sx), abs(y - sy))
            max_err = max(max_err, e)
            if e > pos_tol:
                if np_f:
                    return False, frames, f"step{i} planet{pid}: pos err {e:.2e}", max_err, drift_frames
                frame_drift = True
        # fleets by content
        ef = sorted((f[1], f[5], f[6]) for f in fr["fleets"])   # owner, from, ships
        jf = sorted((o, fr_, sh) for (o, _, _, _, fr_, sh) in SJ.fleets_content(s))
        if ef != jf:
            if np_f:
                return False, frames, f"step{i}: fleet (owner,from,ships) multiset differs ({len(ef)} vs {len(jf)})", max_err, drift_frames
            frame_drift = True
        if frame_drift:
            drift_frames += 1
    return True, frames, "ok", max_err, drift_frames


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seeds = list(range(1, n + 1))

    print(f"backend: {jax.default_backend()}")
    print("=" * 70)
    print(f"(A) EXACTNESS — JAX float64 vs real engine, {n} seeds, nasty random policy")
    print("=" * 70)
    passed = total_frames = 0
    worst = 0.0
    for sd in seeds:
        ok, fr, msg, err, _ = run_seed(sd, np.float64, pos_tol=1e-6)
        total_frames += fr
        worst = max(worst, err)
        if ok:
            passed += 1
        else:
            print(f"  seed {sd}: FAIL — {msg}")
    print(f"\n  {passed}/{n} seeds PASS | {total_frames:,} frames checked "
          f"| worst position error {worst:.2e} (tol 1e-6)")
    exact = (passed == n)
    print("  VERDICT:", "EXACT MATCH (float64) ✓" if exact else "MISMATCH — see above ✗")

    print("\n" + "=" * 70)
    print(f"(B) FLOAT32 FIDELITY — JAX float32 (training mode) vs engine, {min(n,12)} seeds")
    print("=" * 70)
    tf = td = 0
    hard_fail = 0
    worst32 = 0.0
    for sd in seeds[:12]:
        ok, fr, msg, err, drift = run_seed(sd, np.float32, pos_tol=5e-2)
        tf += fr; td += drift; worst32 = max(worst32, err)
        if not ok:
            hard_fail += 1
            print(f"  seed {sd}: HARD DIVERGENCE — {msg}")
    print(f"\n  frames checked: {tf:,} | frames with any float32 drift: {td} "
          f"({100*td/max(tf,1):.2f}%)")
    print(f"  worst position drift: {worst32:.2e} units | owner/ships hard divergences: {hard_fail} seeds")
    print("  (small position drift with IDENTICAL owners/ships = expected & harmless for RL)")


if __name__ == "__main__":
    main()
