"""Frame-exact parity: numpy 4p inference port vs the JAX two-stream path.

Drives the real 4-player JAX sim on bank maps with random actions to populate
fleets/comets/conflict, snapshots EnvState -> numpy, then asserts:
  features_4p_np.extract_one      == features_4p._extract_one   (all 8 tensors)
  model_4p_np.apply               == model_4p.apply             (logits/beta/value)
over several seeds, steps and seats. Params = fresh init (parity is ckpt-agnostic).

Run: python parity_4p_np.py            (CPU fine)
"""
import numpy as np
import jax
import jax.numpy as jnp

import sim_jax as SJ
SJ.NUM_AGENTS = 4

import features_4p as FJ
import model_4p as MJ
import actions as A
from features import garrison_projection
from train_4p import reset_states, reset_sched, load_bank, select_fleets

import features_4p_np as FN
import model_4p_np as MN
import np_agent_4p as AN

K_FLEET = 128
SEEDS = [7, 42, 123, 999]
STEPS_SNAPSHOT = (3, 8, 14)          # snapshot after these many steps
TOL = 5e-4
TOL_VALUE = 1e-2                     # critic head: deeper cls path -> more fp
                                     # accumulation, and UNUSED for action selection
WINDOW_OPEN = 2                      # nav channel index of window_open


def idx_env(state, b):
    return jax.tree_util.tree_map(lambda x: x[b], state)


def to_np_params(params):
    return jax.tree_util.tree_map(lambda x: np.asarray(x, np.float32), params)


def select_one_np(ff, fm, fdest, fdbias):
    key = np.where(fm, fdbias[:, 0], np.inf)
    idx = np.argsort(key, kind="stable")[:K_FLEET]
    return ff[idx], fm[idx], fdest[idx], fdbias[idx]


def main():
    bank = load_bank("map_bank_4p_eval.npz")
    nmaps = bank["p_id"].shape[0]
    midx = jnp.asarray([s % nmaps for s in SEEDS], jnp.int32)
    B = midx.shape[0]
    state = reset_states(bank, midx)
    cs = reset_sched(bank, midx)

    params = MJ.init_params(jax.random.PRNGKey(0))
    np_params = to_np_params(params)

    rng = np.random.default_rng(0)
    step_fn = jax.jit(jax.vmap(SJ.step))
    merge_fn = jax.jit(jax.vmap(A.merge_n_cont))

    worst = {}
    checks = 0

    def rand_actions():
        t = rng.integers(0, SJ.MAX_P + 1, size=(B, SJ.NUM_AGENTS, SJ.MAX_P))
        f = rng.uniform(0.05, 1.0, size=(B, SJ.NUM_AGENTS, SJ.MAX_P)).astype(np.float32)
        return jnp.asarray(t, jnp.int32), jnp.asarray(f, jnp.float32)

    def record(name, a, b):
        a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
        d = float(np.abs(a - b).max()) if a.size else 0.0
        worst[name] = max(worst.get(name, 0.0), d)

    for st in range(1, max(STEPS_SNAPSHOT) + 1):
        t, f = rand_actions()
        ang, shp = merge_fn(state, t, f)
        state = step_fn(state, ang, shp, cs)

        if st not in STEPS_SNAPSHOT:
            continue
        for b in range(B):
            s_j = idx_env(state, b)
            s_n = FN.from_jax(s_j)
            o_traj, s_traj = garrison_projection(s_j)
            on, sn = FN.garrison_projection_np(s_n)
            record("proj_owner", np.asarray(o_traj), on)
            record("proj_ships", np.asarray(s_traj), sn)

            # window_open is degenerate on co-rotating/co-stationary planet
            # pairs: all planets share ang_vel, so d(tau) is constant under the
            # common rotation -> the tau-argmin is a pure tie that f32 ULP noise
            # breaks differently in numpy vs JAX (the JAX value is itself noise
            # there). Mask it out of the strict check; mixed-rotation pairs, where
            # the channel carries signal, are NOT masked and must match.
            rot = np.asarray(s_n.p_rot).astype(bool)
            same_rot = rot[:, None] == rot[None, :]

            for me in range(SJ.NUM_AGENTS):
                mej = jnp.asarray(me, jnp.int32)
                jx = FJ._extract_one(s_j, mej, o_traj, s_traj)
                npx = FN.extract_one(s_n, me, on, sn)
                names = ["pf", "pm", "ff", "fm", "nav", "battle", "fdest", "fdbias"]
                for nm, a, c in zip(names, jx, npx):
                    if nm == "nav":
                        a = np.asarray(a).copy(); c = np.asarray(c).copy()
                        a[..., WINDOW_OPEN][same_rot] = 0.0
                        c[..., WINDOW_OPEN][same_rot] = 0.0
                    record(f"feat_{nm}", a, c)
                checks += 1

                # model parity on the same (selected) inputs
                pf, pm, ff, fm, nav, battle, fdest, fdbias = jx
                ffk, fmk, fdk, fdbk = select_fleets(
                    ff[None], fm[None], fdest[None], fdbias[None])
                ffk, fmk, fdk, fdbk = ffk[0], fmk[0], fdk[0], fdbk[0]
                tl_j, beta_j, vq_j = MJ.apply(
                    params, pf, pm, ffk, fmk, nav, battle, fdk, fdbk)

                pfn, pmn, ffn, fmn, navn, battlen, fdestn, fdbiasn = npx
                ffkn, fmkn, fdkn, fdbkn = select_one_np(ffn, fmn, fdestn, fdbiasn)
                tl_n, beta_n, vq_n = MN.apply(
                    np_params, pfn, pmn, ffkn, fmkn, navn, battlen, fdkn, fdbkn)
                # only compare finite (unmasked) target logits
                fin = np.asarray(tl_j) > MJ.NEG / 2
                record("model_logits", np.asarray(tl_j)[fin], np.asarray(tl_n)[fin])
                record("model_beta", beta_j, beta_n)
                record("model_value", vq_j, vq_n)

                # action-translation parity (deterministic): same target+frac ->
                # same (angle, ships). Random decisions exercise fire/HOLD/clip.
                tgt = rng.integers(0, SJ.MAX_P + 1, size=SJ.MAX_P).astype(np.int32)
                frac = rng.uniform(0.05, 1.0, size=SJ.MAX_P).astype(np.float32)
                aj, nj = A._translate(s_j, jnp.asarray(tgt), jnp.asarray(frac), mej)
                an, nn = AN.translate(s_n, tgt, frac, me)
                # angle only matters where ships launch (nj>0)
                fired = np.asarray(nj) > 0
                record("act_ships", nj, nn)
                record("act_angle", np.asarray(aj)[fired], an[fired])

    print(f"PARITY 4p numpy vs JAX  ({checks} feature+model checks over "
          f"{len(SEEDS)} seeds x {len(STEPS_SNAPSHOT)} steps x {SJ.NUM_AGENTS} seats)")
    ok = True
    for k in sorted(worst):
        tol = TOL_VALUE if k == "model_value" else TOL
        flag = "OK  " if worst[k] <= tol else "FAIL"
        if worst[k] > tol:
            ok = False
        print(f"  {flag} {k:16s} max|Δ| = {worst[k]:.2e}  (tol {tol:.0e})")
    print("\nRESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
