"""Submission gate, three layers:

  (1) PARITY  numpy model forward == JAX model.apply, and translate_np ==
      actions.translate, on a real midgame state (fleets in flight, both
      owners, neutrals).
  (2) 2P      submission/main.py loaded as a FILE agent by kaggle_environments
      (the exact submission code path, actTimeout enforced) vs iter_9.py,
      alternating seats.
  (3) 4P      zero-shot 4-player games (2x main.py + 2x iter_9), checks the
      agent runs clean and reports placements.

Run:  python test_submission.py            (parity + 6 2p games + 2 4p games)
"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import jax
import jax.numpy as jnp

import model as M
import actions as A
from features_np import KaggleFeatureExtractor
from np_agent import (model_apply, translate_np, unflatten_params,
                      flatten_params, OrbitPolicy, K_FLEET, HOLD, MAX_P,
                      FLEET_FEAT_DIM)
from anchor_eval import RushBot, load_params

from kaggle_environments import make

MAIN = os.path.join(HERE, "submission", "main.py")
ITER9 = os.path.join(ROOT, "iter_9.py")


def midgame_obs(seed=5, steps=45):
    """Real engine state with fleets in flight (both seats rush)."""
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.reset(num_agents=2)
    bot = RushBot()
    for _ in range(steps):
        obs = env.steps[-1][0]["observation"]
        env.step([bot(obs, 0), bot(obs, 1)])
    return env.steps[-1][0]["observation"]


def test_parity(ckpt=os.path.join(HERE, "ckpt_000880.pkl")):
    with open(ckpt, "rb") as fh:
        params_np = pickle.load(fh)["params"]
    params_np = jax.tree_util.tree_map(
        lambda x: np.asarray(x, np.float32), params_np)
    params_jax = jax.tree_util.tree_map(jnp.asarray, params_np)
    # round-trip through the submission's flatten/unflatten as well
    params_rt = unflatten_params(flatten_params(params_np))

    obs = midgame_obs()
    print(f"midgame state: {len(obs['planets'])} planets, "
          f"{len(obs['fleets'])} fleets")
    ext = KaggleFeatureExtractor(
        0, {p[0]: i for i, p in enumerate(obs["initial_planets"])},
        obs["angular_velocity"])
    pf, pm, ff, edge = ext.extract(obs["planets"], obs["fleets"], 45)
    order = np.lexsort((ff[:, 4], ff[:, 3], -ff[:, 2]))[:K_FLEET]
    ffk = np.concatenate(
        [ff[order], np.zeros((K_FLEET - len(order), FLEET_FEAT_DIM))])
    fmk = np.arange(K_FLEET) < len(order)

    tl_j, fl_j, _ = M.apply(params_jax, jnp.asarray(pf, jnp.float32),
                            jnp.asarray(pm), jnp.asarray(ffk, jnp.float32),
                            jnp.asarray(fmk), jnp.asarray(edge, jnp.float32))
    tl_n, fl_n = model_apply(params_rt, pf.astype(np.float32), pm,
                             ffk.astype(np.float32), fmk,
                             edge.astype(np.float32))
    fin = np.asarray(tl_j) > -1e8                 # compare unmasked logits
    d_t = np.abs(np.asarray(tl_j) - tl_n)[fin].max()
    d_f = np.abs(np.asarray(fl_j) - fl_n).max()
    same_t = (np.asarray(tl_j).argmax(-1) == tl_n.argmax(-1)).all()
    print(f"model parity: max|target logit diff| {d_t:.2e}, "
          f"max|fraction logit diff| {d_f:.2e}, argmax identical: {same_t}")
    assert d_t < 5e-3 and d_f < 5e-3 and same_t, "MODEL PARITY FAIL"

    P = ext._slot_arrays(obs["planets"])
    p_owner, p_x, p_y, p_r, p_ships, _, p_active, p_rot = P
    rng = np.random.default_rng(0)
    tgt = rng.integers(0, MAX_P + 1, MAX_P)
    frb = rng.integers(0, 10, MAX_P)
    from types import SimpleNamespace
    s = SimpleNamespace(
        p_x=jnp.asarray(p_x, jnp.float32), p_y=jnp.asarray(p_y, jnp.float32),
        p_r=jnp.asarray(p_r, jnp.float32),
        p_ships=jnp.asarray(p_ships, jnp.float32),
        p_owner=jnp.asarray(p_owner, jnp.int32),
        p_active=jnp.asarray(p_active), p_rot=jnp.asarray(p_rot),
        ang_vel=jnp.float32(ext.av), max_speed=jnp.float32(6.0))
    ang_j, shp_j = A.translate(s, jnp.asarray(tgt), jnp.asarray(frb), 0)
    ang_n, shp_n = translate_np(p_x, p_y, p_r, p_ships, p_owner, p_active,
                                p_rot, ext.av, 6.0, tgt, frb, 0)
    fire = shp_n > 0
    d_a = np.abs(np.asarray(ang_j) - ang_n)[fire].max() if fire.any() else 0.0
    ships_ok = (np.asarray(shp_j) == shp_n).all()
    print(f"translate parity: {int(fire.sum())} firing rows, "
          f"max|angle diff| {d_a:.2e} rad, ships identical: {ships_ok}")
    assert d_a < 2e-3 and ships_ok, "TRANSLATE PARITY FAIL"
    print("PARITY OK\n")


def run_match(agents, seed):
    env = make("orbit_wars", configuration={"seed": seed}, debug=True)
    env.run(agents)
    rewards = [s["reward"] for s in env.state]
    statuses = [s["status"] for s in env.state]
    steps = env.steps[-1][0]["observation"]["step"]
    return rewards, statuses, steps


def test_2p(games=6):
    res = []
    for g in range(games):
        seat = g % 2
        agents = [MAIN, ITER9] if seat == 0 else [ITER9, MAIN]
        rewards, statuses, steps = run_match(agents, 50001 + g)
        r_rl = rewards[seat]
        out = "WIN" if r_rl == 1 and rewards[1 - seat] == -1 else \
              "TIE" if r_rl == rewards[1 - seat] else "LOSS"
        res.append(out)
        print(f"2p game {g+1}/{games} seat {seat}: {out} in {steps} steps "
              f"(statuses {statuses})", flush=True)
        assert statuses[seat] == "DONE", f"submission agent status {statuses}"
    print(f"\n2P vs iter_9: {res.count('WIN')}W "
          f"{res.count('LOSS')}L {res.count('TIE')}T\n")


def test_4p(games=2):
    for g in range(games):
        agents = [MAIN, ITER9, MAIN, ITER9]
        rewards, statuses, steps = run_match(agents, 60001 + g)
        print(f"4p game {g+1}/{games}: rewards {rewards} "
              f"statuses {statuses} in {steps} steps", flush=True)
        assert statuses[0] == "DONE" and statuses[2] == "DONE", \
            f"submission agent errored in 4p: {statuses}"
    print("\n4P: submission agent ran clean (no ERROR/TIMEOUT status)\n")


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "ckpt_000880.pkl")
    test_parity(ckpt)
    test_2p()
    test_4p()
    print("ALL SUBMISSION TESTS PASSED")
