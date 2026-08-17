"""Anchor evaluation: trained PPO checkpoint vs REAL opponents in the REAL engine.

The fast-sim metrics saturated (vs_random 1.00 from upd 75), so this answers
the only question that matters now: is the converged "hoard-and-hammer" meta
actually strong, or a self-play echo chamber? We play the checkpoint against
the heuristic agent (iter_9.py) and a scripted early-rush bot through
kaggle_environments itself.

Inference path (mirrors train.py exactly — this IS the Kaggle inference port):
  obs -> features_np.KaggleFeatureExtractor   (parity-tested vs features.py)
      -> select_fleet_tokens twin: lexsort (y, x, -ships_norm), top K_FLEET=128
      -> model.apply (raw JAX, CPU) -> mask can't-fire rows to HOLD -> sample
      -> actions.translate (the SAME jax aiming code training used)
      -> engine moves [planet_id, angle, ships]

We drive the engine manually (env.step with both seats' moves, like
oracle.record_trace), so the 1s actTimeout never bites and we can record
per-turn behavior stats (launch timing, fleet sizes) for the meta inspection.

Run:  python anchor_eval.py --games 20                  # both anchors
      python anchor_eval.py --opp iter9 --games 4       # quick look
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import jax
import jax.numpy as jnp

import model as M
import actions as A
import sim_jax as SJ
from features_np import KaggleFeatureExtractor, MAX_P, FLEET_FEAT_DIM

from kaggle_environments import make

K_FLEET = 128          # must match train.py
NEG = -1e9
COMET_SLOTS = (44, 45, 46, 47)
CENTER = 50.0

_apply = jax.jit(M.apply)


def load_params(path):
    with open(path, "rb") as fh:
        ck = pickle.load(fh)
    params = jax.tree_util.tree_map(jnp.asarray, ck["params"])
    print(f"loaded {path}: update {ck['update']}, "
          f"{ck['env_steps']:,} env steps")
    return params


# ------------------------------------------------------------ RL agent
class RLAgent:
    """One game's worth of stateful inference for the trained checkpoint.

    transform (applied to the MODEL'S VIEW only when playing seat 1; aiming
    always runs on the true state):
      None     - raw observation.
      "rot90"  - rotate +90 deg about center: my home Q4 -> Q1, enemy Q1 -> Q2.
                 Physics unchanged (rotation commutes with the dynamics).
      "mirror" - reflect y about center: my home Q4 -> Q1, enemy Q1 -> Q4.
                 Spin reverses, so the extractor computes geometry with -av
                 while presenting +av as the global feature.
    """

    def __init__(self, params, sample_seed=0, greedy=False, transform=None):
        self.params = params
        self.rng = np.random.default_rng(sample_seed)
        self.greedy = greedy
        self.transform = transform
        self.ext = None
        self.turn_log = []          # (step, n_launch, ships_sent)

    def _view(self, planets, fleets, me):
        if self.transform is None or me != 1:
            return planets, fleets
        if self.transform == "mirror":
            return ([[p[0], p[1], p[2], 100.0 - p[3], p[4], p[5], p[6]]
                     for p in planets],
                    [[f[0], f[1], f[2], 100.0 - f[3], -f[4], f[5], f[6]]
                     for f in fleets])
        if self.transform == "rot90":   # (x,y) -> (100-y, x), angle += pi/2
            return ([[p[0], p[1], 100.0 - p[3], p[2], p[4], p[5], p[6]]
                     for p in planets],
                    [[f[0], f[1], 100.0 - f[3], f[2], f[4] + math.pi / 2,
                      f[5], f[6]] for f in fleets])
        raise ValueError(self.transform)

    def _ensure_ext(self, obs, me):
        if self.ext is None:
            id2slot = {p[0]: i for i, p in enumerate(obs["initial_planets"])}
            av = obs["angular_velocity"]
            ext_av, av_g = av, None
            if self.transform == "mirror" and me == 1:
                ext_av, av_g = -av, av
            self.true_av = av
            self.ext = KaggleFeatureExtractor(
                me, id2slot, ext_av, max_speed=6.0, av_global=av_g)
        # comets appear later with fresh ids -> map onto comet slots 44-47
        live = {self.ext.id2slot[p[0]] for p in obs["planets"]
                if p[0] in self.ext.id2slot}
        free = [s for s in COMET_SLOTS if s not in live]
        for p in obs["planets"]:
            if p[0] not in self.ext.id2slot:
                self.ext.id2slot[p[0]] = free.pop(0)

    def _select_fleet_tokens(self, ff):
        """Twin of train.select_fleet_tokens: ships desc, tie x then y."""
        n = ff.shape[0]
        if n:
            order = np.lexsort((ff[:, 4], ff[:, 3], -ff[:, 2]))[:K_FLEET]
            ffk, n = ff[order], min(n, K_FLEET)
        else:
            ffk = np.zeros((0, FLEET_FEAT_DIM))
        pad = K_FLEET - ffk.shape[0]
        ffk = np.concatenate([ffk, np.zeros((pad, FLEET_FEAT_DIM))])
        fmk = np.arange(K_FLEET) < n
        return ffk, fmk

    def _sample(self, logits):
        if self.greedy:
            return logits.argmax(-1)
        g = self.rng.gumbel(size=logits.shape)
        return (logits + g).argmax(-1)

    def __call__(self, obs, me):
        planets, fleets = obs["planets"], obs["fleets"]
        step = obs.get("step", len(self.turn_log))
        self._ensure_ext(obs, me)

        vplanets, vfleets = self._view(planets, fleets, me)
        pf, pm, ff, edge = self.ext.extract(vplanets, vfleets, step)
        ffk, fmk = self._select_fleet_tokens(ff)
        tl, fl, _ = _apply(self.params,
                           jnp.asarray(pf, jnp.float32), jnp.asarray(pm),
                           jnp.asarray(ffk, jnp.float32), jnp.asarray(fmk),
                           jnp.asarray(edge, jnp.float32))
        tl, fl = np.asarray(tl), np.asarray(fl)

        (p_owner, p_x, p_y, p_r, p_ships,
         p_prod, p_active, p_rot) = self.ext._slot_arrays(planets)
        can_fire = pm & (p_owner == me) & (p_ships >= 1.0)
        hold_col = np.arange(M.N_TARGET) == M.HOLD
        tl = np.where(can_fire[:, None] | hold_col[None, :], tl, NEG)

        tgt = self._sample(tl)
        frb = self._sample(fl)

        s = SimpleNamespace(
            p_x=jnp.asarray(p_x, jnp.float32), p_y=jnp.asarray(p_y, jnp.float32),
            p_r=jnp.asarray(p_r, jnp.float32),
            p_ships=jnp.asarray(p_ships, jnp.float32),
            p_owner=jnp.asarray(p_owner, jnp.int32),
            p_active=jnp.asarray(p_active), p_rot=jnp.asarray(p_rot),
            ang_vel=jnp.float32(self.true_av), max_speed=jnp.float32(self.ext.ms))
        ang, shp = A.translate(s, jnp.asarray(tgt), jnp.asarray(frb), me)
        ang, shp = np.asarray(ang), np.asarray(shp)

        slot2id = {self.ext.id2slot[p[0]]: p[0] for p in planets}
        moves = [[slot2id[i], float(ang[i]), int(shp[i])]
                 for i in range(MAX_P) if shp[i] >= 1.0 and i in slot2id]
        self.turn_log.append(
            (int(step), len(moves), int(sum(m[2] for m in moves))))
        return moves


# ------------------------------------------------------------ rush bot
class RushBot:
    """Scripted early-aggression anchor: every turn, every owned planet with
    >= 15 ships fires 80% of its garrison at the nearest enemy planet
    (nearest neutral while no enemy planet exists). Aiming reuses
    actions.translate so shots connect on orbiting targets too."""

    MIN_G = 15
    FRAC_BIN = 7  # (7+1)/10 = 80%

    def __call__(self, obs, me):
        planets = obs["planets"]
        comet_ids = set(obs.get("comet_planet_ids", []))
        n = len(planets)
        p_owner = np.full(MAX_P, -1, np.int64)
        p_x = np.zeros(MAX_P); p_y = np.zeros(MAX_P); p_r = np.zeros(MAX_P)
        p_ships = np.zeros(MAX_P)
        p_active = np.zeros(MAX_P, bool)
        is_comet = np.zeros(MAX_P, bool)
        for i, p in enumerate(planets[:MAX_P]):
            p_owner[i] = p[1]; p_x[i] = p[2]; p_y[i] = p[3]
            p_r[i] = p[4]; p_ships[i] = p[5]
            p_active[i] = True
            is_comet[i] = p[0] in comet_ids
        orb = np.hypot(p_x - CENTER, p_y - CENTER)
        p_rot = p_active & ((orb + p_r) < 50.0) & ~is_comet

        mine = p_active & (p_owner == me) & (p_ships >= self.MIN_G)
        enemy = p_active & (p_owner != me) & (p_owner != -1) & ~is_comet
        neutral = p_active & (p_owner == -1) & ~is_comet
        targets = enemy if enemy.any() else neutral

        tgt = np.full(MAX_P, M.HOLD, np.int64)
        if targets.any():
            d = np.hypot(p_x[:, None] - p_x[None, :],
                         p_y[:, None] - p_y[None, :])
            d = np.where(targets[None, :], d, 1e18)
            tgt = np.where(mine, d.argmin(1), M.HOLD)

        s = SimpleNamespace(
            p_x=jnp.asarray(p_x, jnp.float32), p_y=jnp.asarray(p_y, jnp.float32),
            p_r=jnp.asarray(p_r, jnp.float32),
            p_ships=jnp.asarray(p_ships, jnp.float32),
            p_owner=jnp.asarray(p_owner, jnp.int32),
            p_active=jnp.asarray(p_active), p_rot=jnp.asarray(p_rot),
            ang_vel=jnp.float32(obs["angular_velocity"]),
            max_speed=jnp.float32(6.0))
        frb = np.full(MAX_P, self.FRAC_BIN)
        ang, shp = A.translate(s, jnp.asarray(tgt), jnp.asarray(frb), me)
        ang, shp = np.asarray(ang), np.asarray(shp)
        return [[planets[i][0], float(ang[i]), int(shp[i])]
                for i in range(n) if shp[i] >= 1.0]


# ------------------------------------------------------------ opponents
def make_iter9():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "iter_9", os.path.join(ROOT, "iter_9.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def play(obs, me):
        d = dict(obs)
        d["player"] = me
        return mod.agent(d)
    return play


# ------------------------------------------------------------ match runner
def play_game(seed, agents):
    """agents: [fn(obs, me) for seat 0, seat 1]. Returns (rewards, steps)."""
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.reset(num_agents=2)
    while not env.done:
        obs = env.steps[-1][0]["observation"]   # full shared view
        acts = []
        for i, ag in enumerate(agents):
            try:
                acts.append(ag(obs, i))
            except Exception:
                traceback.print_exc()
                acts.append([])
        env.step(acts)
    rewards = [env.state[i]["reward"] for i in range(2)]
    steps = env.steps[-1][0]["observation"]["step"]
    return rewards, steps


def summarize_behavior(turn_log):
    fires = [(s, n, ships) for s, n, ships in turn_log if n > 0]
    return dict(
        turns=len(turn_log),
        first_fire=fires[0][0] if fires else -1,
        n_launches=sum(n for _, n, _ in fires),
        ships_sent=sum(sh for _, _, sh in fires),
        biggest_send=max((sh for _, _, sh in fires), default=0),
        biggest_send_turn=max(fires, key=lambda f: f[2])[0] if fires else -1,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_000880.pkl")
    ap.add_argument("--opp", default="all", choices=["all", "iter9", "rush"])
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed0", type=int, default=10001)
    ap.add_argument("--out", default="anchor_results.jsonl")
    cfg = ap.parse_args()

    params = load_params(os.path.join(HERE, cfg.ckpt))
    opponents = {}
    if cfg.opp in ("all", "iter9"):
        opponents["iter9"] = make_iter9()
    if cfg.opp in ("all", "rush"):
        opponents["rush"] = RushBot()

    out_path = os.path.join(HERE, cfg.out)
    for name, opp in opponents.items():
        res = {0: [0, 0, 0], 1: [0, 0, 0]}   # seat -> [win, loss, tie]
        lens, behs = [], []
        t0 = time.time()
        for g in range(cfg.games):
            seat = g % 2
            seed = cfg.seed0 + g
            rl = RLAgent(params, sample_seed=seed, greedy=cfg.greedy)
            agents = [rl, opp] if seat == 0 else [opp, rl]
            rewards, steps = play_game(seed, agents)
            r_rl, r_op = rewards[seat], rewards[1 - seat]
            outcome = ("tie" if r_rl == r_op
                       else "win" if r_rl > r_op else "loss")
            res[seat][("win", "loss", "tie").index(outcome)] += 1
            lens.append(steps)
            beh = summarize_behavior(rl.turn_log)
            behs.append(beh)
            rec = dict(opp=name, seed=seed, rl_seat=seat, outcome=outcome,
                       steps=int(steps), **beh)
            with open(out_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[{name}] game {g+1}/{cfg.games} seed {seed} seat {seat}: "
                  f"{outcome.upper():4s} in {steps} steps | "
                  f"first_fire {beh['first_fire']} | "
                  f"launches {beh['n_launches']} | "
                  f"biggest {beh['biggest_send']}@t{beh['biggest_send_turn']} "
                  f"| {time.time()-t0:.0f}s", flush=True)

        w = res[0][0] + res[1][0]
        l = res[0][1] + res[1][1]
        t = res[0][2] + res[1][2]
        print(f"\n=== vs {name}: {w}W {l}L {t}T  "
              f"(seat0 {res[0]}, seat1 {res[1]}) | "
              f"mean len {np.mean(lens):.0f} | "
              f"mean first_fire {np.mean([b['first_fire'] for b in behs]):.0f} | "
              f"mean biggest send {np.mean([b['biggest_send'] for b in behs]):.0f}\n",
              flush=True)


if __name__ == "__main__":
    main()
