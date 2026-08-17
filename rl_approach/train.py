"""PPO self-play training for Orbit Wars — single GPU, end-to-end JAX.

Implements everything agreed in the review:
  REWARD   terminal +1/-1/0 (most ships at 500 or elimination) + potential
           shaping r += SHAPE_L * (GAMMA*phi(s') - phi(s)), phi = ship_share
           - 0.5 (policy-invariant, zero-sum preserving). GAMMA=0.999 covers
           the full 500-step episode; GAE lambda=0.95.
  MASKING  source masking lives in actions.translate (correctness-critical);
           planets that can't fire (not mine / <1 ship) are forced to HOLD by
           logit masking BEFORE sampling; the fraction head's log-prob and
           entropy are excluded whenever the sampled target is HOLD.
  SELF-PLAY learner's SEAT IS RANDOMIZED per episode (homes are 90 deg apart
           on an always-CCW board; the run-1 agent trained only seat 0 and
           won just 15% of mirror games as seat 1). The opponent each update:
           one of 8 scripted exploiters (rush/turtle/floor/sniper/vulture/
           hoarder/comet/expander, uniform, --scripted-frac, default 20%),
           else 50% latest params (mirror) / 50% pool snapshot. Pool can be
           seeded with a previous champion (--seed-pool).
  ENTROPY  SAC-style TARGET controller (default): ent_coef multiplied by
           exp(eta*(target - entropy)) each update, clipped to
           [ent-min, ent-max] — fixes the LEVEL, not the price (run 1's
           fixed floor failed to stop collapse to 0.08). --ent-target 0
           falls back to the legacy linear anneal.
  MEMORY   rollout stores raw EnvStates and recomputes features per minibatch
           (3-4x smaller than storing features). Model attends over the 48
           planet tokens + top-K_FLEET=128 fleets (by ships desc, tie x, y) —
           the exact incoming-fleet info is already aggregated into planet
           features, so the full 1024 fleet slots would be paid-for padding.
           NOTE: the Kaggle inference port must replicate select_fleet_tokens.
  DIAGNOSTICS per update: win/loss/tie + ep_len, explained_variance, entropy,
           approx_kl, clip_frac, grad_norm, hold%, mean fraction bin, active
           fleet max (MAX_F overflow watch), invalid-launch count (must be 0).
           Appended to metrics.jsonl; eval vs anchors (do-nothing, random)
           every EVAL_EVERY updates on separate envs.
  RESUME   checkpoint = params + Adam state + global env-step counter + pool
           + rng, pickled every CKPT_EVERY updates and at exit. --resume PATH.

Run (Kaggle GPU): python train.py --B 2048 --T 128 --updates 2000
Smoke (CPU):      python train.py --B 8 --T 16 --updates 2 --n-mb 2 --eval-every 0
"""
import argparse
import glob as globlib
import json
import os
import pickle
import shutil
import time
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

import sim_jax as SJ
import features as F
import model as M
import actions as A

K_FLEET = 128
NEG = -1e9


# ---------------------------------------------------------------- env batch
def load_bank(path="map_bank.npz"):
    return {k: v for k, v in np.load(path).items()}


def reset_states(bank, midx, max_speed=6.0):
    """Batched EnvState for map indices midx (B,)."""
    g = lambda k: jnp.asarray(bank[k])[midx]
    B = midx.shape[0]
    z = jnp.zeros((B, SJ.MAX_F), jnp.float32)
    zi = jnp.full((B, SJ.MAX_F), -1, jnp.int32)
    return SJ.EnvState(
        p_id=g("p_id"), p_owner=g("p_owner"), p_x=g("p_x"), p_y=g("p_y"),
        p_r=g("p_r"), p_ships=g("p_ships"),
        p_prod=g("p_prod").astype(jnp.float32), p_active=g("p_active"),
        p_orb_r=g("p_orb_r"), p_init_a=g("p_init_a"), p_rot=g("p_rot"),
        f_owner=zi, f_x=z, f_y=z, f_angle=z, f_from=zi, f_ships=z,
        f_active=jnp.zeros((B, SJ.MAX_F), bool),
        f_target=jnp.full((B, SJ.MAX_F), -2, jnp.int32),
        f_arrival=jnp.zeros((B, SJ.MAX_F), jnp.int32),
        step=jnp.zeros((B,), jnp.int32),
        ang_vel=jnp.asarray(bank["ang_vel"])[midx],
        max_speed=jnp.full((B,), max_speed, jnp.float32),
    )


def reset_sched(bank, midx):
    g = lambda k: jnp.asarray(bank[k])[midx]
    return SJ.CometSched(spawn=g("cs_spawn"), birth=g("cs_birth"),
                         move=g("cs_move"), sx=g("cs_sx"), sy=g("cs_sy"),
                         check=g("cs_check"), expire=g("cs_expire"))


def tree_where(cond, a, b):
    """Per-env select between two batched pytrees. cond: (B,)."""
    return jax.tree_util.tree_map(
        lambda x, y: jnp.where(cond.reshape((-1,) + (1,) * (x.ndim - 1)), x, y),
        a, b)


# ---------------------------------------------------------------- policy
def select_fleet_tokens(ff, fm):
    """Top-K_FLEET fleets by ships desc, tie-broken by x then y (deterministic
    total order — replicate EXACTLY in the inference port)."""
    def one(f, m):
        primary = jnp.where(m, f[:, 2], -1.0)        # ships_norm col
        order = jnp.lexsort((f[:, 4], f[:, 3], -primary))
        idx = order[:K_FLEET]
        return f[idx], m[idx]
    return jax.vmap(one)(ff, fm)


def mask_cant_fire(tl, can_fire):
    """Rows that can't fire keep only HOLD."""
    hold_col = jnp.arange(M.N_TARGET) == M.HOLD
    return jnp.where(can_fire[..., None] | hold_col, tl, NEG)


def policy_logits(params, state_b, me, proj=None):
    """me is PER-ENV (B,) int — the learner's seat differs across envs under
    seat-randomized training. proj: optional precomputed F.projection_b
    output (it is seat-independent — share it between seats and store it in
    the rollout instead of recomputing in every PPO minibatch)."""
    pf, pm, ff, fm, edge = F.extract_pe(state_b, me, proj)
    ffk, fmk = select_fleet_tokens(ff, fm)
    tl, fl, v = M.batched_apply(params, pf, pm, ffk, fmk, edge)
    can_fire = pm & (state_b.p_owner == me[:, None]) & (state_b.p_ships >= 1.0)
    return mask_cant_fire(tl, can_fire), fl, v, can_fire


def random_logits(state_b, me):
    """Uniform over valid actions (anchor opponent). me: (B,) int."""
    pm = state_b.p_active & F.NON_COMET
    can_fire = pm & (state_b.p_owner == me[:, None]) & (state_b.p_ships >= 1.0)
    valid = pm[:, None, :] & ~jnp.eye(SJ.MAX_P, dtype=bool)[None]
    valid = jnp.concatenate(
        [valid, jnp.ones(valid.shape[:2] + (1,), bool)], axis=-1)
    tl = jnp.where(valid, 0.0, NEG)
    tl = mask_cant_fire(tl, can_fire)
    fl = jnp.zeros(tl.shape[:2] + (M.N_FRACTION,))
    return tl, fl


# ---------------------------------------------------------------- predators
# Scripted opponents mixed into self-play ("predators, not fences"): they
# never constrain the learner's actions; they punish its weaknesses. Born of
# the Jun 12 leaderboard postmortem: 46 threatened planets, 7 reinforced,
# 40 lost — pure self-play never punished ignoring defense.
def _nearest(s, cand):
    """For every planet, index of the nearest candidate planet."""
    d2 = ((s.p_x[:, None] - s.p_x[None, :]) ** 2 +
          (s.p_y[:, None] - s.p_y[None, :]) ** 2)
    d2 = jnp.where(cand[None, :], d2, jnp.inf)
    return jnp.argmin(d2, axis=1)


def rush_policy(s, me):
    """Relentless early aggression: every owned planet with >=15 ships fires
    80% at the nearest enemy planet (nearest neutral while no enemy exists).
    Punishes hoarding and undefended expansion."""
    pm = s.p_active & F.NON_COMET
    mine = pm & (s.p_owner == me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    cand = jnp.where(enemy.any(), enemy, pm & (s.p_owner == -1))
    fire = mine & (s.p_ships >= 15.0) & cand.any()
    target = jnp.where(fire, _nearest(s, cand), M.HOLD)
    return target, jnp.full((SJ.MAX_P,), 7, jnp.int32)        # 80% sends


def turtle_policy(s, me):
    """Fortress play: funnels garrisons into its strongest planet (50% sends)
    until it holds a 1.5x total-ship lead, then attacks all-out (90%).
    Punishes reckless attacks into defended stacks and demonstrates the
    reinforcement pattern."""
    pm = s.p_active & F.NON_COMET
    mine = pm & (s.p_owner == me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    my_tot = ((s.p_ships * (s.p_active & (s.p_owner == me))).sum() +
              (s.f_ships * (s.f_active & (s.f_owner == me))).sum())
    en_tot = ((s.p_ships * (s.p_active & (s.p_owner != me)
                            & (s.p_owner != -1))).sum() +
              (s.f_ships * (s.f_active & (s.f_owner != me))).sum())
    attack = my_tot > 1.5 * en_tot + 20.0
    cand = jnp.where(enemy.any(), enemy, pm & (s.p_owner == -1))
    fort = jnp.argmax(jnp.where(mine, s.p_ships, -1.0))
    fire_atk = mine & attack & (s.p_ships >= 20.0) & cand.any()
    fire_rf = (mine & ~attack & (s.p_ships >= 40.0)
               & (jnp.arange(SJ.MAX_P) != fort))
    target = jnp.where(fire_atk, _nearest(s, cand),
                       jnp.where(fire_rf, fort, M.HOLD))
    frac = jnp.where(fire_atk, 8, 4).astype(jnp.int32)        # 90% / 50%
    return target, frac


def floor_rush_policy(s, me):
    """ProducerLite-discipline predator: a planet attacks ONLY when 80% of its
    garrison clears the estimated defenders at arrival (+3 overhead), aiming
    at the best production-per-eta candidate. Punishes doomed launches (run-1
    agents threw whole fleets at garrisons they couldn't beat) and punishes
    hoarding with disciplined pressure."""
    pm = s.p_active & F.NON_COMET
    mine = pm & (s.p_owner == me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    cand = enemy | (pm & (s.p_owner == -1))
    send = jnp.floor(0.8 * s.p_ships)
    d = jnp.hypot(s.p_x[:, None] - s.p_x[None, :],
                  s.p_y[:, None] - s.p_y[None, :])
    spd = F._speed(jnp.maximum(send, 1.0), s.max_speed)
    eta = d / spd[:, None]
    defenders = (s.p_ships[None, :]
                 + jnp.where(s.p_owner != -1, s.p_prod, 0.0)[None, :] * eta
                 + 3.0)
    ok = (send[:, None] >= defenders) & cand[None, :] & mine[:, None]
    score = jnp.where(ok, (s.p_prod[None, :] + 1.0) / (eta + 5.0), -1.0)
    tgt = score.argmax(axis=1)
    fire = mine & (score.max(axis=1) > 0.0) & (s.p_ships >= 10.0)
    target = jnp.where(fire, tgt, M.HOLD)
    return target, jnp.full((SJ.MAX_P,), 7, jnp.int32)      # 80% sends


# ---- exploiters (added to punish weaknesses self-play never surfaces) ----
def _eta_def(s, send):
    """(eta, defenders-at-arrival) for every (source, target) pair given a
    per-source `send` size. Same arrival model as floor_rush_policy."""
    d = jnp.hypot(s.p_x[:, None] - s.p_x[None, :],
                  s.p_y[:, None] - s.p_y[None, :])
    spd = F._speed(jnp.maximum(send, 1.0), s.max_speed)
    eta = d / spd[:, None]
    defenders = (s.p_ships[None, :]
                 + jnp.where(s.p_owner != -1, s.p_prod, 0.0)[None, :] * eta
                 + 3.0)
    return eta, defenders


def sniper_policy(s, me):
    """Economy-defense punisher: floor-discipline expansion biased HARD toward
    capturing the enemy's high-production planets. Stays economically alive
    (grabs neutrals too) while punishing under-garrisoned valuable planets
    (run-2's 40/46 loss)."""
    pm = s.p_active & F.NON_COMET
    mine = pm & (s.p_owner == me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    cand = enemy | (pm & (s.p_owner == -1))
    send = jnp.floor(0.8 * s.p_ships)
    eta, defenders = _eta_def(s, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & mine[:, None]
    base = (s.p_prod[None, :] + 1.0) / (eta + 5.0)
    snipe = jnp.where(enemy[None, :], 3.0 * s.p_prod[None, :], 0.0)
    score = jnp.where(ok, base + snipe, -1e9)
    tgt = score.argmax(axis=1)
    fire = mine & (score.max(axis=1) > -1e9) & (s.p_ships >= 10.0)
    return jnp.where(fire, tgt, M.HOLD), jnp.full((SJ.MAX_P,), 7, jnp.int32)


def vulture_policy(s, me):
    """Over-extension punisher: floor-discipline expansion biased toward the
    SOFTEST weakly-held enemy planets (<=12 ships — the ones a learner just
    drained). Stays alive (grabs neutrals too) while punishing emptied sources
    and undefended planets."""
    pm = s.p_active & F.NON_COMET
    mine = pm & (s.p_owner == me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    cand = enemy | (pm & (s.p_owner == -1))
    send = jnp.floor(0.8 * s.p_ships)
    eta, defenders = _eta_def(s, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & mine[:, None]
    base = (s.p_prod[None, :] + 1.0) / (eta + 5.0)
    soft = enemy & (s.p_ships <= 12.0)
    vult = jnp.where(soft[None, :], 5.0 / (s.p_ships[None, :] + 1.0), 0.0)
    score = jnp.where(ok, base + vult, -1e9)
    tgt = score.argmax(axis=1)
    fire = mine & (score.max(axis=1) > -1e9) & (s.p_ships >= 10.0)
    return jnp.where(fire, tgt, M.HOLD), jnp.full((SJ.MAX_P,), 7, jnp.int32)


def hoarder_policy(s, me):
    """Late-game ship-bleed punisher: banks ships, attacking only when a small
    30% send already captures a target (near-free grab) from a large planet
    (>=25). Punishes trading ships into a passive bank (score = ships@500)."""
    pm = s.p_active & F.NON_COMET
    mine = pm & (s.p_owner == me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    cand = enemy | (pm & (s.p_owner == -1))
    send = jnp.floor(0.3 * s.p_ships)
    eta, defenders = _eta_def(s, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & mine[:, None]
    score = jnp.where(ok, (s.p_prod[None, :] + 1.0) / (eta + 5.0), -1e9)
    tgt = score.argmax(axis=1)
    fire = mine & (score.max(axis=1) > -1e9) & (s.p_ships >= 25.0)
    return jnp.where(fire, tgt, M.HOLD), jnp.full((SJ.MAX_P,), 2, jnp.int32)


def comet_grabber_policy(s, me):
    """Comet-blindness punisher: floor-discipline play that strongly prefers
    nearby comets (free production spawning at steps 50/150/...). Comet aiming
    uses the orbital model, so it favours NEAR comets (small lead error)."""
    pm = s.p_active & F.NON_COMET
    mine = pm & (s.p_owner == me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    comet = s.p_active & (~F.NON_COMET) & (s.p_owner != me)
    cand = enemy | (pm & (s.p_owner == -1)) | comet
    send = jnp.floor(0.8 * s.p_ships)
    eta, defenders = _eta_def(s, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & mine[:, None]
    base = (s.p_prod[None, :] + 1.0) / (eta + 5.0)
    cbonus = jnp.where(comet[None, :], 5.0 / (eta + 1.0), 0.0)
    score = jnp.where(ok, base + cbonus, -1e9)
    tgt = score.argmax(axis=1)
    fire = mine & (score.max(axis=1) > -1e9) & (s.p_ships >= 10.0)
    return jnp.where(fire, tgt, M.HOLD), jnp.full((SJ.MAX_P,), 7, jnp.int32)


def expander_policy(s, me):
    """Slow-opening punisher: before step 120 it land-grabs the most
    production-dense reachable NEUTRALS at a low ship bar (>=8, 80% sends);
    afterwards it attacks enemies too. Punishes ceding the early economy."""
    pm = s.p_active & F.NON_COMET
    mine = pm & (s.p_owner == me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    neutral = pm & (s.p_owner == -1)
    cand = jnp.where(s.step < 120, neutral, enemy | neutral)
    send = jnp.floor(0.8 * s.p_ships)
    eta, defenders = _eta_def(s, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & mine[:, None]
    score = jnp.where(ok, 2.0 * s.p_prod[None, :] - 0.05 * eta, -1e9)
    tgt = score.argmax(axis=1)
    fire = mine & (score.max(axis=1) > -1e9) & (s.p_ships >= 8.0)
    return jnp.where(fire, tgt, M.HOLD), jnp.full((SJ.MAX_P,), 7, jnp.int32)


SCRIPTED = {1: rush_policy, 2: turtle_policy, 3: floor_rush_policy,
            4: sniper_policy, 5: vulture_policy, 6: hoarder_policy,
            7: comet_grabber_policy, 8: expander_policy}


def scripted_actions(kind, state_b, me_b):
    return jax.vmap(SCRIPTED[kind])(state_b, me_b)


def composite_logp_ent(tl, fl, tgt, frb, can_fire):
    """Sum of per-planet log-probs; fraction counted only when fired.
    Entropy normalized per fire-capable planet."""
    lt = jax.nn.log_softmax(tl, axis=-1)
    lf = jax.nn.log_softmax(fl, axis=-1)
    lp_t = jnp.take_along_axis(lt, tgt[..., None], -1)[..., 0]
    lp_f = jnp.take_along_axis(lf, frb[..., None], -1)[..., 0]
    fire = tgt != M.HOLD
    logp = (lp_t + jnp.where(fire, lp_f, 0.0)).sum(-1)              # (B,)
    pt, pfr = jnp.exp(lt), jnp.exp(lf)
    ent_t = -(jnp.where(pt > 1e-12, pt * lt, 0.0)).sum(-1)
    ent_f = -(jnp.where(pfr > 1e-12, pfr * lf, 0.0)).sum(-1)
    ent = (ent_t + jnp.where(fire, ent_f, 0.0)).sum(-1)
    ent = ent / jnp.maximum(can_fire.sum(-1), 1)
    return logp, ent


def sample(rng, tl, fl):
    k1, k2 = jax.random.split(rng)
    return jax.random.categorical(k1, tl), jax.random.categorical(k2, fl)


def phi(state_b):
    """Potential = ship_share - 0.5 (global feature col 1, seat 0)."""
    return jax.vmap(lambda s: F.global_features(s, 0)[1])(state_b)


# ---------------------------------------------------------------- optimizer
def adam_init(params):
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": zeros, "v": jax.tree_util.tree_map(jnp.zeros_like, params),
            "t": jnp.zeros((), jnp.int32)}


def adam_update(grads, opt, params, lr, b1=0.9, b2=0.999, eps=1e-8, clip=0.5):
    gnorm = jnp.sqrt(sum(jnp.sum(g * g)
                         for g in jax.tree_util.tree_leaves(grads)))
    scale = jnp.minimum(1.0, clip / (gnorm + 1e-9))
    grads = jax.tree_util.tree_map(lambda g: g * scale, grads)
    t = opt["t"] + 1
    m = jax.tree_util.tree_map(lambda mm, g: b1 * mm + (1 - b1) * g,
                               opt["m"], grads)
    v = jax.tree_util.tree_map(lambda vv, g: b2 * vv + (1 - b2) * g * g,
                               opt["v"], grads)
    mh = 1.0 - b1 ** t.astype(jnp.float32)
    vh = 1.0 - b2 ** t.astype(jnp.float32)
    params = jax.tree_util.tree_map(
        lambda p, mm, vv: p - lr * (mm / mh) / (jnp.sqrt(vv / vh) + eps),
        params, m, v)
    return params, {"m": m, "v": v, "t": t}, gnorm


# ---------------------------------------------------------------- train step
def make_train_step(cfg, S0, cs_b):
    GAMMA, LAM = cfg.gamma, cfg.lam

    def rollout(learner, opp, opp_kind, state, seat, rng):
        """seat (B,) int32: the learner's player index per env, resampled at
        every episode reset so gradients flow from BOTH roles (homes are 90
        deg apart on an always-CCW board — the seats are different games)."""
        def body(carry, _):
            st, seat, rng = carry
            rng, k0, k1, k2 = jax.random.split(rng, 4)
            proj = F.projection_b(st)          # once per state, both seats
            tl0, fl0, v0, cf0 = policy_logits(learner, st, seat, proj)
            tL, fL = sample(k0, tl0, fl0)
            lp0, _ = composite_logp_ent(tl0, fl0, tL, fL, cf0)
            if opp_kind == 0:
                tl1, fl1, _, _ = policy_logits(opp, st, 1 - seat, proj)
                tO, fO = sample(k1, tl1, fl1)
            else:
                tO, fO = scripted_actions(opp_kind, st, 1 - seat)
            s0 = (seat == 0)[:, None]
            ang, shp = jax.vmap(A.merge)(
                st, jnp.where(s0, tL, tO), jnp.where(s0, fL, fO),
                jnp.where(s0, tO, tL), jnp.where(s0, fO, fL))
            invalid = ((shp > st.p_ships + 1e-5) & (shp > 0)).sum()
            nxt = jax.vmap(SJ.step)(st, ang, shp, cs_b)
            done, _, winner = jax.vmap(SJ.outcome)(nxt)
            sign = jnp.where(seat == 0, 1.0, -1.0)
            r = cfg.shape_l * (GAMMA * phi(nxt) - phi(st)) * sign
            r = r + jnp.where(done, jnp.where(winner == seat, 1.0,
                              jnp.where(winner == 1 - seat, -1.0, 0.0)), 0.0)
            st2 = tree_where(done, S0, nxt)
            seat2 = jnp.where(done,
                              jax.random.bernoulli(k2, 0.5, seat.shape)
                              .astype(seat.dtype), seat)
            fire = (tL != M.HOLD) & cf0
            info = dict(done=done, winner=winner, seat=seat, r=r, v=v0,
                        lp=lp0, t=tL, f=fL,
                        proj_o=proj[0], proj_s=proj[1], invalid=invalid,
                        fleets=nxt.f_active.sum(-1).max(),
                        hold=1.0 - fire.sum() / jnp.maximum(cf0.sum(), 1),
                        fmean=jnp.where(fire, fL, 0).sum() /
                              jnp.maximum(fire.sum(), 1))
            return (st2, seat2, rng), (st, info)
        (state, seat, rng), (states, info) = jax.lax.scan(
            body, (state, seat, rng), None, length=cfg.T)
        _, _, v_last, _ = policy_logits(learner, state, seat)
        return state, seat, rng, states, info, v_last

    def gae(r, v, done, v_last):
        def body(carry, x):
            adv_next, v_next = carry
            r_t, v_t, d_t = x
            nd = 1.0 - d_t
            delta = r_t + GAMMA * v_next * nd - v_t
            adv = delta + GAMMA * LAM * nd * adv_next
            return (adv, v_t), adv
        _, adv = jax.lax.scan(body, (jnp.zeros_like(v_last), v_last),
                              (r, v, done.astype(jnp.float32)), reverse=True)
        return adv, adv + v

    def loss_fn(params, mb, ent_coef):
        st, seat, proj_o, proj_s, tgt, frb, lp_old, adv, ret = mb
        tl, fl, v, cf = policy_logits(params, st, seat, (proj_o, proj_s))
        lp, ent = composite_logp_ent(tl, fl, tgt, frb, cf)
        ratio = jnp.exp(lp - lp_old)
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = -jnp.minimum(ratio * adv_n,
                          jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv_n)
        v_loss = 0.5 * (v - ret) ** 2
        loss = pg.mean() + cfg.vf * v_loss.mean() - ent_coef * ent.mean()
        kl = (lp_old - lp).mean()
        clipfrac = (jnp.abs(ratio - 1.0) > cfg.clip).mean()
        return loss, (kl, clipfrac, ent.mean())

    @partial(jax.jit, static_argnames="opp_kind")
    def train_step(learner, opt, opp, state, seat, rng, ent_coef,
                   opp_kind=0):
        state, seat, rng, states, info, v_last = rollout(
            learner, opp, opp_kind, state, seat, rng)
        adv, ret = gae(info["r"], info["v"], info["done"], v_last)

        N = cfg.T * cfg.B
        flat = lambda x: x.reshape((N,) + x.shape[2:])
        states_f = jax.tree_util.tree_map(flat, states)
        data = (states_f, flat(info["seat"]),
                flat(info["proj_o"]), flat(info["proj_s"]),
                flat(info["t"]), flat(info["f"]),
                flat(info["lp"]), flat(adv), flat(ret))

        # one scanned minibatch body => ONE compiled gradient graph regardless
        # of n_mb/epochs (a python loop here makes XLA build epochs*n_mb
        # copies and compile time explodes)
        mb_size = N // cfg.n_mb
        perms = []
        for _ in range(cfg.epochs):
            rng, kp = jax.random.split(rng)
            perms.append(jax.random.permutation(kp, N)[:cfg.n_mb * mb_size]
                         .reshape(cfg.n_mb, mb_size))
        perm = jnp.concatenate(perms)            # (epochs*n_mb, mb_size)

        def mb_step(carry, idx):
            learner, opt = carry
            mb = jax.tree_util.tree_map(lambda x: x[idx], data)
            (_, (kl, cfr, ent)), g = jax.value_and_grad(
                loss_fn, has_aux=True)(learner, mb, ent_coef)
            learner, opt, gn = adam_update(g, opt, learner, cfg.lr)
            return (learner, opt), jnp.stack([kl, cfr, ent, gn])

        (learner, opt), st = jax.lax.scan(mb_step, (learner, opt), perm)
        st = st.mean(0)
        metrics = {"kl": st[0], "clipfrac": st[1], "entropy": st[2],
                   "grad_norm": st[3]}

        done, winner, seat_i = info["done"], info["winner"], info["seat"]
        eps = done.sum()
        metrics.update(
            episodes=eps,
            win=jnp.where(done & (winner == seat_i), 1, 0).sum(),
            loss_n=jnp.where(done & (winner == 1 - seat_i), 1, 0).sum(),
            tie=jnp.where(done & (winner == -1), 1, 0).sum(),
            explained_var=1.0 - ((ret - info["v"]).var() /
                                 (ret.var() + 1e-8)),
            invalid=info["invalid"].sum(),
            fleets_max=info["fleets"].max(),
            hold=info["hold"].mean(),
            frac_mean=info["fmean"].mean(),
            reward_mean=info["r"].mean(),
        )
        return learner, opt, state, seat, rng, metrics

    return train_step


# ---------------------------------------------------------------- eval
def make_eval(cfg, S0e, cs_e):
    def eval_vs(params, anchor, seat, rng):
        """Learner plays `seat` (0/1) vs anchor in {nothing, random, rush} on
        held-out maps. Returns mean score (win 1 / tie 0.5 / loss 0)."""
        B = cfg.eval_B
        me = jnp.full((B,), seat, jnp.int32)

        def body(carry, _):
            st, rng, decided, score = carry
            rng, k0, k1 = jax.random.split(rng, 3)
            tl0, fl0, _, _ = policy_logits(params, st, me)
            tL, fL = sample(k0, tl0, fl0)
            if anchor == "nothing":
                tA = jnp.full((B, SJ.MAX_P), M.HOLD)
                fA = jnp.zeros((B, SJ.MAX_P), jnp.int32)
            elif anchor == "random":
                tl1, fl1 = random_logits(st, 1 - me)
                tA, fA = sample(k1, tl1, fl1)
            else:                                   # "rush"
                tA, fA = scripted_actions(1, st, 1 - me)
            s0 = (me == 0)[:, None]
            ang, shp = jax.vmap(A.merge)(
                st, jnp.where(s0, tL, tA), jnp.where(s0, fL, fA),
                jnp.where(s0, tA, tL), jnp.where(s0, fA, fL))
            nxt = jax.vmap(SJ.step)(st, ang, shp, cs_e)
            done, _, winner = jax.vmap(SJ.outcome)(nxt)
            newly = done & ~decided
            score = jnp.where(newly, jnp.where(winner == me, 1.0,
                              jnp.where(winner == -1, 0.5, 0.0)), score)
            return (tree_where(done, S0e, nxt), rng,
                    decided | done, score), None
        init = (S0e, rng, jnp.zeros(cfg.eval_B, bool),
                jnp.zeros(cfg.eval_B))
        (_, _, decided, score), _ = jax.lax.scan(body, init, None, length=500)
        return score.sum() / jnp.maximum(decided.sum(), 1)
    return jax.jit(eval_vs, static_argnames=("anchor", "seat"))


# ---------------------------------------------------------------- main
# v2-checkpoint feature layout: 13 entity feats + 4 globals (17). v3 inserts
# 5 projection feats between them (22). Used to adapt legacy seed-pool ckpts.
_V2_PLANET_DIM, _V2_ENTITY = 17, 13


def _adapt_legacy_params(p):
    """Remap a run-1 checkpoint (17-dim planet features) onto the v3 layout
    (22): rows 0-12 keep their weights, the 5 new projection rows are zeroed,
    the 4 globals move from rows 13-16 to 18-21. The agent then plays its old
    policy, blind to the new features (edge E2/E3 semantics shifted slightly,
    so it is ~the champion, good enough for a pool opponent)."""
    w = p["proj_p"]["w"]
    if w.shape[0] != _V2_PLANET_DIM:
        return p                              # already current layout
    new = jnp.zeros((F.PLANET_FEAT_DIM, w.shape[1]), w.dtype)
    new = new.at[:_V2_ENTITY].set(w[:_V2_ENTITY])
    new = new.at[F.PLANET_FEAT_DIM - 4:].set(w[_V2_ENTITY:])
    out = dict(p)
    out["proj_p"] = dict(p["proj_p"], w=new)
    print(f"  legacy ckpt adapted: proj_p {tuple(w.shape)} -> "
          f"{tuple(new.shape)} (projection rows zeroed)")
    return out


def _load_pool_seed(path):
    with open(path, "rb") as fh:
        seedp = jax.tree_util.tree_map(jnp.asarray, pickle.load(fh)["params"])
    return _adapt_legacy_params(seedp)


def _inject_seed_pool(pool, paths, pool_max, label):
    added = []
    for path in paths:
        if not os.path.exists(path):
            print(f"WARNING: seed-pool {path} missing — skipped")
            continue
        pool.append(_load_pool_seed(path))
        added.append(os.path.basename(path))
        if len(pool) > pool_max:
            pool.pop(0)
    if added:
        print(f"pool {label} with {added}; pool {len(pool)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2048)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--shape-l", type=float, default=0.1)
    ap.add_argument("--ent0", type=float, default=0.01)
    ap.add_argument("--ent-floor", type=float, default=0.002)
    ap.add_argument("--ent-anneal", type=float, default=50e6)
    # entropy TARGET controller (SAC-style: fix the level, not the price).
    # The TARGET follows a flat-then-cosine schedule in global env steps:
    # ent_target_hi until ent_warm, cosine down to ent_target_lo by
    # ent_decay_end. --ent-target > 0 overrides with a constant target;
    # --ent-target 0 falls back to the legacy linear price anneal.
    ap.add_argument("--ent-target", type=float, default=-1.0)
    ap.add_argument("--ent-target-hi", type=float, default=1.0)
    ap.add_argument("--ent-target-lo", type=float, default=0.15)
    ap.add_argument("--ent-warm", type=float, default=40e6)
    ap.add_argument("--ent-decay-end", type=float, default=240e6)
    ap.add_argument("--ent-eta", type=float, default=0.03)
    ap.add_argument("--ent-min", type=float, default=1e-4)
    ap.add_argument("--ent-max", type=float, default=0.05)
    # Phase-3 Option B: a re-anchored late anneal of the entropy TARGET. The
    # legacy schedule (ent-warm/ent-decay-end) keys on absolute env_steps, which
    # is meaningless on a warm-start (Phase-3 resumes at ~842M, already past
    # ent-decay-end -> instant collapse to ent_target_lo). These flags instead
    # measure from the resume point. Disabled by default (constant --ent-target).
    ap.add_argument("--ent-anneal-to", type=float, default=-1.0,
                    help="if >0, cosine-anneal the entropy TARGET from "
                         "--ent-target down to this floor over "
                         "[--ent-anneal-warm, --ent-anneal-end] env steps "
                         "measured from the resume point; <=0 keeps "
                         "--ent-target constant. Designed for ONE session "
                         "(anchor resets on each resume).")
    ap.add_argument("--ent-anneal-warm", type=float, default=120e6,
                    help="hold --ent-target for this many env steps past the "
                         "resume point before annealing begins")
    ap.add_argument("--ent-anneal-end", type=float, default=320e6,
                    help="reach --ent-anneal-to by this many env steps past "
                         "the resume point")
    ap.add_argument("--scripted-frac", type=float, default=0.2,
                    help="fraction of updates whose opponent is a scripted "
                         "predator (rush/turtle 50/50) instead of "
                         "mirror/pool self-play")
    ap.add_argument("--seed-pool", nargs="+", default=None,
                    help="one or more ckpt.pkl whose params seed the opponent "
                         "pool at start / on resume (e.g. champion + prior "
                         "phase outputs)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--n-mb", type=int, default=8)
    ap.add_argument("--pool-every", type=int, default=25)
    ap.add_argument("--pool-max", type=int, default=20)
    ap.add_argument("--pool-frac", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-B", type=int, default=64)
    ap.add_argument("--ckpt-every", type=int, default=20)
    ap.add_argument("--ckpt", default="ckpt.pkl")
    ap.add_argument("--ckpt-keep", type=int, default=5,
                    help="rolling numbered history ckpt_NNNNNN.pkl kept "
                         "alongside the latest (rollback after a collapse); "
                         "0 disables")
    ap.add_argument("--metrics", default="metrics.jsonl")
    ap.add_argument("--bank", default="map_bank.npz")
    ap.add_argument("--eval-bank", default="map_bank_eval.npz",
                    help="held-out maps (disjoint seeds) for the eval anchors; "
                         "falls back to --bank if missing")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    cfg = ap.parse_args()

    bank = load_bank(cfg.bank)
    n_maps = bank["p_active"].shape[0]
    midx = jnp.arange(cfg.B) % n_maps          # env i plays map i%n forever
    S0 = reset_states(bank, midx)
    cs_b = reset_sched(bank, midx)
    # eval on HELD-OUT maps so eval_vs_* measures the game, not map memory
    if os.path.exists(cfg.eval_bank):
        ebank = load_bank(cfg.eval_bank)
        print(f"eval bank: {cfg.eval_bank} "
              f"({ebank['p_active'].shape[0]} held-out maps)")
    else:
        ebank = bank
        print(f"WARNING: {cfg.eval_bank} missing — eval reuses TRAINING maps; "
              f"eval_vs_* will overstate generalization")
    n_emaps = ebank["p_active"].shape[0]
    midx_e = jnp.arange(cfg.eval_B) % n_emaps
    S0e = reset_states(ebank, midx_e)
    cs_e = reset_sched(ebank, midx_e)

    rng = jax.random.PRNGKey(cfg.seed)
    py_rng = np.random.default_rng(cfg.seed)
    ent_coef = cfg.ent0
    if cfg.resume and os.path.exists(cfg.resume):
        with open(cfg.resume, "rb") as fh:
            ck = pickle.load(fh)
        to_dev = partial(jax.tree_util.tree_map, jnp.asarray)
        params, opt = to_dev(ck["params"]), to_dev(ck["opt"])
        pool = [to_dev(p) for p in ck["pool"]]
        env_steps, upd0 = ck["env_steps"], ck["update"]
        rng = jnp.asarray(ck["rng"])
        ent_coef = ck.get("ent_coef", ent_coef)
        print(f"resumed: update {upd0}, {env_steps:,} env steps, "
              f"pool {len(pool)}")
        # FIFO eviction drops the run-1 champion from a long run's pool; on a
        # warm-start (e.g. run-2 Phase-2) re-add it so it stays a sparring
        # opponent, exactly as --seed-pool did at run-2 Phase-1's fresh start.
        if cfg.seed_pool:
            _inject_seed_pool(pool, cfg.seed_pool, cfg.pool_max, "re-seeded")
    else:
        rng, ki = jax.random.split(rng)
        params = M.init_params(ki)
        opt = adam_init(params)
        pool, env_steps, upd0 = [], 0, 0
        if cfg.seed_pool:
            _inject_seed_pool(pool, cfg.seed_pool, cfg.pool_max, "seeded")

    train_step = make_train_step(cfg, S0, cs_b)
    eval_vs = make_eval(cfg, S0e, cs_e)
    state = S0
    rng, ks = jax.random.split(rng)
    seat = jax.random.bernoulli(ks, 0.5, (cfg.B,)).astype(jnp.int32)

    def save(update):
        ck = {"params": jax.device_get(params),
              "opt": jax.device_get(opt),
              "pool": [jax.device_get(p) for p in pool],
              "env_steps": env_steps, "update": update,
              "ent_coef": float(ent_coef),
              "rng": jax.device_get(rng)}
        tmp = cfg.ckpt + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(ck, fh)
        os.replace(tmp, cfg.ckpt)
        if cfg.ckpt_keep:
            base = cfg.ckpt[:-4] if cfg.ckpt.endswith(".pkl") else cfg.ckpt
            shutil.copyfile(cfg.ckpt, f"{base}_{update:06d}.pkl")
            hist = sorted(globlib.glob(f"{base}_[0-9]*.pkl"))
            for old in hist[:-cfg.ckpt_keep]:
                os.remove(old)

    anneal_anchor = env_steps                      # rel-step origin (resume pt)
    if cfg.ent_anneal_to > 0 and cfg.ent_target > 0:
        print(f"ent anneal (Option B): {cfg.ent_target} -> {cfg.ent_anneal_to} "
              f"over rel steps [{cfg.ent_anneal_warm/1e6:.0f}M, "
              f"{cfg.ent_anneal_end/1e6:.0f}M] from anchor "
              f"{anneal_anchor/1e6:.0f}M")

    def ent_target_now(steps):
        # Phase-3 Option B: hold --ent-target, then cosine down to
        # --ent-anneal-to over a window measured from the resume point.
        if cfg.ent_anneal_to > 0 and cfg.ent_target > 0:
            rel = steps - anneal_anchor
            if rel < cfg.ent_anneal_warm:
                return cfg.ent_target
            if rel >= cfg.ent_anneal_end:
                return cfg.ent_anneal_to
            fr = ((rel - cfg.ent_anneal_warm)
                  / (cfg.ent_anneal_end - cfg.ent_anneal_warm))
            return (cfg.ent_anneal_to + 0.5
                    * (cfg.ent_target - cfg.ent_anneal_to)
                    * (1.0 + np.cos(np.pi * fr)))   # cosine 1.8 -> floor
        if cfg.ent_target > 0:
            return cfg.ent_target                  # constant override
        if steps < cfg.ent_warm:
            return cfg.ent_target_hi               # flat exploration phase
        if steps >= cfg.ent_decay_end:
            return cfg.ent_target_lo
        fr = (steps - cfg.ent_warm) / (cfg.ent_decay_end - cfg.ent_warm)
        return (cfg.ent_target_lo + 0.5
                * (cfg.ent_target_hi - cfg.ent_target_lo)
                * (1.0 + np.cos(np.pi * fr)))      # cosine decay

    t0 = time.time()
    for update in range(upd0, cfg.updates):
        if cfg.ent_target == 0:                    # legacy linear price anneal
            frac = min(1.0, env_steps / cfg.ent_anneal)
            ent_coef = cfg.ent0 + (cfg.ent_floor - cfg.ent0) * frac
        # opponent: scripted predator / past snapshot / mirror
        if py_rng.random() < cfg.scripted_frac:
            opp_kind, opp = int(1 + py_rng.integers(8)), params
            opp_name = ("rush", "turtle", "floor", "sniper", "vulture",
                        "hoarder", "comet", "expander")[opp_kind - 1]
        elif pool and py_rng.random() > cfg.pool_frac:
            opp_kind, opp = 0, pool[py_rng.integers(len(pool))]
            opp_name = "pool"
        else:
            opp_kind, opp = 0, params
            opp_name = "mirror"
        params, opt, state, seat, rng, m = train_step(
            params, opt, opp, state, seat, rng, ent_coef,
            opp_kind=opp_kind)
        env_steps += cfg.B * cfg.T

        m = {k: float(v) for k, v in m.items()}
        m.update(update=update, env_steps=env_steps, ent_coef=ent_coef,
                 opp_kind=opp_kind,
                 sps=cfg.B * cfg.T / max(time.time() - t0, 1e-9))
        t0 = time.time()
        if cfg.ent_target != 0:                    # SAC-style controller:
            tgt_now = ent_target_now(env_steps)     # raise the price when
            m["ent_target"] = tgt_now               # entropy is under target
            ent_coef = float(np.clip(
                ent_coef * np.exp(cfg.ent_eta * (tgt_now - m["entropy"])),
                cfg.ent_min, cfg.ent_max))
        if cfg.eval_every and update % cfg.eval_every == 0:
            for name, anchor, st_ in (("eval_vs_nothing", "nothing", 0),
                                      ("eval_vs_random", "random", 0),
                                      ("eval_vs_random_s1", "random", 1),
                                      ("eval_vs_rush", "rush", 0),
                                      ("eval_vs_rush_s1", "rush", 1)):
                rng, ke = jax.random.split(rng)
                m[name] = float(eval_vs(params, anchor, st_, ke))
        with open(cfg.metrics, "a") as fh:
            fh.write(json.dumps(m) + "\n")
        wr = m["win"] / m["episodes"] if m["episodes"] else float("nan")
        print(f"upd {update} | steps {env_steps/1e6:.1f}M | "
              f"sps {m['sps']:.0f} | win {wr:.2f} "
              f"({int(m['episodes'])} eps) | ev {m['explained_var']:.2f} | "
              f"ent {m['entropy']:.2f} ec {m['ent_coef']:.4f} | "
              f"kl {m['kl']:.4f} | hold {m['hold']:.2f} | "
              f"inval {int(m['invalid'])} | fleets {int(m['fleets_max'])} | "
              f"opp {opp_name}"
              + (f" | vs_rand {m['eval_vs_random']:.2f}"
                 f"/{m['eval_vs_random_s1']:.2f} "
                 f"vs_rush {m['eval_vs_rush']:.2f}"
                 f"/{m['eval_vs_rush_s1']:.2f}"
                 if "eval_vs_random" in m else ""))

        if cfg.pool_every and (update + 1) % cfg.pool_every == 0:
            pool.append(jax.tree_util.tree_map(lambda x: x, params))
            if len(pool) > cfg.pool_max:
                pool.pop(0)
        if cfg.ckpt_every and (update + 1) % cfg.ckpt_every == 0:
            save(update + 1)
    save(cfg.updates)
    print("done.")


if __name__ == "__main__":
    main()
