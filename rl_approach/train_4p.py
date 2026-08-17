"""PPO 4-player self-play for Orbit Wars — single GPU, end-to-end JAX.

Implements DESIGN_4p_v2.md training:
  SELF-PLAY  all 4 seats share the learner's params -> 4 trajectories per game
             (max signal). Seats are the 4 home quadrants; the bank is
             seat-agnostic so a seat index per env suffices.
  REWARD     TERMINAL placement r = 1 - 2*rank/3  (+1 / +1/3 / -1/3 / -1) from
             outcome() scores. SHAPING potential phi = w1*my_share + w2*prod_share,
             r += shape_l*(gamma*phi' - phi)  (Ng et al. 1999 — policy-invariant).
  VALUE      DISTRIBUTIONAL quantile critic (model_4p, N_QUANT) trained with the
             quantile-huber (pinball) loss against the scalar GAE return. The mean
             quantile is the value used for GAE.
  MASKING    source masking in actions.translate; can't-fire planets forced to
             HOLD before sampling; fraction log-prob/entropy excluded on HOLD.
             Comets are not a launch source (can_fire & NON_COMET).
  ENTROPY    SAC-style target controller (reused from the 2p trainer).

NUM_AGENTS=4 is set module-local BEFORE importing features_4p / model_4p (their
4-owner code paths and combat depend on it), exactly like jax_parity_test_4p.py.

NOT YET (additive, flagged in DESIGN; do before a real long run):
  - predator / pool opponent swap-in for some seats (run-2 lesson: pure self-play
    under-teaches defense). Hook present; default is pure 4-learner self-play.
  - 4-fold symmetry augmentation (free 4x data on the symmetric board).
  - aux opponent-next-launch head (train-only representation regularizer).

Smoke (CPU): python train_4p.py --B 8 --T 8 --updates 2 --n-mb 2 --eval-every 0 \
                                --bank map_bank_4p_smoke.npz
"""
import argparse
import glob as globlib
import json
import os
import pickle
import shutil
import time
from collections import deque
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln, digamma

import sim_jax as SJ
SJ.NUM_AGENTS = 4                       # MUST precede features_4p / model_4p import

import features_4p as F
import model_4p as M
import actions as A
import predators_4p as PR                 # 4p-adapted scripted predators (change 1)

A_N = SJ.NUM_AGENTS
K_FLEET = 128
NEG = -1e9


# ---------------------------------------------------------------- Beta fraction
def _betaln(a, b):
    return gammaln(a) + gammaln(b) - gammaln(a + b)


def beta_logpdf(x, a, b):
    x = jnp.clip(x, 1e-6, 1.0 - 1e-6)
    return (a - 1.0) * jnp.log(x) + (b - 1.0) * jnp.log1p(-x) - _betaln(a, b)


def beta_entropy(a, b):
    return (_betaln(a, b) - (a - 1.0) * digamma(a) - (b - 1.0) * digamma(b)
            + (a + b - 2.0) * digamma(a + b))


# ---------------------------------------------------------------- env batch
def load_bank(path):
    return {k: v for k, v in np.load(path).items()}


def reset_states(bank, midx, max_speed=6.0):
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
        max_speed=jnp.full((B,), max_speed, jnp.float32))


def reset_sched(bank, midx):
    g = lambda k: jnp.asarray(bank[k])[midx]
    return SJ.CometSched(spawn=g("cs_spawn"), birth=g("cs_birth"),
                         move=g("cs_move"), sx=g("cs_sx"), sy=g("cs_sy"),
                         check=g("cs_check"), expire=g("cs_expire"))


def tree_where(cond, a, b):
    return jax.tree_util.tree_map(
        lambda x, y: jnp.where(cond.reshape((-1,) + (1,) * (x.ndim - 1)), x, y),
        a, b)


# ---------------------------------------------------------------- policy
def select_fleets(ff, fm, fdest, fdbias):
    """Top-K fleets by SOONEST arrival (most decision-relevant; spec §4.2).
    fdbias[:,0] = t_impact (smaller = sooner). Deterministic; gathers tokens,
    mask, dest slots and fleet->dest bias by the SAME indices."""
    def one(f, m, d, db):
        key = jnp.where(m, db[:, 0], jnp.inf)
        idx = jnp.argsort(key)[:K_FLEET]
        return f[idx], m[idx], d[idx], db[idx]
    return jax.vmap(one)(ff, fm, fdest, fdbias)


def mask_cant_fire(tl, can_fire):
    hold_col = jnp.arange(M.N_TARGET) == M.HOLD
    return jnp.where(can_fire[..., None] | hold_col, tl, NEG)


def policy_logits(params, state_b, me, proj=None):
    """me: (B,) seat per env. Returns masked target logits, Beta params
    (B,MAX_P,2), value quantiles (B,N_QUANT), can_fire."""
    pf, pm, ff, fm, nav, battle, fdest, fdbias = F.extract_pe(state_b, me, proj)
    ffk, fmk, fdk, fdbk = select_fleets(ff, fm, fdest, fdbias)
    tl, beta, vq = M.batched_apply(params, pf, pm, ffk, fmk, nav, battle, fdk, fdbk)
    can_fire = (pm & (state_b.p_owner == me[:, None]) & (state_b.p_ships >= 1.0)
                & F.NON_COMET[None, :])
    return mask_cant_fire(tl, can_fire), beta, vq, can_fire


def shared_b(state_b, proj):
    """Per-state seat-independent precompute, reused across all four seats
    (self-play): the expensive intercept/tau-scan/scatter/k-nearest run ONCE."""
    return jax.vmap(F.shared_context)(state_b, proj[0], proj[1])


def policy_logits_shared(params, state_b, me, proj, shared):
    """policy_logits using a precomputed `shared` context (extract_seat, not
    extract_pe). Bit-identical to policy_logits; only the cheap me-channels recompute."""
    pf, pm, ff, fm, nav, battle, fdest, fdbias = F.extract_seat_b(state_b, me, proj, shared)
    ffk, fmk, fdk, fdbk = select_fleets(ff, fm, fdest, fdbias)
    tl, beta, vq = M.batched_apply(params, pf, pm, ffk, fmk, nav, battle, fdk, fdbk)
    can_fire = (pm & (state_b.p_owner == me[:, None]) & (state_b.p_ships >= 1.0)
                & F.NON_COMET[None, :])
    return mask_cant_fire(tl, can_fire), beta, vq, can_fire


def random_logits(state_b, me):
    pm = state_b.p_active & F.NON_COMET
    can_fire = pm & (state_b.p_owner == me[:, None]) & (state_b.p_ships >= 1.0)
    valid = pm[:, None, :] & ~jnp.eye(SJ.MAX_P, dtype=bool)[None]
    valid = jnp.concatenate([valid, jnp.ones(valid.shape[:2] + (1,), bool)], axis=-1)
    tl = mask_cant_fire(jnp.where(valid, 0.0, NEG), can_fire)
    beta = jnp.ones(tl.shape[:2] + (2,))            # Beta(1,1) = uniform fraction
    return tl, beta


def composite_logp_ent(tl, beta, tgt, frac, can_fire):
    """Target categorical + Beta fraction (counted only when fired). Entropy
    normalized per fire-capable planet."""
    lt = jax.nn.log_softmax(tl, axis=-1)
    lp_t = jnp.take_along_axis(lt, tgt[..., None], -1)[..., 0]
    a, b = beta[..., 0], beta[..., 1]
    lp_f = beta_logpdf(frac, a, b)
    fire = tgt != M.HOLD
    logp = (lp_t + jnp.where(fire, lp_f, 0.0)).sum(-1)
    pt = jnp.exp(lt)
    ent_t = -(jnp.where(pt > 1e-12, pt * lt, 0.0)).sum(-1)
    ent_f = beta_entropy(a, b)
    ent = (ent_t + jnp.where(fire, ent_f, 0.0)).sum(-1)
    return logp, ent / jnp.maximum(can_fire.sum(-1), 1)


def sample(rng, tl, beta):
    """Target ~ categorical; fraction ~ Beta(alpha,beta), clipped off {0,1}."""
    k1, k2 = jax.random.split(rng)
    tgt = jax.random.categorical(k1, tl)
    frac = jax.random.beta(k2, beta[..., 0], beta[..., 1])
    return tgt, jnp.clip(frac, 1e-6, 1.0 - 1e-6)


def quantile_loss(vq, ret):
    """Quantile-huber (pinball, kappa=1) of N_QUANT predictions vs scalar return."""
    u = ret[:, None] - vq                              # (mb, N_QUANT)
    taus = M.QUANTILE_TAUS[None, :]
    huber = jnp.where(jnp.abs(u) <= 1.0, 0.5 * u * u, jnp.abs(u) - 0.5)
    return (jnp.abs(taus - (u < 0).astype(u.dtype)) * huber).mean(-1)


# ---------------------------------------------------------------- optimizer
def adam_init(params):
    z = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": z, "v": jax.tree_util.tree_map(jnp.zeros_like, params),
            "t": jnp.zeros((), jnp.int32)}


def adam_update(grads, opt, params, lr, b1=0.9, b2=0.999, eps=1e-8, clip=0.5):
    gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)))
    scale = jnp.minimum(1.0, clip / (gnorm + 1e-9))
    grads = jax.tree_util.tree_map(lambda g: g * scale, grads)
    t = opt["t"] + 1
    m = jax.tree_util.tree_map(lambda mm, g: b1 * mm + (1 - b1) * g, opt["m"], grads)
    v = jax.tree_util.tree_map(lambda vv, g: b2 * vv + (1 - b2) * g * g, opt["v"], grads)
    mh = 1.0 - b1 ** t.astype(jnp.float32)
    vh = 1.0 - b2 ** t.astype(jnp.float32)
    params = jax.tree_util.tree_map(
        lambda p, mm, vv: p - lr * (mm / mh) / (jnp.sqrt(vv / vh) + eps), params, m, v)
    return params, {"m": m, "v": v, "t": t}, gnorm


# ---------------------------------------------------------------- train step
def make_train_step(cfg, S0, cs_b):
    GAMMA, LAM, B = cfg.gamma, cfg.lam, cfg.B

    def phi_a(state_b, a):
        sh, ps = jax.vmap(lambda s: F.shares_for(s, a))(state_b)   # (B,),(B,)
        return cfg.shape_w1 * sh + cfg.shape_w2 * ps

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

    def opp_action(st, me_a, key, opp_kind, opp_params, proj):
        """Action for one non-learner seat. opp_kind 1..8 = 4p scripted predator;
        opp_kind 9 = a FROZEN league checkpoint (opp_params), sampled stochastically."""
        if opp_kind == 9:                                   # frozen self-play league
            tl, beta, _, _ = policy_logits(opp_params, st, me_a, proj)
            return sample(key, tl, beta)
        tA, fb = PR.scripted_actions(opp_kind, st, me_a)     # 4p predator
        return tA, (fb.astype(jnp.float32) + 1.0) / 10.0     # bin -> continuous

    def rollout(learner, state, rng, ls, opp_kind, opp_params):
        """opp_kind 0 => pure self-play: learner controls ALL four seats (all
        learn). opp_kind != 0 => learner controls the single (DYNAMIC) seat `ls`
        (change 2: variable seat), the other three are opponents — 1..8 scripted
        predator, 9 league (change 3). Only seat `ls` produces gradient."""
        selfplay = (opp_kind == 0)

        def body(carry, _):
            st, rng = carry
            rng, kk = jax.random.split(rng)
            ks = jax.random.split(kk, A_N + 1)
            proj = F.projection_b(st)
            acts_t, acts_f = [None] * A_N, [None] * A_N
            if selfplay:
                shared = shared_b(st, proj)          # seat-independent work: ONCE
                seat_t, seat_f, seat_lp, seat_v, seat_phi = [], [], [], [], []
                for a in range(A_N):
                    me = jnp.full((B,), a, jnp.int32)
                    tl, beta, vq, cf = policy_logits_shared(learner, st, me, proj, shared)
                    tA, fA = sample(ks[a], tl, beta)
                    lp, _ = composite_logp_ent(tl, beta, tA, fA, cf)
                    acts_t[a], acts_f[a] = tA, fA
                    seat_t.append(tA); seat_f.append(fA); seat_lp.append(lp)
                    seat_v.append(vq.mean(-1)); seat_phi.append(phi_a(st, a))
            else:
                me_l = jnp.full((B,), ls, jnp.int32)
                tl, beta, vq, cf = policy_logits(learner, st, me_l, proj)
                tA_l, fA_l = sample(ks[A_N], tl, beta)
                lp_l, _ = composite_logp_ent(tl, beta, tA_l, fA_l, cf)
                for a in range(A_N):                         # opponents at every seat;
                    me_a = jnp.full((B,), a, jnp.int32)      # learner overrides seat ls
                    tO, fO = opp_action(st, me_a, ks[a], opp_kind, opp_params, proj)
                    is_l = (a == ls)
                    acts_t[a] = jnp.where(is_l, tA_l, tO)
                    acts_f[a] = jnp.where(is_l, fA_l, fO)
                seat_t, seat_f = [tA_l], [fA_l]
                seat_lp, seat_v, seat_phi = [lp_l], [vq.mean(-1)], [phi_a(st, ls)]

            ang, shp = jax.vmap(A.merge_n_cont)(
                st, jnp.stack(acts_t, 1), jnp.stack(acts_f, 1))
            invalid = ((shp > st.p_ships + 1e-5) & (shp > 0)).sum()
            nxt = jax.vmap(SJ.step)(st, ang, shp, cs_b)
            done, scores, _ = jax.vmap(SJ.outcome)(nxt)   # scores (B, A)

            if selfplay:
                rs = []
                for a in range(A_N):
                    r = cfg.shape_l * (GAMMA * phi_a(nxt, a) - seat_phi[a])
                    rank = (scores > scores[:, a:a + 1]).sum(1).astype(jnp.float32)
                    rs.append(r + jnp.where(done, 1.0 - 2.0 * rank / (A_N - 1), 0.0))
            else:
                my_sc = jnp.take_along_axis(scores, jnp.full((B, 1), ls, jnp.int32), 1)
                rank = (scores > my_sc).sum(1).astype(jnp.float32)
                r = cfg.shape_l * (GAMMA * phi_a(nxt, ls) - seat_phi[0])
                rs = [r + jnp.where(done, 1.0 - 2.0 * rank / (A_N - 1), 0.0)]

            st2 = tree_where(done, S0, nxt)
            info = dict(done=done, scores=scores, invalid=invalid,
                        fleets=nxt.f_active.sum(-1).max(),
                        proj_o=proj[0], proj_s=proj[1],
                        r=jnp.stack(rs, 1), v=jnp.stack(seat_v, 1),
                        lp=jnp.stack(seat_lp, 1), t=jnp.stack(seat_t, 1),
                        f=jnp.stack(seat_f, 1))
            return (st2, rng), (st, info)

        (state, rng), (states, info) = jax.lax.scan(
            body, (state, rng), None, length=cfg.T)
        if selfplay:
            pj = F.projection_b(state); sh = shared_b(state, pj)
            vlast = [policy_logits_shared(learner, state, jnp.full((B,), a, jnp.int32), pj, sh)[2].mean(-1)
                     for a in range(A_N)]
        else:
            vlast = [policy_logits(learner, state, jnp.full((B,), ls, jnp.int32))[2].mean(-1)]
        return state, rng, states, info, jnp.stack(vlast, 1)   # vlast (B, L)

    def loss_fn(params, mb, ent_coef, learner_seats):
        st, po, ps, t, f, lp_old, adv, ret = mb     # per learner-seat axis L
        proj = (po, ps)
        Bm = st.p_owner.shape[0]
        # self-play recomputes all 4 seats on the same minibatch states -> share
        share = shared_b(st, proj) if len(learner_seats) == A_N else None
        pg_t = v_t = ent_t = kl_t = cf_t = 0.0
        for i, a in enumerate(learner_seats):
            me = jnp.full((Bm,), a, jnp.int32)
            if share is None:
                tl, beta, vq, cf = policy_logits(params, st, me, proj)
            else:
                tl, beta, vq, cf = policy_logits_shared(params, st, me, proj, share)
            lp, ent = composite_logp_ent(tl, beta, t[:, i], f[:, i], cf)
            ratio = jnp.exp(lp - lp_old[:, i])
            adv_i = adv[:, i]
            adv_n = (adv_i - adv_i.mean()) / (adv_i.std() + 1e-8)
            pg = -jnp.minimum(ratio * adv_n,
                              jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv_n)
            pg_t = pg_t + pg.mean()
            v_t = v_t + quantile_loss(vq, ret[:, i]).mean()
            ent_t = ent_t + ent.mean()
            kl_t = kl_t + (lp_old[:, i] - lp).mean()
            cf_t = cf_t + (jnp.abs(ratio - 1.0) > cfg.clip).mean()
        inv = 1.0 / len(learner_seats)
        loss = inv * pg_t + cfg.vf * inv * v_t - ent_coef * inv * ent_t
        return loss, (inv * kl_t, inv * cf_t, inv * ent_t)

    @partial(jax.jit, static_argnames=("opp_kind",))
    def train_step(learner, opt, state, rng, ent_coef, ls, opp_params, opp_kind=0):
        learner_seats = list(range(A_N)) if opp_kind == 0 else [ls]
        L = len(learner_seats)
        state, rng, states, info, vlast = rollout(
            learner, state, rng, ls, opp_kind, opp_params)
        advs, rets = [], []
        for i in range(L):
            adv_i, ret_i = gae(info["r"][:, :, i], info["v"][:, :, i],
                               info["done"], vlast[:, i])
            advs.append(adv_i); rets.append(ret_i)
        adv = jnp.stack(advs, 2)          # (T, B, L)
        ret = jnp.stack(rets, 2)

        Mn = cfg.T * cfg.B
        flat = lambda x: x.reshape((Mn,) + x.shape[2:])
        states_f = jax.tree_util.tree_map(flat, states)
        data = (states_f, flat(info["proj_o"]), flat(info["proj_s"]),
                flat(info["t"]), flat(info["f"]), flat(info["lp"]),
                flat(adv), flat(ret))

        mb_size = Mn // cfg.n_mb
        perms = []
        for _ in range(cfg.epochs):
            rng, kp = jax.random.split(rng)
            perms.append(jax.random.permutation(kp, Mn)[:cfg.n_mb * mb_size]
                         .reshape(cfg.n_mb, mb_size))
        perm = jnp.concatenate(perms)

        def mb_step(carry, idx):
            learner, opt = carry
            mb = jax.tree_util.tree_map(lambda x: x[idx], data)
            (_, (kl, cfr, ent)), g = jax.value_and_grad(loss_fn, has_aux=True)(
                learner, mb, ent_coef, learner_seats)
            learner, opt, gn = adam_update(g, opt, learner, cfg.lr)
            return (learner, opt), jnp.stack([kl, cfr, ent, gn])

        (learner, opt), st = jax.lax.scan(mb_step, (learner, opt), perm)
        st = st.mean(0)
        done = info["done"]
        eps = done.sum()
        scores = info["scores"]
        firsts = []
        for a in range(A_N):
            is_first = (scores[:, :, a:a + 1] >= scores).all(-1) & done
            firsts.append(is_first.sum() / jnp.maximum(eps, 1))
        # spread over the LEARNER's seats: 4 on self-play, single (=0) otherwise
        spread = jnp.stack(firsts).std() if opp_kind == 0 else jnp.float32(0.0)
        metrics = {
            "kl": st[0], "clipfrac": st[1], "entropy": st[2], "grad_norm": st[3],
            "episodes": eps, "invalid": info["invalid"].sum(),
            "fleets_max": info["fleets"].max(),
            "explained_var": 1.0 - ((ret - info["v"]).var() / (ret.var() + 1e-8)),
            "reward_mean": info["r"].mean(),
            "seat_first_spread": spread,
        }
        for a in range(A_N):
            metrics[f"first_seat{a}"] = firsts[a]
        return learner, opt, state, rng, metrics

    return train_step


# ---------------------------------------------------------------- eval
def make_eval(cfg, S0e, cs_e):
    scripted_actions = PR.scripted_actions          # 4p predators (change 1)

    def eval_vs(params, kind, seat, rng):
        """Learner at `seat` vs 3 scripted opponents (kind). Returns mean
        placement reward (1=1st .. -1=4th) over finished episodes."""
        B = cfg.eval_B
        me = jnp.full((B,), seat, jnp.int32)

        def body(carry, _):
            st, rng, decided, score = carry
            rng, k0 = jax.random.split(rng)
            tl0, beta0, _, _ = policy_logits(params, st, me)
            tL, fL = sample(k0, tl0, beta0)
            ts, fs = [], []
            for a in range(A_N):
                if a == seat:
                    ts.append(tL); fs.append(fL)
                else:
                    me_a = jnp.full((B,), a, jnp.int32)
                    tA, fb = scripted_actions(kind, st, me_a)
                    ts.append(tA); fs.append((fb.astype(jnp.float32) + 1.0) / 10.0)
            ang, shp = jax.vmap(A.merge_n_cont)(st, jnp.stack(ts, 1), jnp.stack(fs, 1))
            nxt = jax.vmap(SJ.step)(st, ang, shp, cs_e)
            done, scores, _ = jax.vmap(SJ.outcome)(nxt)
            rank = (scores > scores[:, seat:seat + 1]).sum(1).astype(jnp.float32)
            newly = done & ~decided
            score = jnp.where(newly, 1.0 - 2.0 * rank / (A_N - 1), score)
            return (tree_where(done, S0e, nxt), rng, decided | done, score), None
        init = (S0e, rng, jnp.zeros(B, bool), jnp.zeros(B))
        (_, _, decided, score), _ = jax.lax.scan(body, init, None, length=500)
        return score.sum() / jnp.maximum(decided.sum(), 1)
    return jax.jit(eval_vs, static_argnames=("kind", "seat"))


# ---------------------------------------------------------------- main
def main():
    global K_FLEET
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=512,
                    help="rollout batch. Edge-conditioned attention materializes "
                         "(B,48,48,H,HD) tensors; keep modest (512) or use bf16. "
                         "Raise only if GPU memory allows.")
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--shape-l", type=float, default=0.1)
    ap.add_argument("--shape-w1", type=float, default=1.0, help="my_share weight in phi")
    ap.add_argument("--shape-w2", type=float, default=0.5, help="prod_share weight in phi")
    ap.add_argument("--ent-target", type=float, default=1.3)
    ap.add_argument("--ent-eta", type=float, default=0.03)
    ap.add_argument("--ent0", type=float, default=0.01)
    ap.add_argument("--ent-min", type=float, default=1e-4)
    ap.add_argument("--ent-max", type=float, default=0.05)
    ap.add_argument("--scripted-frac", type=float, default=0.25,
                    help="fraction of updates where 3 seats are a random 4p "
                         "scripted predator (1-8) and the learner plays ONE "
                         "RANDOM seat (change 2). 0 = no predators.")
    ap.add_argument("--league-frac", type=float, default=0.35,
                    help="fraction of updates where 3 seats are a FROZEN past "
                         "checkpoint sampled from the league pool and the learner "
                         "plays one random seat (change 3). selfplay = the rest.")
    ap.add_argument("--league-size", type=int, default=20,
                    help="league pool capacity = last N saved checkpoints.")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--n-mb", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-B", type=int, default=64)
    ap.add_argument("--ckpt-every", type=int, default=20)
    ap.add_argument("--ckpt", default="ckpt_4p.pkl")
    ap.add_argument("--ckpt-keep", type=int, default=5)
    ap.add_argument("--metrics", default="metrics_4p.jsonl")
    ap.add_argument("--bank", default="map_bank_4p.npz")
    ap.add_argument("--eval-bank", default="map_bank_4p_eval.npz")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    # architecture sweep knobs (capacity vs speed) — set BEFORE init_params
    ap.add_argument("--model-d", type=int, default=M.D)
    ap.add_argument("--model-h", type=int, default=M.H)
    ap.add_argument("--model-l", type=int, default=M.L, help="transformer layers")
    ap.add_argument("--ff-mult", type=float, default=2.0, help="FFN expansion x D")
    ap.add_argument("--k-fleet", type=int, default=K_FLEET, help="selected fleet tokens")
    ap.add_argument("--bf16", action="store_true",
                    help="bf16 trunk matmuls (fp32 master weights + fp32 "
                         "LN/softmax/heads/loss). ~2x matmul speed + half activation mem.")
    cfg = ap.parse_args()

    K_FLEET = cfg.k_fleet
    M.configure(d=cfg.model_d, h=cfg.model_h, l=cfg.model_l, ff_mult=cfg.ff_mult,
                bf16=cfg.bf16)
    print(f"model: D={M.D} H={M.H} L={M.L} FF={M.FF} K_FLEET={K_FLEET} "
          f"compute={'bf16' if cfg.bf16 else 'fp32'}")

    bank = load_bank(cfg.bank)
    n_maps = bank["p_active"].shape[0]
    midx = jnp.arange(cfg.B) % n_maps
    S0 = reset_states(bank, midx)
    cs_b = reset_sched(bank, midx)
    ebank = load_bank(cfg.eval_bank) if os.path.exists(cfg.eval_bank) else bank
    if ebank is bank:
        print(f"WARNING: {cfg.eval_bank} missing — eval reuses TRAINING maps")
    n_emaps = ebank["p_active"].shape[0]
    midx_e = jnp.arange(cfg.eval_B) % n_emaps
    S0e = reset_states(ebank, midx_e)
    cs_e = reset_sched(ebank, midx_e)

    rng = jax.random.PRNGKey(cfg.seed)
    py_rng = np.random.default_rng(cfg.seed)
    ent_coef = cfg.ent0
    to_dev = partial(jax.tree_util.tree_map, jnp.asarray)
    if cfg.resume and os.path.exists(cfg.resume):
        with open(cfg.resume, "rb") as fh:
            ck = pickle.load(fh)
        params, opt = to_dev(ck["params"]), to_dev(ck["opt"])
        env_steps, upd0 = ck["env_steps"], ck["update"]
        rng = jnp.asarray(ck["rng"]); ent_coef = ck.get("ent_coef", ent_coef)
        print(f"resumed: update {upd0}, {env_steps:,} env steps")
    else:
        rng, ki = jax.random.split(rng)
        params = M.init_params(ki); opt = adam_init(params)
        env_steps, upd0 = 0, 0

    train_step = make_train_step(cfg, S0, cs_b)
    eval_vs = make_eval(cfg, S0e, cs_e)
    state = S0

    # league pool (change 3): the last `league_size` saved snapshots, host-side
    # (~30 MB each). NOT persisted across sessions — reseeded from the resumed
    # policy, then refilled as the run checkpoints.
    league = deque(maxlen=cfg.league_size)
    league.append(jax.device_get(params))           # seed: league can fire at once

    def save(update):
        ck = {"params": jax.device_get(params), "opt": jax.device_get(opt),
              "env_steps": env_steps, "update": update,
              "ent_coef": float(ent_coef), "rng": jax.device_get(rng)}
        tmp = cfg.ckpt + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(ck, fh)
        os.replace(tmp, cfg.ckpt)
        league.append(ck["params"])                 # snapshot into the league
        if cfg.ckpt_keep:
            base = cfg.ckpt[:-4] if cfg.ckpt.endswith(".pkl") else cfg.ckpt
            shutil.copyfile(cfg.ckpt, f"{base}_{update:06d}.pkl")
            for old in sorted(globlib.glob(f"{base}_[0-9]*.pkl"))[:-cfg.ckpt_keep]:
                os.remove(old)

    pred_names = ("rush", "turtle", "floor", "sniper", "vulture", "hoarder",
                  "comet", "expander")
    t0 = time.time()
    for update in range(upd0, cfg.updates):
        # opponent schedule: league (change 3) | predator | self-play. Non-self-
        # play updates put the learner on ONE RANDOM seat (change 2); the other
        # three are the opponents. opp_params only used by the league branch.
        roll = py_rng.random()
        ls = int(py_rng.integers(A_N))
        opp_params = params
        if cfg.league_frac > 0 and len(league) > 0 and roll < cfg.league_frac:
            opp_kind, opp_name = 9, "league"
            opp_params = to_dev(league[int(py_rng.integers(len(league)))])
        elif cfg.scripted_frac > 0 and roll < cfg.league_frac + cfg.scripted_frac:
            opp_kind = int(1 + py_rng.integers(PR.N_PRED))
            opp_name = pred_names[opp_kind - 1]
        else:
            opp_kind, opp_name = 0, "selfplay"
        params, opt, state, rng, m = train_step(
            params, opt, state, rng, ent_coef,
            jnp.asarray(ls, jnp.int32), opp_params, opp_kind=opp_kind)
        env_steps += cfg.B * cfg.T
        m = {k: float(v) for k, v in m.items()}
        m["opp_kind"] = opp_kind
        m["learn_seat"] = -1 if opp_kind == 0 else ls
        ent_coef = float(np.clip(
            ent_coef * np.exp(cfg.ent_eta * (cfg.ent_target - m["entropy"])),
            cfg.ent_min, cfg.ent_max))
        m.update(update=update, env_steps=env_steps, ent_coef=ent_coef,
                 sps=cfg.B * cfg.T / max(time.time() - t0, 1e-9))
        t0 = time.time()
        if cfg.eval_every and update % cfg.eval_every == 0:
            for seat in range(A_N):
                rng, ke = jax.random.split(rng)
                m[f"eval_rush_s{seat}"] = float(eval_vs(params, 1, seat, ke))
        with open(cfg.metrics, "a") as fh:
            fh.write(json.dumps(m) + "\n")
        seat_str = " ".join(f"{m['first_seat%d' % a]:.2f}" for a in range(A_N))
        eval_str = ""
        if "eval_rush_s0" in m:
            eval_str = " | eval_rush " + "/".join(
                f"{m['eval_rush_s%d' % s]:.2f}" for s in range(A_N))
        print(f"upd {update} | steps {env_steps/1e6:.1f}M | sps {m['sps']:.0f} | "
              f"ent {m['entropy']:.2f} ec {m['ent_coef']:.4f} | "
              f"ev {m['explained_var']:.2f} | kl {m['kl']:.4f} | "
              f"1st/seat [{seat_str}] spread {m['seat_first_spread']:.3f} | "
              f"inval {int(m['invalid'])} | reward {m['reward_mean']:.3f} | "
              f"opp {opp_name}" + ("" if opp_kind == 0 else f"@s{ls}") + eval_str)
        if cfg.ckpt_every and (update + 1) % cfg.ckpt_every == 0:
            save(update + 1)
    save(cfg.updates)
    print("done.")


if __name__ == "__main__":
    main()
