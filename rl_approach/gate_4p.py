"""Pre-registered v1 GATE + behavioural probes for the 4v4 agent (DESIGN_4p_v2 §7).

A 4v4 v1 SUCCEEDS (= a learning signal, NOT a champion) iff:
  (1) CLEAN      — 4p games run with no NaN / errors, eliminations handled.
  (2) PLACEMENT  — mean placement reward beats random AND a scripted baseline
                   (reward > 0 means finishing above the 4-way average).
  (3) ENTROPY    — policy entropy > ~1 (no collapse) on a fresh rollout.
  (4) SEAT SPREAD— 1st-place rate balanced across all four home quadrants
                   (std across seats small).

Behavioural probes (diagnostic, not pass/fail):
  - co_fire_rate : fraction of the learner's launch-turns where >= 2 of its own
                   planets fired at the SAME target (the late-game-freeze probe).
  - window_play  : fraction of launches made when the chosen edge's orbital
                   window was open now (window_open ~ 0) — orbital-timing usage.

Usage: python gate_4p.py --ckpt ckpt_4p.pkl --bank map_bank_4p_eval.npz
"""
import argparse
import pickle

import numpy as np
import jax
import jax.numpy as jnp

import sim_jax as SJ
SJ.NUM_AGENTS = 4

import features_4p as F
import model_4p as M
import actions as A
from train_4p import (policy_logits, random_logits, sample, reset_states,
                      reset_sched, load_bank, tree_where, A_N, beta_entropy)
from predators_4p import scripted_actions       # 4p-adapted predators (match training)

ENT_FLOOR = 1.0
SPREAD_MAX = 0.10                # max acceptable std of 1st-rate across seats


def _entropy(tl, beta, can_fire):
    lt = jax.nn.log_softmax(tl, -1)
    pt = jnp.exp(lt)
    et = -(jnp.where(pt > 1e-12, pt * lt, 0.0)).sum(-1)
    ef = beta_entropy(beta[..., 0], beta[..., 1])
    ent = (et + ef).sum(-1) / jnp.maximum(can_fire.sum(-1), 1)
    return ent.mean()


def play(params, S0, cs, seat, opp, rng, steps=500):
    """Learner at `seat` vs 3 opponents (`opp`='random' or scripted kind int).
    Returns (mean placement reward, 1st-rate, co_fire_rate, window_rate, ent,
    any_nan) over the batch."""
    B = S0.p_owner.shape[0]
    me = jnp.full((B,), seat, jnp.int32)

    def body(carry, _):
        st, rng, decided, score, first, cof, cofd, win, wind, ent_acc, nn = carry
        rng, k0, k1 = jax.random.split(rng, 3)
        proj = F.projection_b(st)
        tl0, beta0, vq, cf0 = policy_logits(params, st, me, proj)
        tL, fL = sample(k0, tl0, beta0)
        ent_acc = ent_acc + _entropy(tl0, beta0, cf0)
        nn = nn | ~jnp.isfinite(vq).all() | ~jnp.isfinite(tl0).all()

        # co-fire probe: >=2 fired rows share a target (per env, this turn)
        fired = (tL != M.HOLD) & cf0                       # (B, MAX_P)
        oh = jax.nn.one_hot(jnp.where(fired, tL, M.HOLD), M.N_TARGET)  # (B,MAX_P,T)
        per_tgt = oh.sum(1)[:, :SJ.MAX_P]                  # (B, MAX_P) launches/target
        cof = cof + (per_tgt >= 2).any(-1).sum()
        cofd = cofd + (fired.sum(-1) >= 1).sum()           # turns with >=1 launch

        # window-play probe: nav window_open (R2) ~0 at the chosen (src,tgt)
        _, _, _, _, nav, _, _, _ = F.extract_pe(st, me, proj)
        win_open = nav[..., 2]                             # (B, MAX_P, MAX_P)
        tgt_c = jnp.clip(tL, 0, SJ.MAX_P - 1)
        chosen_w = jnp.take_along_axis(win_open, tgt_c[:, :, None], 2)[..., 0]
        win = win + (fired & (jnp.abs(chosen_w) < 0.1)).sum()
        wind = wind + fired.sum()

        ts, fs = [], []
        for a in range(A_N):
            if a == seat:
                ts.append(tL); fs.append(fL)
            else:
                me_a = jnp.full((B,), a, jnp.int32)
                if opp == "random":
                    tl1, beta1 = random_logits(st, me_a)
                    tA, fA = sample(k1, tl1, beta1)
                else:
                    tA, fb = scripted_actions(opp, st, me_a)
                    fA = (fb.astype(jnp.float32) + 1.0) / 10.0
                ts.append(tA); fs.append(fA)
        ang, shp = jax.vmap(A.merge_n_cont)(st, jnp.stack(ts, 1), jnp.stack(fs, 1))
        nxt = jax.vmap(SJ.step)(st, ang, shp, cs)
        done, scores, _ = jax.vmap(SJ.outcome)(nxt)
        rank = (scores > scores[:, seat:seat + 1]).sum(1).astype(jnp.float32)
        newly = done & ~decided
        score = jnp.where(newly, 1.0 - 2.0 * rank / (A_N - 1), score)
        first = jnp.where(newly, (rank == 0).astype(jnp.float32), first)
        return (tree_where(done, S0, nxt), rng, decided | done, score, first,
                cof, cofd, win, wind, ent_acc, nn), None

    init = (S0, rng, jnp.zeros(B, bool), jnp.zeros(B), jnp.zeros(B),
            jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32),
            jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32),
            jnp.zeros(()), jnp.zeros((), bool))
    (_, _, decided, score, first, cof, cofd, win, wind, ent_acc, nn), _ = \
        jax.lax.scan(body, init, None, length=steps)
    d = jnp.maximum(decided.sum(), 1)
    return (float(score.sum() / d), float(first.sum() / d),
            float(cof / jnp.maximum(cofd, 1)), float(win / jnp.maximum(wind, 1)),
            float(ent_acc / steps), bool(nn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_4p.pkl")
    ap.add_argument("--bank", default="map_bank_4p_eval.npz")
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    cfg = ap.parse_args()

    with open(cfg.ckpt, "rb") as fh:
        params = jax.tree_util.tree_map(jnp.asarray, pickle.load(fh)["params"])
    bank = load_bank(cfg.bank)
    n = bank["p_active"].shape[0]
    midx = jnp.arange(cfg.B) % n
    S0, cs = reset_states(bank, midx), reset_sched(bank, midx)
    rng = jax.random.PRNGKey(cfg.seed)

    print(f"v1 GATE — ckpt {cfg.ckpt}  bank {cfg.bank}  B={cfg.B}\n")
    anchors = [("random", "random"), ("rush", 1), ("floor", 3)]
    placement, firsts_by_seat, ent_any, nan_any = {}, {a: [] for a in range(A_N)}, [], False
    cofire, window = [], []
    for name, opp in anchors:
        pls, frs = [], []
        for seat in range(A_N):
            rng, k = jax.random.split(rng)
            pl, fr, cof, winr, ent, nn = play(params, S0, cs, seat, opp, k)
            pls.append(pl); frs.append(fr); firsts_by_seat[seat].append(fr)
            ent_any.append(ent); nan_any |= nn; cofire.append(cof); window.append(winr)
        placement[name] = float(np.mean(pls))
        print(f"  vs {name:7s}: placement {np.mean(pls):+.3f} | "
              f"1st-rate/seat [{' '.join(f'{x:.2f}' for x in frs)}]")

    seat_first = np.array([np.mean(firsts_by_seat[a]) for a in range(A_N)])
    spread = float(seat_first.std())
    ent = float(np.mean(ent_any))
    print(f"\n  entropy {ent:.2f} | seat 1st-rate {seat_first.round(2)} "
          f"spread {spread:.3f}")
    print(f"  probes: co_fire_rate {np.mean(cofire):.3f} | "
          f"window_play {np.mean(window):.3f}")

    g1 = not nan_any
    g2 = placement.get("random", -9) > 0 and placement.get("floor", -9) > 0
    g3 = ent > ENT_FLOOR
    g4 = spread < SPREAD_MAX
    print(f"\n  GATE: clean={g1}  placement>0(rand&floor)={g2}  "
          f"entropy>{ENT_FLOOR}={g3}  seat_spread<{SPREAD_MAX}={g4}")
    print("  RESULT:", "PASS" if (g1 and g2 and g3 and g4) else "FAIL")


if __name__ == "__main__":
    main()
