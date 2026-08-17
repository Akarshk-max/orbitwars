"""Pure-numpy 4-player inference agent (two-stream model).

Ties the validated numpy port together into a policy:
  EnvState -> features_4p_np.extract_one
           -> select_fleets (top K_FLEET by SOONEST arrival = fdbias[:,0])
           -> model_4p_np.apply  (target logits + Beta(alpha,beta) fraction)
           -> mask can't-fire rows to HOLD
           -> pick target (argmax = greedy, or gumbel sample) + fraction
              (Beta mean = greedy, or Beta sample)
           -> translate (continuous-fraction port of actions._translate)
           -> (act_angle, act_ships) per planet, source-masked to `me`.

`select_fleets` / mask / translate mirror train_4p.{select_fleets, mask_cant_fire,
sample} and actions._translate exactly (parity_4p_np.py checks the deterministic
translate). The Kaggle submission wrapper (raw obs -> EnvState) is the remaining
thin layer, deferred until a trained checkpoint exists.
"""
import numpy as np

import features_4p_np as F
import model_4p_np as M

K_FLEET = 128
HOLD = F.MAX_P
HORIZON = 200
N_BISECT = 12
CENTER = np.float32(50.0)
_F32 = np.float32


# ---- fleet selection (mirror train_4p.select_fleets) -------------------------
def select_fleets(ff, fm, fdest, fdbias):
    """Top-K fleets by soonest arrival (fdbias[:,0]=t_impact). Deterministic."""
    key = np.where(fm, fdbias[:, 0], np.inf)
    idx = np.argsort(key, kind="stable")[:K_FLEET]
    return ff[idx], fm[idx], fdest[idx], fdbias[idx]


# ---- action translation (continuous-fraction port of actions._translate) -----
def translate(s: F.EnvState, target, frac, me):
    """(target slot [0,MAX_P], fraction in (0,1]) -> (act_angle, act_ships),
    source-masked: zero ships on HOLD rows and planets not owned by `me`."""
    P = F.MAX_P
    mine = s.p_active & (s.p_owner == me)
    fire = mine & (target != HOLD) & (s.p_ships >= 1.0)
    tgt = np.clip(target, 0, P - 1)

    ships = np.maximum(np.floor(frac * s.p_ships), 1.0)
    ships = np.where(fire, np.minimum(ships, s.p_ships), 0.0).astype(_F32)

    spd = F._speed(ships, s.max_speed)
    sx, sy = s.p_x, s.p_y
    tx0, ty0 = s.p_x[tgt], s.p_y[tgt]
    rot = s.p_rot[tgt].astype(bool)
    base_a = np.arctan2(ty0 - CENTER, tx0 - CENTER)
    orb_r = np.hypot(tx0 - CENTER, ty0 - CENTER)
    av = _F32(s.ang_vel)

    def pos_at(t):
        if t.ndim > 1:
            a = base_a[:, None] + av * t
            cx, rr, x0, y0 = orb_r[:, None], rot[:, None], tx0[:, None], ty0[:, None]
        else:
            a, cx, rr, x0, y0 = base_a + av * t, orb_r, rot, tx0, ty0
        return (np.where(rr, CENTER + cx * np.cos(a), x0),
                np.where(rr, CENTER + cx * np.sin(a), y0))

    ts = np.broadcast_to(np.arange(1.0, HORIZON + 1.0, dtype=_F32)[None, :], (P, HORIZON))

    def solve(ox, oy):
        def dist_at(t):
            px, py = pos_at(t)
            oxx = ox[:, None] if t.ndim > 1 else ox
            oyy = oy[:, None] if t.ndim > 1 else oy
            return np.hypot(px - oxx, py - oyy)

        reach = dist_at(ts) <= spd[:, None] * ts
        t_hi = np.where(reach.any(axis=1),
                        reach.argmax(axis=1).astype(_F32) + 1.0, _F32(HORIZON))
        lo, hi = t_hi - 1.0, t_hi
        for _ in range(N_BISECT):
            mid = 0.5 * (lo + hi)
            ok = spd * mid >= dist_at(mid)
            hi = np.where(ok, mid, hi)
            lo = np.where(ok, lo, mid)
        return pos_at(hi)

    tx, ty = solve(sx, sy)
    a0 = np.arctan2(ty - sy, tx - sx)
    spx = sx + np.cos(a0) * (s.p_r + 0.1)
    spy = sy + np.sin(a0) * (s.p_r + 0.1)
    tx, ty = solve(spx, spy)
    angle = np.arctan2(ty - spy, tx - spx)
    return np.where(fire, angle, 0.0).astype(_F32), ships


# ---- policy ------------------------------------------------------------------
class OrbitPolicy4p:
    """Stateless numpy policy over a numpy EnvState for seat `me`. greedy=True
    -> argmax target + Beta-mean fraction (deterministic); else gumbel/Beta sample."""

    def __init__(self, params, seed=0):
        self.params = params
        self.rng = np.random.default_rng(seed)

    @classmethod
    def from_ckpt(cls, path, seed=0):
        return cls(M.load_params(path), seed)

    def logits(self, s: F.EnvState, me):
        pf, pm, ff, fm, nav, battle, fdest, fdbias = F.extract_one(s, me)
        ffk, fmk, fdk, fdbk = select_fleets(ff, fm, fdest, fdbias)
        tl, beta, vq = M.apply(self.params, pf, pm, ffk, fmk, nav, battle, fdk, fdbk)
        can_fire = pm & (s.p_owner == me) & (s.p_ships >= 1.0) & F.NON_COMET
        hold_col = np.arange(M.N_TARGET) == HOLD
        tl = np.where(can_fire[:, None] | hold_col[None, :], tl, M.NEG)
        return tl, beta, vq

    def act(self, s: F.EnvState, me, greedy=True):
        """Returns (act_angle (MAX_P,), act_ships (MAX_P,)) for sim_jax.step,
        source-masked to `me`."""
        tl, beta, _ = self.logits(s, me)
        if greedy:
            target = tl.argmax(-1)
            frac = beta[:, 0] / (beta[:, 0] + beta[:, 1])          # Beta mean
        else:
            g = self.rng.gumbel(size=tl.shape)
            target = (tl + g).argmax(-1)
            frac = self.rng.beta(beta[:, 0], beta[:, 1])
        frac = np.clip(frac, 1e-6, 1.0 - 1e-6).astype(_F32)
        return translate(s, target, frac, me)
