"""Numpy twin of features.py for the Kaggle agent: obs -> tokens + edge tensor.

MUST stay formula-identical to features.py (and to sim_jax._annotate_impacts
for impact reconstruction). feature_parity_test.py asserts both paths produce
the same numbers frame-by-frame against real-engine traces. If you change a
formula in features.py, change it HERE too, then re-run the parity test.

No JAX imports — this file ships inside the Kaggle submission.

Fleet impact intent: the JAX sim annotates fleets at launch; here we cannot
read intent (enemy fleets), so we reconstruct it by forward-simulating each
fleet ONCE at first sight (same swept-collision scan, planets rotated from
their current angle) and cache it by fleet id.
"""
import numpy as np

# ---- constants (keep in sync with sim_jax.py / features.py) ----
MAX_P = 48
NUM_COMETS = 4
N_NONCOMET = MAX_P - NUM_COMETS
IMPACT_HORIZON = 100
CENTER = 50.0
SUN_RADIUS = 10.0
BOARD_SIZE = 100.0
LOG1000 = np.log(1000.0)
LOG501 = np.log1p(500.0)
BIG = 1e9
T_NORM = 20.0
EDGE_T_NORM = 40.0
AV_MID, AV_HALF = 0.0375, 0.0125

PLANET_FEAT_DIM = 22
FLEET_FEAT_DIM = 15
N_EDGE = 4
PROJ_H = 16            # do-nothing garrison projection horizon (turns)
PROJ_T_NORM = 8.0      # tanh scale for flip-time feature
PROJ_A = 4             # owner axis (4p-safe; identical numbers in 2p)

NON_COMET = np.arange(MAX_P) < N_NONCOMET


def _speed(n, max_speed):
    return np.minimum(max_speed, 1.0 + (max_speed - 1.0) *
                      (np.log(np.maximum(n, 1.0)) / LOG1000) ** 1.5)


def _ships_norm(s):
    return np.log1p(np.maximum(s, 0.0)) / LOG501


def _seg_point_dist(px, py, vx, vy, wx, wy):
    l2 = (vx - wx) ** 2 + (vy - wy) ** 2
    safe = np.where(l2 == 0.0, 1.0, l2)
    t = np.clip(((px - vx) * (wx - vx) + (py - vy) * (wy - vy)) / safe, 0.0, 1.0)
    d = np.hypot(px - (vx + t * (wx - vx)), py - (vy + t * (wy - vy)))
    return np.where(l2 == 0.0, np.hypot(px - vx, py - vy), d)


def _impact_np(ex, ey, dcos, dsin, spd, px, py, pr, prot, cand, av, step_now):
    """Mirror of sim_jax._annotate_impacts for a batch of fleets (NF,).
    Returns (target slot | -2, arrival absolute step | 0)."""
    nf = len(ex)
    base_a = np.arctan2(py - CENTER, px - CENTER)
    orb_r = np.hypot(px - CENTER, py - CENTER)
    found = np.zeros(nf, bool)
    tgt = np.full(nf, -2, np.int64)
    kf = np.zeros(nf, np.int64)

    def ppos(t):
        a = base_a + av * t
        return (np.where(prot, CENTER + orb_r * np.cos(a), px),
                np.where(prot, CENTER + orb_r * np.sin(a), py))

    for k in range(1, IMPACT_HORIZON + 1):
        kk = float(k)
        fAx = ex + dcos * spd * (kk - 1.0); fAy = ey + dsin * spd * (kk - 1.0)
        fBx = ex + dcos * spd * kk;         fBy = ey + dsin * spd * kk
        P0x, P0y = ppos(kk - 1.0)
        P1x, P1y = ppos(kk)
        d0x = fAx[:, None] - P0x[None, :]
        d0y = fAy[:, None] - P0y[None, :]
        dvx = (fBx - fAx)[:, None] - (P1x - P0x)[None, :]
        dvy = (fBy - fAy)[:, None] - (P1y - P0y)[None, :]
        a = dvx * dvx + dvy * dvy
        b = 2.0 * (d0x * dvx + d0y * dvy)
        c = d0x * d0x + d0y * d0y - (pr * pr)[None, :]
        disc = b * b - 4.0 * a * c
        sq = np.sqrt(np.maximum(disc, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-b - sq) / (2.0 * a)
            t2 = (-b + sq) / (2.0 * a)
        hit_quad = (disc >= 0.0) & (t2 >= 0.0) & (t1 <= 1.0)
        hit = np.where(a < 1e-12, c <= 0.0, hit_quad) & cand[None, :]
        hit_any = hit.any(axis=1)
        first = np.argmax(hit, axis=1)
        sun = _seg_point_dist(CENTER, CENTER, fAx, fAy, fBx, fBy) < SUN_RADIUS
        oob = (fBx < 0) | (fBx > BOARD_SIZE) | (fBy < 0) | (fBy > BOARD_SIZE)
        event = ~found & (hit_any | sun | oob)
        tgt = np.where(event, np.where(hit_any, first, -2), tgt)
        kf = np.where(event, k, kf)
        found = found | event
        if found.all():
            break
    arrival = np.where(found, step_now + kf, 0)
    return tgt, arrival


class KaggleFeatureExtractor:
    """Stateful obs->features extractor for one player. Builds the same slot
    layout as the map bank (id2slot), reconstructs fleet impact intent at
    first sight, and mirrors features.py exactly."""

    def __init__(self, me, id2slot, ang_vel, max_speed=6.0, av_global=None):
        self.me = me
        self.id2slot = dict(id2slot)
        self.av = float(ang_vel)
        # value presented as the global ang-vel FEATURE; geometry always uses
        # self.av. Lets a mirrored-frame caller compute physics with -av while
        # keeping the feature in the trained (positive) range.
        self.av_g = float(av_global) if av_global is not None else self.av
        self.ms = float(max_speed)
        self.intents = {}  # fleet_id -> (target_slot, arrival_abs)

    # ---- slot-array construction from obs lists ----
    def _slot_arrays(self, planets):
        p_owner = np.full(MAX_P, -1, np.int64)
        p_x = np.zeros(MAX_P); p_y = np.zeros(MAX_P); p_r = np.zeros(MAX_P)
        p_ships = np.zeros(MAX_P); p_prod = np.zeros(MAX_P)
        p_active = np.zeros(MAX_P, bool)
        for p in planets:
            slot = self.id2slot[p[0]]
            p_owner[slot] = p[1]; p_x[slot] = p[2]; p_y[slot] = p[3]
            p_r[slot] = p[4]; p_ships[slot] = p[5]; p_prod[slot] = p[6]
            p_active[slot] = True
        orb = np.hypot(p_x - CENTER, p_y - CENTER)
        p_rot = p_active & ((orb + p_r) < 50.0) & NON_COMET
        return p_owner, p_x, p_y, p_r, p_ships, p_prod, p_active, p_rot

    def _annotate(self, fleets, P, step):
        p_owner, p_x, p_y, p_r, p_ships, p_prod, p_active, p_rot = P
        new = [f for f in fleets if f[0] not in self.intents]
        if new:
            ex = np.array([f[2] for f in new], float)
            ey = np.array([f[3] for f in new], float)
            ang = np.array([f[4] for f in new], float)
            sh = np.array([f[6] for f in new], float)
            cand = p_active & NON_COMET
            tgt, arr = _impact_np(ex, ey, np.cos(ang), np.sin(ang),
                                  _speed(sh, self.ms), p_x, p_y, p_r, p_rot,
                                  cand, self.av, step)
            for f, t, a in zip(new, tgt, arr):
                self.intents[f[0]] = (int(t), int(a))

    def _projection(self, fleets, P, step):
        """Numpy twin of features.garrison_projection: do-nothing engine-rule
        rollout of the known fleet intents. Returns (owner_traj, ships_traj),
        each (PROJ_H+1, MAX_P)."""
        p_owner, _, _, _, p_ships, p_prod, p_active, _ = P
        arr = np.zeros((PROJ_H, MAX_P, PROJ_A))
        for f in fleets:
            t, a = self.intents[f[0]]
            k = int(a - step)
            if t < 0 or k < 1 or k > PROJ_H:
                continue
            arr[k - 1, t, min(max(int(f[1]), 0), PROJ_A - 1)] += f[6]

        owner = p_owner.copy()
        ships = p_ships.astype(float).copy()
        o_traj = np.empty((PROJ_H + 1, MAX_P), np.int64)
        s_traj = np.empty((PROJ_H + 1, MAX_P))
        o_traj[0], s_traj[0] = owner, ships
        for k in range(1, PROJ_H + 1):
            ships = ships + np.where(owner >= 0, p_prod, 0.0)
            a_k = arr[k - 1]
            srt = np.sort(a_k, axis=-1)
            top, second = srt[:, -1], srt[:, -2]
            surv_owner = a_k.argmax(axis=-1)
            surv = np.where(top == second, 0.0, top - second)
            has = surv > 0.0
            same = owner == surv_owner
            diff = ships - surv
            ships = np.where(has, np.where(same, ships + surv, np.abs(diff)),
                             ships)
            owner = np.where(has & ~same & (diff < 0.0), surv_owner, owner)
            o_traj[k], s_traj[k] = owner, ships
        return o_traj, s_traj

    # ---- feature blocks (mirror features.py) ----
    def _globals(self, planets, fleets, P, step):
        p_owner, _, _, _, p_ships, p_prod, p_active, _ = P
        mine_p = p_active & (p_owner == self.me)
        enemy_p = p_active & (p_owner != self.me) & (p_owner != -1)
        f_owner = np.array([f[1] for f in fleets], np.int64)
        f_ships = np.array([f[6] for f in fleets], float)
        mine = (p_ships * mine_p).sum() + f_ships[f_owner == self.me].sum()
        enemy = (p_ships * enemy_p).sum() + f_ships[f_owner != self.me].sum()
        ship_share = mine / (mine + enemy + 1e-9) - 0.5
        myprod = (p_prod * (mine_p & NON_COMET)).sum()
        enprod = (p_prod * (enemy_p & NON_COMET)).sum()
        prod_share = myprod / (myprod + enprod + 1e-9) - 0.5
        return np.array([step / 500.0, ship_share, prod_share,
                         (self.av_g - AV_MID) / AV_HALF])

    def extract(self, planets, fleets, step):
        """planets/fleets: raw obs lists. step: absolute game step of this obs.
        Returns (pf (MAX_P,17), pm (MAX_P,), ff (n_fleets,15) in obs order,
        edge (MAX_P,MAX_P,4))."""
        P = self._slot_arrays(planets)
        p_owner, p_x, p_y, p_r, p_ships, p_prod, p_active, p_rot = P
        self._annotate(fleets, P, step)
        g = self._globals(planets, fleets, P, step)

        pm = p_active & NON_COMET
        is_mine = pm & (p_owner == self.me)
        is_enemy = pm & (p_owner != self.me) & (p_owner != -1)
        is_neutral = pm & (p_owner == -1)

        # incoming aggregation from cached intent
        in_my = np.zeros(MAX_P); in_en = np.zeros(MAX_P)
        t_my = np.full(MAX_P, BIG); t_en = np.full(MAX_P, BIG)
        for f in fleets:
            t, a = self.intents[f[0]]
            if t < 0:
                continue
            trel = float(a - step)
            if f[1] == self.me:
                in_my[t] += f[6]; t_my[t] = min(t_my[t], trel)
            else:
                in_en[t] += f[6]; t_en[t] = min(t_en[t], trel)
        t_my_f = np.where(t_my >= BIG, 1.0, np.tanh(t_my / T_NORM))
        t_en_f = np.where(t_en >= BIG, 1.0, np.tanh(t_en / T_NORM))

        # projection block (mirror features.planet_features)
        o_traj, s_traj = self._projection(fleets, P, step)
        fut = o_traj[1:]
        lose = (p_owner == self.me)[None, :] & (fut != self.me)
        gain = (p_owner != self.me)[None, :] & (fut == self.me)
        chg = lose | gain
        will_lose = lose.any(axis=0)
        will_gain = gain.any(axis=0)
        t_chg = chg.argmax(axis=0).astype(float) + 1.0
        t_chg_f = np.where(chg.any(axis=0), np.tanh(t_chg / PROJ_T_NORM), 1.0)
        dip = s_traj.min(axis=0)
        at_h = s_traj[-1]

        pf = np.stack([
            is_mine.astype(float),
            is_enemy.astype(float),
            is_neutral.astype(float),
            _ships_norm(p_ships),
            p_prod / 5.0,
            (p_x - CENTER) / CENTER,
            (p_y - CENTER) / CENTER,
            p_rot.astype(float),
            np.hypot(p_x - CENTER, p_y - CENTER) / CENTER,
            _ships_norm(in_my),
            _ships_norm(in_en),
            t_my_f,
            t_en_f,
            will_lose.astype(float),
            will_gain.astype(float),
            t_chg_f,
            _ships_norm(dip),
            _ships_norm(at_h),
        ], axis=1)
        pf = np.concatenate([pf, np.broadcast_to(g, (MAX_P, 4))], axis=1)
        pf = pf * pm[:, None]

        # fleets (obs order)
        n = len(fleets)
        ff = np.zeros((n, FLEET_FEAT_DIM))
        for i, f in enumerate(fleets):
            t, a = self.intents[f[0]]
            has = t >= 0
            trel = float(a - step)
            towner = p_owner[t] if has else -99
            ff[i, :11] = [
                1.0 if f[1] == self.me else 0.0,
                1.0 if f[1] != self.me else 0.0,
                _ships_norm(f[6]),
                (f[2] - CENTER) / CENTER,
                (f[3] - CENTER) / CENTER,
                np.cos(f[4]),
                np.sin(f[4]),
                np.tanh(trel / T_NORM) if has else 1.0,
                1.0 if (has and towner == self.me) else 0.0,
                1.0 if (has and towner != self.me) else 0.0,
                1.0 if t == -2 else 0.0,
            ]
            ff[i, 11:] = g

        edge = self._edge(P, pm, o_traj, s_traj)
        return pf, pm, ff, edge

    def _edge(self, P, pm, o_traj, s_traj):
        """Mirror of features.edge_features (v3): defenders-at-arrival read
        from the do-nothing projection, in-flight fleets included."""
        p_owner, x, y, p_r, ships, prod, p_active, rot = P
        base_a = np.arctan2(y - CENTER, x - CENTER)
        orb_r = np.hypot(x - CENTER, y - CENTER)

        def pos_at(t):
            a = base_a[None, :] + self.av * t
            px = np.where(rot[None, :], CENTER + orb_r[None, :] * np.cos(a), x[None, :])
            py = np.where(rot[None, :], CENTER + orb_r[None, :] * np.sin(a), y[None, :])
            return px, py

        d0 = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
        t1 = np.clip(d0 / _speed(ships + 1.0, self.ms)[None, :], 0.0, 200.0)
        px1, py1 = pos_at(t1)
        d1 = np.hypot(px1 - x[:, None], py1 - y[:, None])
        g1 = ships[None, :] + ((p_owner != -1) * prod)[None, :] * t1
        t2 = np.clip(d1 / _speed(g1 + 1.0, self.ms), 0.0, 200.0)
        px2, py2 = pos_at(t2)

        k2 = np.clip(np.ceil(t2 - 1e-6).astype(np.int64), 0, PROJ_H)
        cols = np.broadcast_to(np.arange(MAX_P)[None, :], (MAX_P, MAX_P))
        def_proj = s_traj[k2, cols]
        own_proj = o_traj[k2, cols]
        tail = np.maximum(t2 - PROJ_H, 0.0)
        def_proj = def_proj + np.where(own_proj >= 0, prod[None, :], 0.0) * tail
        defenders = np.where(own_proj == self.me, 0.0, def_proj)

        dx, dy = px2 - x[:, None], py2 - y[:, None]
        l2 = dx * dx + dy * dy
        safe = np.where(l2 == 0.0, 1.0, l2)
        tt = np.clip(((CENTER - x[:, None]) * dx + (CENTER - y[:, None]) * dy) / safe, 0.0, 1.0)
        sd = np.hypot(x[:, None] + tt * dx - CENTER, y[:, None] + tt * dy - CENTER)
        sun_blocked = np.where(l2 == 0.0,
                               np.hypot(x[:, None] - CENTER, y[:, None] - CENTER) < SUN_RADIUS,
                               sd < SUN_RADIUS)

        E = np.stack([
            np.tanh(t2 / EDGE_T_NORM),
            np.log1p(np.maximum(defenders + 1.0, 0.0)) / LOG501,
            (defenders + 1.0 <= ships[:, None]).astype(float),
            sun_blocked.astype(float),
        ], axis=-1)
        valid = (pm[:, None] & pm[None, :]) & ~np.eye(MAX_P, dtype=bool)
        return E * valid[:, :, None]
