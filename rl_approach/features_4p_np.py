"""Pure-numpy twin of features_4p.py (two-stream 4-player feature extraction).

Frame-exact port of features_4p._extract_one + every helper it calls, operating
on a numpy mirror of sim_jax.EnvState (see EnvState below + from_jax). Used by the
4p numpy inference agent (np_agent_4p.py) and validated by parity_4p_np.py against
the JAX path (random params, real bank rollouts).

Porting rules (kept 1:1 with the JAX source so parity holds):
  jnp.where/elementwise           -> np equivalents
  arr.at[idx].add(v)              -> np.add.at
  arr.at[idx].max(v)/.min(v)      -> np.maximum.at / np.minimum.at (pre-seeded)
  jax.lax.top_k(x, K)             -> argsort(-x, stable)[:, :K]  (same set + tie order)
  garrison_projection             -> garrison_projection_np (NUM_AGENTS=4 branch)
All math is float32 to track the x32 JAX sim.
"""
import numpy as np
from typing import NamedTuple

# ---- constants (mirror features.py / features_4p.py / sim_jax.py) -----------
MAX_P = 48
MAX_F = 1024
NUM_COMETS = 4
NUM_AGENTS = 4
CENTER = np.float32(50.0)
SUN_RADIUS = np.float32(10.0)
LOG1000 = np.float32(np.log(1000.0))
LOG501 = np.float32(np.log1p(500.0))
BIG = np.float32(1e9)
T_NORM = np.float32(20.0)
EDGE_T_NORM = np.float32(40.0)
AV_MID, AV_HALF = np.float32(0.0375), np.float32(0.0125)
PROJ_H = 8                         # must match features.PROJ_H

N_GLOBAL = 3
N_OWNER = 3
PLANET_FEAT_DIM = 44
FLEET_FEAT_DIM = 14
N_NAV_EDGE = 7
N_BATTLE_EDGE = 7
N_FLEET_BIAS = 3

HORIZONS = (1, 2, 3, 5, 8)
TAU = (0.0, 8.0, 16.0, 24.0, 32.0)     # must match features_4p.TAU
WINDOW_NORM = np.float32(16.0)
TRAVEL_ITERS = 2
K_NEAREST = 5

NON_COMET = np.arange(MAX_P) < (MAX_P - NUM_COMETS)
_ARANGE_A = np.arange(NUM_AGENTS)
_NOT_SELF = ~np.eye(MAX_P, dtype=bool)
_F32 = np.float32


class EnvState(NamedTuple):
    p_id: np.ndarray; p_owner: np.ndarray; p_x: np.ndarray; p_y: np.ndarray
    p_r: np.ndarray; p_ships: np.ndarray; p_prod: np.ndarray; p_active: np.ndarray
    p_orb_r: np.ndarray; p_init_a: np.ndarray; p_rot: np.ndarray
    f_owner: np.ndarray; f_x: np.ndarray; f_y: np.ndarray; f_angle: np.ndarray
    f_from: np.ndarray; f_ships: np.ndarray; f_active: np.ndarray
    f_target: np.ndarray; f_arrival: np.ndarray
    step: np.ndarray; ang_vel: np.ndarray; max_speed: np.ndarray


def from_jax(s):
    """sim_jax.EnvState (jax arrays) -> numpy EnvState. floats->f32, ints kept."""
    def cv(x):
        a = np.asarray(x)
        return a.astype(np.float32) if a.dtype.kind == "f" else a
    return EnvState(*[cv(getattr(s, f)) for f in EnvState._fields])


# ---- scalar helpers ----------------------------------------------------------
def _speed(n, max_speed):
    n = np.asarray(n, _F32)
    return np.minimum(_F32(max_speed), _F32(1.0) + (_F32(max_speed) - 1.0) *
                      (np.log(np.maximum(n, 1.0)) / LOG1000) ** _F32(1.5))


def _ships_norm(s):
    return (np.log1p(np.maximum(np.asarray(s, _F32), 0.0)) / LOG501).astype(_F32)


def _signed_log(x):
    x = np.asarray(x, _F32)
    return (np.sign(x) * np.log1p(np.abs(x)) / LOG501).astype(_F32)


# ---- garrison projection (numpy twin of features.garrison_projection) --------
def garrison_projection_np(s: EnvState):
    """Do-nothing engine-rule rollout over PROJ_H turns. Returns
    (o_traj (PROJ_H+1, MAX_P) int, s_traj (PROJ_H+1, MAX_P) f32). NUM_AGENTS=4."""
    valid = s.f_active & (s.f_target >= 0)
    tgt = np.clip(s.f_target, 0, MAX_P - 1)
    krel = (s.f_arrival - s.step).astype(np.int64)
    inwin = valid & (krel >= 1) & (krel <= PROJ_H)
    kk = np.clip(krel, 1, PROJ_H) - 1
    own01 = np.clip(s.f_owner, 0, NUM_AGENTS - 1)
    arr = np.zeros((PROJ_H, MAX_P, NUM_AGENTS), _F32)
    np.add.at(arr, (kk, tgt, own01), np.where(inwin, s.f_ships, 0.0).astype(_F32))

    owner = s.p_owner.astype(np.int64).copy()
    ships = s.p_ships.astype(_F32).copy()
    o_steps, s_steps = [owner.copy()], [ships.copy()]
    for k in range(PROJ_H):
        a_k = arr[k]                                        # (MAX_P, A)
        ships = ships + np.where(owner >= 0, s.p_prod, 0.0).astype(_F32)
        top = a_k.max(axis=-1)
        second = np.sort(a_k, axis=-1)[..., -2]
        surv_owner = a_k.argmax(axis=-1)
        surv = np.where(top == second, 0.0, top - second).astype(_F32)
        has = surv > 0.0
        same = owner == surv_owner
        diff = ships - surv
        ships = np.where(has, np.where(same, ships + surv, np.abs(diff)),
                         ships).astype(_F32)
        owner = np.where(has & ~same & (diff < 0.0), surv_owner, owner)
        o_steps.append(owner.copy())
        s_steps.append(ships.copy())
    return np.stack(o_steps), np.stack(s_steps).astype(_F32)


# ---- owner aggregates --------------------------------------------------------
def _owner_totals(s: EnvState):
    oh_p = (s.p_owner[:, None] == _ARANGE_A[None, :]) & s.p_active[:, None]
    oh_f = (s.f_owner[:, None] == _ARANGE_A[None, :]) & s.f_active[:, None]
    tot = (s.p_ships[:, None] * oh_p).sum(0) + (s.f_ships[:, None] * oh_f).sum(0)
    return tot.astype(_F32), (oh_p.any(0) | oh_f.any(0))


def _owner_prod(s: EnvState):
    pa = s.p_active & NON_COMET
    oh = (s.p_owner[:, None] == _ARANGE_A[None, :]) & pa[:, None]
    return (s.p_prod[:, None] * oh).sum(0).astype(_F32)


def _owner_facts(s: EnvState):
    tot, _ = _owner_totals(s)
    share = tot / (tot.sum() + 1e-9)
    rank = (tot[None, :] > tot[:, None]).sum(1).astype(_F32) / (NUM_AGENTS - 1)
    prod = _owner_prod(s)
    prod_share = prod / (prod.sum() + 1e-9)
    return share.astype(_F32), rank.astype(_F32), prod_share.astype(_F32)


def _owner_block(owners, share, rank, prod_share):
    oc = np.clip(owners, 0, NUM_AGENTS - 1)
    has = (owners >= 0).astype(_F32)
    return np.stack([share[oc] * has, rank[oc] * has, prod_share[oc] * has],
                    axis=1).astype(_F32)


def _owner_share_at(s: EnvState, o_traj, s_traj, h):
    trel = (s.f_arrival - s.step).astype(_F32)
    f_oh = (s.f_owner[:, None] == _ARANGE_A[None, :]) & s.f_active[:, None]
    p_oh = o_traj[h][:, None] == _ARANGE_A[None, :]
    landed = (s_traj[h][:, None] * p_oh).sum(0)
    airborne = (np.where(trel[:, None] > h, s.f_ships[:, None], 0.0) * f_oh).sum(0)
    tot = (landed + airborne).astype(_F32)
    share = tot / (tot.sum() + 1e-9)
    return np.where(o_traj[h] >= 0, share[np.clip(o_traj[h], 0, NUM_AGENTS - 1)],
                    0.0).astype(_F32)


# ---- globals + reward shares -------------------------------------------------
def global_features(s: EnvState):
    _, alive = _owner_totals(s)
    n_alive = _F32(alive.sum())
    return np.array([
        _F32(s.step) / 500.0,
        (n_alive - 1.0) / (NUM_AGENTS - 1),
        (_F32(s.ang_vel) - AV_MID) / AV_HALF,
    ], _F32)


def shares_for(s: EnvState, me):
    share, _, prod_share = _owner_facts(s)
    return share[me], prod_share[me]


# ---- NAVIGATION edge: dense, source-centric (E[i,j] = march i->j) ------------
def nav_edge(s: EnvState, me, o_traj, s_traj):
    am = s.p_active & NON_COMET
    x, y, ships, prod = s.p_x, s.p_y, s.p_ships, s.p_prod
    owned = (s.p_owner != -1).astype(_F32)
    base_a = np.arctan2(y - CENTER, x - CENTER)
    orb_r = np.hypot(x - CENTER, y - CENTER)
    rot = s.p_rot.astype(bool)

    def pos_at(t):                       # future pos of TARGET j (cols)
        a = base_a[None, :] + s.ang_vel * t
        px = np.where(rot[None, :], CENTER + orb_r[None, :] * np.cos(a), x[None, :])
        py = np.where(rot[None, :], CENTER + orb_r[None, :] * np.sin(a), y[None, :])
        return px.astype(_F32), py.astype(_F32)

    d0 = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    t = np.clip(d0 / _speed(ships + 1.0, s.max_speed)[None, :], 0.0, 200.0).astype(_F32)
    for _ in range(TRAVEL_ITERS):
        px, py = pos_at(t)
        d = np.hypot(px - x[:, None], py - y[:, None])
        g = ships[None, :] + (owned * prod)[None, :] * t
        t = np.clip(d / _speed(g + 1.0, s.max_speed), 0.0, 200.0).astype(_F32)
    t2 = t
    px2, py2 = pos_at(t2)
    travel_now = np.tanh(t2 / EDGE_T_NORM)

    spd_i = _speed(np.maximum(ships, 1.0) + 1.0, s.max_speed)
    durs = []
    for tau in TAU:
        a = base_a + s.ang_vel * _F32(tau)
        sx = np.where(rot, CENTER + orb_r * np.cos(a), x)
        sy = np.where(rot, CENTER + orb_r * np.sin(a), y)
        d = np.hypot(sx[:, None] - sx[None, :], sy[:, None] - sy[None, :])
        durs.append(d / spd_i[:, None])
    durs = np.stack(durs, 0).astype(_F32)
    best, arg = durs.min(0), durs.argmin(0)
    travel_best = np.tanh(best / EDGE_T_NORM)
    window_open = np.tanh(np.asarray(TAU, _F32)[arg] / WINDOW_NORM)

    dx, dy = px2 - x[:, None], py2 - y[:, None]
    l2 = dx * dx + dy * dy
    safe = np.where(l2 == 0.0, 1.0, l2)
    tt = np.clip(((CENTER - x[:, None]) * dx + (CENTER - y[:, None]) * dy) / safe, 0.0, 1.0)
    sd = np.hypot(x[:, None] + tt * dx - CENTER, y[:, None] + tt * dy - CENTER)
    sun_blocked = np.where(l2 == 0.0,
                           np.hypot(x[:, None] - CENTER, y[:, None] - CENTER) < SUN_RADIUS,
                           sd < SUN_RADIUS).astype(_F32)

    oi, oj = s.p_owner[:, None], s.p_owner[None, :]
    both_mine = (oi == me) & (oj == me)
    same_rival = (oi == oj) & (oi >= 0) & (oi != me)
    same_owner = np.where(both_mine, 1.0, np.where(same_rival, 0.0, -1.0)).astype(_F32)

    k2 = np.clip(np.ceil(t2 - 1e-6).astype(np.int64), 0, PROJ_H)
    cols = np.broadcast_to(np.arange(MAX_P)[None, :], (MAX_P, MAX_P))
    def_proj = s_traj[k2, cols]
    own_proj = o_traj[k2, cols]
    tail = np.maximum(t2 - PROJ_H, 0.0)
    def_proj = def_proj + np.where(own_proj >= 0, prod[None, :], 0.0) * tail
    defenders = np.where(own_proj == me, 0.0, def_proj)
    capture_margin = _signed_log(ships[:, None] - defenders)

    co_owned = (s.p_owner[:, None] == s.p_owner[None, :]) & (s.p_owner[:, None] >= 0)
    reinf_src = co_owned & _NOT_SELF & am[:, None]
    t_reinf = np.where(reinf_src, t2, BIG).min(0)
    rr = np.tanh((t2 - t_reinf[None, :]) / 20.0)
    reinforce_race = np.where((s.p_owner >= 0)[None, :], rr, 1.0).astype(_F32)

    E = np.stack([travel_now, travel_best, window_open, sun_blocked,
                  same_owner, capture_margin, reinforce_race], axis=-1).astype(_F32)
    valid = (am[:, None] & am[None, :]) & _NOT_SELF
    return E * valid[:, :, None], t2


# ---- BATTLE edge: sparse, destination-first (E[i,j] = traffic j->i) ----------
def battle_edge(s: EnvState, me):
    P = MAX_P
    am = s.p_active & NON_COMET
    valid = s.f_active & (s.f_target >= 0)
    dest = np.clip(s.f_target, 0, P - 1)
    match = (s.p_id[None, :] == s.f_from[:, None]) & (s.f_from[:, None] >= 0)
    has_src = match.any(1)
    src = np.argmax(match, axis=1)
    use = valid & has_src
    flat = dest * P + src
    fsh = np.where(use, s.f_ships, 0.0).astype(_F32)
    trel = (s.f_arrival - s.step).astype(_F32)

    total = np.zeros((P * P,), _F32); np.add.at(total, flat, fsh)
    count = np.zeros((P * P,), _F32); np.add.at(count, flat, use.astype(_F32))
    maxsh = np.zeros((P * P,), _F32)
    np.maximum.at(maxsh, flat, np.where(use, s.f_ships, 0.0).astype(_F32))
    eta_min = np.full((P * P,), BIG, _F32)
    np.minimum.at(eta_min, flat, np.where(use, trel, BIG).astype(_F32))

    total = total.reshape(P, P); count = count.reshape(P, P)
    maxsh = maxsh.reshape(P, P); eta_min = eta_min.reshape(P, P)
    exists = (count > 0).astype(_F32)

    total_ships = np.log1p(total) / LOG501
    earliest_eta = np.tanh(np.where(exists > 0, eta_min, 0.0) / 20.0)
    num_fleets = np.tanh(count / 4.0)
    agg_speed = np.tanh(_speed(maxsh + 1.0, s.max_speed) / 6.0) * exists

    oi = s.p_owner[:, None]; oj = s.p_owner[None, :]
    is_reinforce = ((oj == oi) & (oj >= 0)).astype(_F32) * exists
    is_attack = ((oj != oi) & (oj >= 0) & (oi >= 0)).astype(_F32) * exists

    E = np.stack([exists, total_ships, earliest_eta, num_fleets,
                  is_reinforce, is_attack, agg_speed], axis=-1).astype(_F32)
    block = (am[:, None] & am[None, :])
    return E * block[:, :, None]


# ---- PLANET token (44) -------------------------------------------------------
def planet_features(s: EnvState, me, o_traj, s_traj, t2, gfeat, owner_facts):
    pm = s.p_active & NON_COMET
    x, y = s.p_x, s.p_y
    owner = s.p_owner
    base_a = np.arctan2(y - CENTER, x - CENTER)
    dist_sun = np.hypot(x - CENTER, y - CENTER)
    is_comet = ~NON_COMET

    static = [
        (x - CENTER) / CENTER,
        (y - CENTER) / CENTER,
        np.cos(base_a),
        np.sin(base_a),
        s.p_rot.astype(_F32),
        dist_sun / CENTER,
        s.p_prod / 5.0,
        _ships_norm(s.p_ships),
        (owner == me).astype(_F32),
        (owner == -1).astype(_F32),
        is_comet.astype(_F32),
        np.zeros_like(x, _F32),
    ]

    share, rank, prod_share = owner_facts
    ob = _owner_block(owner, share, rank, prod_share)

    valid_f = s.f_active & (s.f_target >= 0)
    tgt = np.clip(s.f_target, 0, MAX_P - 1)
    towner = owner[tgt]
    friendly_f = valid_f & (s.f_owner == towner)
    enemy_f = valid_f & (s.f_owner != towner)
    in_fr = np.zeros(MAX_P, _F32); np.add.at(in_fr, tgt, np.where(friendly_f, s.f_ships, 0.0).astype(_F32))
    in_en = np.zeros(MAX_P, _F32); np.add.at(in_en, tgt, np.where(enemy_f, s.f_ships, 0.0).astype(_F32))
    cur = np.maximum(s.p_ships, 1.0)

    nb_ok = pm[None, :] & _NOT_SELF
    neg = np.where(nb_ok, -t2, -BIG)
    topi = np.argsort(-neg, axis=1, kind="stable")[:, :K_NEAREST]
    topv = np.take_along_axis(neg, topi, axis=1)
    sel_ok = topv > (-BIG / 2)
    same_nb = (owner[topi] == owner[:, None]) & sel_ok
    nearby_pct = same_nb.sum(1) / np.maximum(sel_ok.sum(1), 1.0)

    conflict = [
        (in_en > 0).astype(_F32),
        np.log1p(in_en) / LOG501,
        np.log1p(in_fr) / LOG501,
        np.tanh((in_en - in_fr) / cur),
        np.tanh(in_fr / cur),
        nearby_pct.astype(_F32),
    ]

    proj = []
    for h in HORIZONS:
        o_h, s_h = o_traj[h], s_traj[h]
        proj.append(_ships_norm(s_h))
        proj.append((o_h == me).astype(_F32))
        proj.append(((o_h != me) & (o_h != -1)).astype(_F32))
        proj.append(_owner_share_at(s, o_traj, s_traj, h))

    feats = np.stack(static + conflict + proj, axis=1).astype(_F32)
    feats = np.concatenate([feats, ob, np.broadcast_to(gfeat[None, :], (MAX_P, N_GLOBAL))], axis=1)
    return (feats * pm[:, None]).astype(_F32), pm


# ---- FLEET token (14) + fleet->dest bias ------------------------------------
def fleet_features(s: EnvState, me, gfeat, owner_facts):
    fm = s.f_active
    has_tgt = fm & (s.f_target >= 0)
    trel = (s.f_arrival - s.step).astype(_F32)
    t_impact = np.where(has_tgt, np.tanh(trel / T_NORM), 1.0).astype(_F32)
    will_die_sun = fm & (s.f_target == -2)
    ships_norm = _ships_norm(s.f_ships)

    share, rank, prod_share = owner_facts
    ob = _owner_block(s.f_owner, share, rank, prod_share)

    entity = np.stack([
        (s.f_x - CENTER) / CENTER,
        (s.f_y - CENTER) / CENTER,
        np.cos(s.f_angle),
        np.sin(s.f_angle),
        ships_norm,
        (s.f_owner == me).astype(_F32),
        t_impact,
        will_die_sun.astype(_F32),
    ], axis=1).astype(_F32)
    feats = np.concatenate(
        [entity, ob, np.broadcast_to(gfeat[None, :], (MAX_F, N_GLOBAL))], axis=1)

    dest_slot = np.clip(s.f_target, 0, MAX_P - 1)
    dest_owner = s.p_owner[dest_slot]
    is_reinf = (has_tgt & (s.f_owner == dest_owner)).astype(_F32)
    dbias = np.stack([t_impact, ships_norm, is_reinf], axis=1).astype(_F32)
    return (feats * fm[:, None]).astype(_F32), fm, dest_slot, dbias


# ---- assembly ----------------------------------------------------------------
def extract_one(s: EnvState, me, o_traj=None, s_traj=None):
    """Numpy twin of features_4p._extract_one. Returns
    pf, pm, ff, fm, nav, battle, fdest, fdbias."""
    if o_traj is None:
        o_traj, s_traj = garrison_projection_np(s)
    gfeat = global_features(s)
    of = _owner_facts(s)
    nav, t2 = nav_edge(s, me, o_traj, s_traj)
    battle = battle_edge(s, me)
    pf, pm = planet_features(s, me, o_traj, s_traj, t2, gfeat, of)
    ff, fm, fdest, fdbias = fleet_features(s, me, gfeat, of)
    return pf, pm, ff, fm, nav, battle, fdest, fdbias
