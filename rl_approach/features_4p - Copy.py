"""Vectorized JAX 4-player feature extraction — the honest sensor suite.

Implements DESIGN_4p_v2.md: two FACTUAL operators feed the network; the network
owns ALL judgement (which corners matter, who the threat is, whether to
coordinate). The line is **physics yes, strategy no**.

OPERATOR A (per planet, the spine): the committed-state garrison trajectory,
sampled at t in {0,1,2,3,4,8,16}. Reuses features.garrison_projection — do-nothing
(no assumed launches), exact engine combat rule, in-flight fleets honored. We feed
the sampled CURVE, never hand-picked summary stats. owner_share(t) is
FLEET-INCLUSIVE (still-airborne force counts; f_arrival>t gate prevents
double-counting force already landed in the trajectory).

OPERATOR B (per pair): a 48x48x7 relational tensor of CONDITIONAL march facts
("if i marched on j ..."): travel_now, travel_best (over launch-delay tau),
window_open, sun_blocked, signed capture_margin, reinforce_race, and same_owner
(the PRIMARY 4p structure channel). FROM-axis = every planet; the mine-rows double
as the action menu (no separate action tensor).

Dims (v3.1; comets NOT represented):
    PLANET 7 static + 28 trajectory + 7 global = 42
    FLEET  11 entity + 7 global = 18
    GLOBALS 7   (all aggregate facts)
    RELATIONAL 48 x 48 x 7

REQUIRES SJ.NUM_AGENTS == 4 (set module-locally in the 4p entry point BEFORE the
first array/jit, exactly like jax_parity_test_4p.py). garrison_projection's
4-owner combat branch only runs when NUM_AGENTS != 2.

v3.1 scope notes:
  - Comets are NOT tokens and carry NO features (no is_comet/expiry_norm); the
    planet token mask is active & non-comet, matching the 1v1 agent. Comet SHIPS
    still count in owner_share / my_share / leader_share — they are real score.
  - owner_share(t) is fleet-inclusive (§2.3): owner_total(t) = landed garrison the
    owner holds at t + its fleets with f_arrival>t (still airborne). The gate keeps
    a fleet counted once.
  - same_owner (R6, edge ch index 6): 3-way both-mine(1.0)/same-rival(0.5)/
    different(0.0) — info-theoretically absent from the tokens (is_other collapses
    3 rivals to 1 bit); the substrate for bloc/coalition reasoning.
  - travel_now (R0) is the accurate 2-pass launch-now ETA; travel_best/window_open
    (R1/R2) use a cheaper 1-pass tau-scan — both honest at their own definition.
  - The fleet->destination bias (DESIGN v3.1 §5) lives in the MODEL and is the
    gated primary ablation; this extractor stays its OFF (baseline) arm.
"""
import jax
import jax.numpy as jnp

import sim_jax as SJ
from features import (garrison_projection, _ships_norm, _speed, PROJ_H,
                      NON_COMET, CENTER, SUN_RADIUS, LOG501, T_NORM, EDGE_T_NORM,
                      AV_MID, AV_HALF)

BIG = 1e9

PLANET_FEAT_DIM = 42   # 7 static + 28 trajectory + 7 global (v3.1; comets excluded)
FLEET_FEAT_DIM = 18    # 11 entity + 7 global
N_GLOBAL = 7
N_EDGE = 7             # +same_owner (v3.1 primary 4p structure channel)

# Operator A trajectory sample points (geometric; v3.1 added t=3 for sharper
# near-term defensive timing). Every sample must be <= PROJ_H.
TRAJ_TS = (0, 1, 2, 3, 4, 8, 16)
assert max(TRAJ_TS) <= PROJ_H

# Operator B launch-delay scan for orbital optionality (travel_best/window_open).
TAU = (0.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0)
WINDOW_NORM = 16.0     # tanh scale for window_open


def _signed_norm(x):
    """Signed log compression — preserves sign and wide dynamic range."""
    return jnp.sign(x) * jnp.log1p(jnp.abs(x)) / LOG501


def _owner_share_traj(s, o_traj, s_traj, ts):
    """Fleet-inclusive owner_share per planet for each sampled slice t in `ts`
    (v3.1 §2.3). owner_total(t) = landed garrison the owner holds at t (s_traj)
    + its STILL-AIRBORNE fleets (f_arrival - step > t). The gate keeps a fleet
    counted once: a fleet already landed by t is in s_traj, not re-added. Per
    planet -> its owner's share at t (neutral -> 0). Returns a list of (MAX_P,)."""
    A = SJ.NUM_AGENTS
    fdt = s.p_x.dtype
    trel = (s.f_arrival - s.step).astype(fdt)                  # turns to land
    f_oh = (s.f_owner[:, None] == jnp.arange(A)[None, :]) & s.f_active[:, None]
    out = []
    for t in ts:
        p_oh = o_traj[t][:, None] == jnp.arange(A)[None, :]    # (MAX_P, A)
        landed = (s_traj[t][:, None] * p_oh).sum(0)            # (A,)
        airborne = (jnp.where(trel[:, None] > t, s.f_ships[:, None], 0.0)
                    * f_oh).sum(0)                             # (A,)
        tot = landed + airborne
        share = tot / (tot.sum() + 1e-9)
        out.append(jnp.where(o_traj[t] >= 0,
                             share[jnp.clip(o_traj[t], 0, A - 1)], 0.0))
    return out


def _owner_totals(s: SJ.EnvState):
    """(A,) total owned ships per player (planets incl. comets + fleets), and the
    (A,) bool alive mask (has any planet or fleet). The actual score race."""
    A = SJ.NUM_AGENTS
    oh_p = (s.p_owner[:, None] == jnp.arange(A)[None, :]) & s.p_active[:, None]
    oh_f = (s.f_owner[:, None] == jnp.arange(A)[None, :]) & s.f_active[:, None]
    tot = (s.p_ships[:, None] * oh_p).sum(0) + (s.f_ships[:, None] * oh_f).sum(0)
    alive = oh_p.any(0) | oh_f.any(0)
    return tot, alive


def global_features(s: SJ.EnvState, me):
    """(7,): game_phase, my_share-0.25, prod_share-0.25, leader_share-0.25,
    my_rank/3, ang_vel_norm, alive_frac. All aggregate FACTS. (Comet SHIPS DO
    count in the shares — real score — but no comet-timing global is carried.)"""
    fdt = s.p_x.dtype
    A = SJ.NUM_AGENTS
    tot, alive = _owner_totals(s)
    allt = tot.sum() + 1e-9
    share = tot / allt
    my_share = share[me]
    leader_share = share.max()
    my_rank = (tot > tot[me]).sum().astype(fdt) / (A - 1)      # 0 = leader

    pa_nc = s.p_active & NON_COMET
    oh_p = (s.p_owner[:, None] == jnp.arange(A)[None, :]) & pa_nc[:, None]
    prod_o = (s.p_prod[:, None] * oh_p).sum(0)                 # (A,)
    prod_share = prod_o[me] / (prod_o.sum() + 1e-9)

    n_alive = alive.sum().astype(fdt)
    alive_frac = (n_alive - 1.0) / (A - 1)

    phase = s.step.astype(fdt) / 500.0
    avn = (s.ang_vel - AV_MID) / AV_HALF
    return jnp.stack([phase, my_share - 0.25, prod_share - 0.25,
                      leader_share - 0.25, my_rank, avn, alive_frac]).astype(fdt)


def planet_features(s: SJ.EnvState, me, o_traj, s_traj):
    """(feats (MAX_P, 42), token_mask (MAX_P,)). token_mask = active NON-COMET
    planets (comets are not tokens in v1). o_traj/s_traj: garrison_projection
    output (PROJ_H+1, MAX_P)."""
    fdt = s.p_x.dtype
    pm = s.p_active & NON_COMET                       # comets are NOT tokens
    x, y = s.p_x, s.p_y
    base_a = jnp.arctan2(y - CENTER, x - CENTER)
    dist_sun = jnp.hypot(x - CENTER, y - CENTER)

    static = [
        (x - CENTER) / CENTER,
        (y - CENTER) / CENTER,
        dist_sun / CENTER,
        s.p_rot.astype(fdt),
        jnp.cos(base_a),
        jnp.sin(base_a),
        s.p_prod / 5.0,
    ]                                                # 7

    shares = _owner_share_traj(s, o_traj, s_traj, TRAJ_TS)   # fleet-inclusive
    traj = []
    for i, t in enumerate(TRAJ_TS):
        o_t, s_t = o_traj[t], s_traj[t]
        traj.append(_ships_norm(s_t))
        traj.append((o_t == me).astype(fdt))
        traj.append(((o_t != me) & (o_t != -1)).astype(fdt))
        traj.append(shares[i])
    # 7 * 4 = 28

    feats = jnp.stack(static + traj, axis=1)         # (MAX_P, 35)
    g = jnp.broadcast_to(global_features(s, me)[None, :], (SJ.MAX_P, N_GLOBAL))
    feats = jnp.concatenate([feats, g], axis=1)      # (MAX_P, 42)
    return feats * pm[:, None], pm


def fleet_features(s: SJ.EnvState, me):
    """(feats (MAX_F, 18), mask (MAX_F,))."""
    fdt = s.p_x.dtype
    A = SJ.NUM_AGENTS
    fm = s.f_active
    has_tgt = fm & (s.f_target >= 0)
    tgt = jnp.clip(s.f_target, 0, SJ.MAX_P - 1)
    trel = (s.f_arrival - s.step).astype(fdt)
    t_imp = jnp.where(has_tgt, jnp.tanh(trel / T_NORM), 1.0)
    tgt_owner = s.p_owner[tgt]
    tgt_mine = has_tgt & (tgt_owner == me)
    tgt_other = has_tgt & (tgt_owner != me)
    will_die = fm & (s.f_target == -2)

    tot, _ = _owner_totals(s)
    share = tot / (tot.sum() + 1e-9)
    own_share = jnp.where(s.f_owner >= 0, share[jnp.clip(s.f_owner, 0, A - 1)], 0.0)

    feats = jnp.stack([
        (s.f_x - CENTER) / CENTER,
        (s.f_y - CENTER) / CENTER,
        jnp.cos(s.f_angle),
        jnp.sin(s.f_angle),
        t_imp,
        tgt_mine.astype(fdt),
        tgt_other.astype(fdt),
        will_die.astype(fdt),
        _ships_norm(s.f_ships),
        (s.f_owner == me).astype(fdt),
        own_share,
    ], axis=1)                                        # (MAX_F, 11)

    g = jnp.broadcast_to(global_features(s, me)[None, :], (SJ.MAX_F, N_GLOBAL))
    feats = jnp.concatenate([feats, g], axis=1)       # (MAX_F, 18)
    return feats * fm[:, None], fm


def edge_features(s: SJ.EnvState, me, o_traj, s_traj):
    """Operator B: (MAX_P, MAX_P, 7), row = src i, col = tgt j.
    R0 travel_now, R1 travel_best, R2 window_open, R3 sun_blocked,
    R4 capture_margin (signed, continuous), R5 reinforce_race,
    R6 same_owner (3-way both-mine/same-rival/different — primary 4p structure).
    Comets are excluded (action/edge menu is active & non-comet)."""
    fdt = s.p_x.dtype
    am = s.p_active & NON_COMET                       # action/edge mask
    x, y, ships, prod = s.p_x, s.p_y, s.p_ships, s.p_prod
    owned = (s.p_owner != -1).astype(fdt)
    base_a = jnp.arctan2(y - CENTER, x - CENTER)
    orb_r = jnp.hypot(x - CENTER, y - CENTER)

    def pos_at(t):  # t (P,P): future pos of TARGET j (cols), per pair
        a = base_a[None, :] + s.ang_vel * t
        px = jnp.where(s.p_rot[None, :], CENTER + orb_r[None, :] * jnp.cos(a), x[None, :])
        py = jnp.where(s.p_rot[None, :], CENTER + orb_r[None, :] * jnp.sin(a), y[None, :])
        return px, py

    # --- R0 travel_now: accurate 2-pass launch-now ETA (mirrors features.edge) ---
    d0 = jnp.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    t1 = jnp.clip(d0 / _speed(ships + 1.0, s.max_speed)[None, :], 0.0, 200.0)
    px1, py1 = pos_at(t1)
    d1 = jnp.hypot(px1 - x[:, None], py1 - y[:, None])
    g1 = ships[None, :] + (owned * prod)[None, :] * t1
    t2 = jnp.clip(d1 / _speed(g1 + 1.0, s.max_speed), 0.0, 200.0)
    px2, py2 = pos_at(t2)
    travel_now = jnp.tanh(t2 / EDGE_T_NORM)

    # --- R1/R2 travel_best & window_open: 1-pass tau-scan (orbital optionality) ---
    # for each launch delay tau, place BOTH endpoints at their tau positions and
    # estimate flight duration dist/speed; best = min over tau, window = argmin tau.
    spd_i = _speed(jnp.maximum(ships, 1.0) + 1.0, s.max_speed)
    durs = []
    for tau in TAU:
        a = base_a + s.ang_vel * tau
        sx = jnp.where(s.p_rot, CENTER + orb_r * jnp.cos(a), x)
        sy = jnp.where(s.p_rot, CENTER + orb_r * jnp.sin(a), y)
        d = jnp.hypot(sx[:, None] - sx[None, :], sy[:, None] - sy[None, :])
        durs.append(d / spd_i[:, None])
    durs = jnp.stack(durs, axis=0)                    # (n_tau, P, P)
    best = durs.min(axis=0)
    arg = durs.argmin(axis=0)
    tau_arr = jnp.asarray(TAU, fdt)
    travel_best = jnp.tanh(best / EDGE_T_NORM)
    window_open = jnp.tanh(tau_arr[arg] / WINDOW_NORM)

    # --- R3 sun_blocked: src now -> tgt intercept segment crosses the sun ---
    dx, dy = px2 - x[:, None], py2 - y[:, None]
    l2 = dx * dx + dy * dy
    safe = jnp.where(l2 == 0.0, 1.0, l2)
    tt = jnp.clip(((CENTER - x[:, None]) * dx + (CENTER - y[:, None]) * dy) / safe, 0.0, 1.0)
    sd = jnp.hypot(x[:, None] + tt * dx - CENTER, y[:, None] + tt * dy - CENTER)
    sun_blocked = jnp.where(l2 == 0.0,
                            jnp.hypot(x[:, None] - CENTER, y[:, None] - CENTER) < SUN_RADIUS,
                            sd < SUN_RADIUS)

    # --- R4 capture_margin: signed (ships_i - defenders_at_arrival_j) ---
    # defenders read from the do-nothing projection at the arrival turn; a target
    # projected MINE at arrival contributes 0 defenders (it's reinforcement).
    k2 = jnp.clip(jnp.ceil(t2 - 1e-6).astype(jnp.int32), 0, PROJ_H)
    cols = jnp.broadcast_to(jnp.arange(SJ.MAX_P)[None, :], (SJ.MAX_P, SJ.MAX_P))
    def_proj = s_traj[k2, cols]
    own_proj = o_traj[k2, cols]
    tail = jnp.maximum(t2 - PROJ_H, 0.0)
    def_proj = def_proj + jnp.where(own_proj >= 0, prod[None, :], 0.0) * tail
    defenders = jnp.where(own_proj == me, 0.0, def_proj)
    capture_margin = _signed_norm(ships[:, None] - defenders)

    # --- R5 reinforce_race: does i->j beat j's owner's nearest reinforcement? ---
    # t_reinforce_j = min travel_now from another planet owned by owner(j) to j.
    co_owned = (s.p_owner[:, None] == s.p_owner[None, :]) & (s.p_owner[:, None] >= 0)
    not_self = ~jnp.eye(SJ.MAX_P, dtype=bool)
    reinf_src = co_owned & not_self & am[:, None]      # src q owns->reinforces tgt j
    t_reinf = jnp.where(reinf_src, t2, BIG).min(axis=0)   # (P,) per target j
    j_owned = s.p_owner >= 0
    rr = jnp.tanh((t2 - t_reinf[None, :]) / 20.0)
    reinforce_race = jnp.where(j_owned[None, :], rr, 1.0)  # neutral j: sentinel 1

    # --- R6 same_owner (v3.1 PRIMARY 4p structure channel) ---
    # 3-way relation that lets attention assemble "this cluster is one empire"
    # from a column. Unrecoverable from is_other (3 rivals -> 1 bit) or owner_share
    # (two rivals can tie). both-mine=1.0 / same-rival=0.5 / different|neutral=0.0.
    oi, oj = s.p_owner[:, None], s.p_owner[None, :]
    both_mine = (oi == me) & (oj == me)
    same_rival = co_owned & (oi != me)                 # same owner, and not mine
    same_owner = jnp.where(both_mine, 1.0,
                           jnp.where(same_rival, 0.5, 0.0)).astype(fdt)

    E = jnp.stack([
        travel_now,
        travel_best,
        window_open,
        sun_blocked.astype(fdt),
        capture_margin,
        reinforce_race,
        same_owner,
    ], axis=-1)                                       # (MAX_P, MAX_P, 7)
    valid = (am[:, None] & am[None, :]) & not_self
    return E * valid[:, :, None]


def _extract_one(s, me, o_traj, s_traj):
    pf, pm = planet_features(s, me, o_traj, s_traj)
    ff, fm = fleet_features(s, me)
    edge = edge_features(s, me, o_traj, s_traj)
    return pf, pm, ff, fm, edge


def projection_b(state_b):
    """Batched committed-state projection (seat-independent; compute once, share
    between all seats and store with the rollout)."""
    return jax.vmap(garrison_projection)(state_b)


def extract(state_b, me, proj_b=None):
    if proj_b is None:
        proj_b = projection_b(state_b)
    return jax.vmap(lambda s, o, t: _extract_one(s, me, o, t))(state_b, *proj_b)


def extract_pe(state_b, me_b, proj_b=None):
    """Per-env seat me_b (B,) — needed for seat-randomized 4p self-play."""
    if proj_b is None:
        proj_b = projection_b(state_b)
    return jax.vmap(_extract_one)(state_b, me_b, *proj_b)
