"""Vectorized JAX 4-player feature extraction — FINAL two-stream spec.

Regime: ONE training run, compute available -> features are deliberately RICH and
REDUNDANT (precompute what the model would otherwise learn blind). Only genuinely
inert / non-generalizable signals are excluded (fleet_id, raw planet IDs as fed
scalars, origin as a fleet scalar — source identity is carried STRUCTURALLY by the
battle-edge row).

DIRECTIONALITY DOCTRINE (locked):
  NAVIGATION edge  E_nav[i,j]    = march i->j   (i = SOURCE)      DENSE
       "where can I send force?"  -> i reads its row = outgoing reach
  BATTLE edge      E_battle[i,j]  = traffic j->i  (i = DESTINATION) SPARSE
       "who is sending force to me?" -> i reads its row = incoming threats
  A launched fleet is severed from its source (no recall), so its only live
  consumer is the destination => battle is an incoming-traffic graph stored
  DESTINATION-FIRST. Opposite directionality is why per-planet gating is powerful.

GLOBALS are slimmed to 3 truly-global facts; everything owner-specific is an
OWNER BLOCK (owner_share/rank/prod_share) stamped on EVERY token (owner-relative,
seat-invariant -> supports 4-fold symmetry aug). my_share/prod_share for reward
shaping are exposed separately via shares_for() (no longer a token global).

The committed-state projection (features.garrison_projection) is the spine and is
verified by proj_guard_4p.py (grouped multi-attacker + resolved arrival).

REQUIRES SJ.NUM_AGENTS == 4 (set module-locally before the first array/jit).
"""
import jax
import jax.numpy as jnp

import sim_jax as SJ
from features import (garrison_projection, _ships_norm, _speed, PROJ_H,
                      NON_COMET, CENTER, SUN_RADIUS, LOG501, T_NORM, EDGE_T_NORM,
                      AV_MID, AV_HALF)

BIG = 1e9

# ---- token / edge dimension lock --------------------------------------------
N_GLOBAL = 3            # game_phase, alive_frac, ang_vel_norm (stamped on tokens)
N_OWNER = 3             # owner_share, owner_rank, owner_prod_share (per token)
PLANET_FEAT_DIM = 44    # 12 static + 3 owner + 6 conflict + 20 proj + 3 global
FLEET_FEAT_DIM = 14     # 8 entity + 3 owner + 3 global
N_NAV_EDGE = 7
N_BATTLE_EDGE = 7
N_FLEET_BIAS = 3        # fleet->dest bias: [t_impact, ships_norm, is_reinforce]

HORIZONS = (1, 2, 3, 5, 8)                 # projection sample points
assert max(HORIZONS) <= PROJ_H
TAU = (0.0, 8.0, 16.0, 24.0, 32.0)         # 5-point launch-delay scan (was 7)
WINDOW_NORM = 16.0
TRAVEL_ITERS = 2        # spec: 2-pass orbit-aware ETA
K_NEAREST = 5           # nearby_same_owner_pct neighbourhood (by travel_now)


def _signed_log(x):
    return jnp.sign(x) * jnp.log1p(jnp.abs(x)) / LOG501


# ---- owner aggregates (rank-not-name; fleet-inclusive shares) ----------------
def _owner_totals(s):
    """(A,) total owned ships (active planets incl. comets + active fleets) and
    (A,) alive mask. The score race."""
    A = SJ.NUM_AGENTS
    oh_p = (s.p_owner[:, None] == jnp.arange(A)[None, :]) & s.p_active[:, None]
    oh_f = (s.f_owner[:, None] == jnp.arange(A)[None, :]) & s.f_active[:, None]
    tot = (s.p_ships[:, None] * oh_p).sum(0) + (s.f_ships[:, None] * oh_f).sum(0)
    return tot, (oh_p.any(0) | oh_f.any(0))


def _owner_prod(s):
    """(A,) production owned per player (active NON-COMET planets only)."""
    A = SJ.NUM_AGENTS
    pa = s.p_active & NON_COMET
    oh = (s.p_owner[:, None] == jnp.arange(A)[None, :]) & pa[:, None]
    return (s.p_prod[:, None] * oh).sum(0)


def _owner_facts(s):
    """Per-PLAYER (A,) owner_share, owner_rank/(A-1), owner_prod_share."""
    fdt = s.p_x.dtype
    A = SJ.NUM_AGENTS
    tot, _ = _owner_totals(s)
    share = tot / (tot.sum() + 1e-9)
    rank = (tot[None, :] > tot[:, None]).sum(1).astype(fdt) / (A - 1)
    prod = _owner_prod(s)
    prod_share = prod / (prod.sum() + 1e-9)
    return share, rank, prod_share


def _owner_block(s, owners, share, rank, prod_share):
    """Gather the 3 owner facts onto entities given their owner ids (-1 -> 0)."""
    fdt = s.p_x.dtype
    A = SJ.NUM_AGENTS
    oc = jnp.clip(owners, 0, A - 1)
    has = (owners >= 0).astype(fdt)
    return jnp.stack([share[oc] * has, rank[oc] * has, prod_share[oc] * has], axis=1)


def _owner_share_at(s, o_traj, s_traj, h):
    """(P,) fleet-inclusive board share of planet p's PROJECTED owner at horizon
    h. landed garrison (s_traj) by owner + still-airborne fleets (arrival-step>h),
    counted once. Neutral -> 0."""
    A = SJ.NUM_AGENTS
    fdt = s.p_x.dtype
    trel = (s.f_arrival - s.step).astype(fdt)
    f_oh = (s.f_owner[:, None] == jnp.arange(A)[None, :]) & s.f_active[:, None]
    p_oh = o_traj[h][:, None] == jnp.arange(A)[None, :]
    landed = (s_traj[h][:, None] * p_oh).sum(0)
    airborne = (jnp.where(trel[:, None] > h, s.f_ships[:, None], 0.0) * f_oh).sum(0)
    tot = landed + airborne
    share = tot / (tot.sum() + 1e-9)
    return jnp.where(o_traj[h] >= 0, share[jnp.clip(o_traj[h], 0, A - 1)], 0.0)


# ---- globals (3) + reward shares --------------------------------------------
def global_features(s):
    """(3,) truly-global facts: game_phase, alive_frac, ang_vel_norm.
    Seat-INDEPENDENT (no `me`)."""
    fdt = s.p_x.dtype
    A = SJ.NUM_AGENTS
    _, alive = _owner_totals(s)
    n_alive = alive.sum().astype(fdt)
    return jnp.stack([
        s.step.astype(fdt) / 500.0,
        (n_alive - 1.0) / (A - 1),
        (s.ang_vel - AV_MID) / AV_HALF,
    ]).astype(fdt)


def shares_for(s, me):
    """(my_share, prod_share) for the trainer's potential shaping (NOT a token
    feature anymore). Fleet-inclusive my_share; non-comet prod_share."""
    share, _, prod_share = _owner_facts(s)
    return share[me], prod_share[me]


# ---- NAVIGATION edge: dense, source-centric (E[i,j] = march i->j) ------------
def _nav_geom(s, o_traj, s_traj):
    """SEAT-INDEPENDENT nav geometry — the expensive part (2-pass intercept +
    tau-scan + sun). Returns t2 + the five me-free channels + (def_proj,own_proj)
    that capture_margin needs. Shared across all seats by shared_context."""
    fdt = s.p_x.dtype
    am = s.p_active & NON_COMET
    x, y, ships, prod = s.p_x, s.p_y, s.p_ships, s.p_prod
    owned = (s.p_owner != -1).astype(fdt)
    base_a = jnp.arctan2(y - CENTER, x - CENTER)
    orb_r = jnp.hypot(x - CENTER, y - CENTER)

    def pos_at(t):                       # future pos of TARGET j (cols)
        a = base_a[None, :] + s.ang_vel * t
        px = jnp.where(s.p_rot[None, :], CENTER + orb_r[None, :] * jnp.cos(a), x[None, :])
        py = jnp.where(s.p_rot[None, :], CENTER + orb_r[None, :] * jnp.sin(a), y[None, :])
        return px, py

    # R0 travel_now: 2-pass orbit-aware intercept (capture-sized fleet speed).
    d0 = jnp.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    t = jnp.clip(d0 / _speed(ships + 1.0, s.max_speed)[None, :], 0.0, 200.0)
    for _ in range(TRAVEL_ITERS):
        px, py = pos_at(t)
        d = jnp.hypot(px - x[:, None], py - y[:, None])
        g = ships[None, :] + (owned * prod)[None, :] * t
        t = jnp.clip(d / _speed(g + 1.0, s.max_speed), 0.0, 200.0)
    t2 = t
    px2, py2 = pos_at(t2)
    travel_now = jnp.tanh(t2 / EDGE_T_NORM)

    # R1/R2 travel_best & window_open: tau-scan launch-delay optionality.
    spd_i = _speed(jnp.maximum(ships, 1.0) + 1.0, s.max_speed)
    durs = []
    for tau in TAU:
        a = base_a + s.ang_vel * tau
        sx = jnp.where(s.p_rot, CENTER + orb_r * jnp.cos(a), x)
        sy = jnp.where(s.p_rot, CENTER + orb_r * jnp.sin(a), y)
        d = jnp.hypot(sx[:, None] - sx[None, :], sy[:, None] - sy[None, :])
        durs.append(d / spd_i[:, None])
    durs = jnp.stack(durs, 0)
    best, arg = durs.min(0), durs.argmin(0)
    travel_best = jnp.tanh(best / EDGE_T_NORM)
    window_open = jnp.tanh(jnp.asarray(TAU, fdt)[arg] / WINDOW_NORM)

    # R3 sun_blocked: i now -> intercept(j) segment crosses the sun.
    dx, dy = px2 - x[:, None], py2 - y[:, None]
    l2 = dx * dx + dy * dy
    safe = jnp.where(l2 == 0.0, 1.0, l2)
    tt = jnp.clip(((CENTER - x[:, None]) * dx + (CENTER - y[:, None]) * dy) / safe, 0.0, 1.0)
    sd = jnp.hypot(x[:, None] + tt * dx - CENTER, y[:, None] + tt * dy - CENTER)
    sun_blocked = jnp.where(l2 == 0.0,
                            jnp.hypot(x[:, None] - CENTER, y[:, None] - CENTER) < SUN_RADIUS,
                            sd < SUN_RADIUS).astype(fdt)

    # R6 reinforce_race: beat j's nearest co-owned reinforcement? sentinel 1 if j neutral.
    co_owned = (s.p_owner[:, None] == s.p_owner[None, :]) & (s.p_owner[:, None] >= 0)
    not_self = ~jnp.eye(SJ.MAX_P, dtype=bool)
    reinf_src = co_owned & not_self & am[:, None]
    t_reinf = jnp.where(reinf_src, t2, BIG).min(0)
    rr = jnp.tanh((t2 - t_reinf[None, :]) / 20.0)
    reinforce_race = jnp.where((s.p_owner >= 0)[None, :], rr, 1.0)

    # R5 ingredients (seat-independent): projected defender garrison at arrival.
    k2 = jnp.clip(jnp.ceil(t2 - 1e-6).astype(jnp.int32), 0, PROJ_H)
    cols = jnp.broadcast_to(jnp.arange(SJ.MAX_P)[None, :], (SJ.MAX_P, SJ.MAX_P))
    def_proj = s_traj[k2, cols]
    own_proj = o_traj[k2, cols]
    tail = jnp.maximum(t2 - PROJ_H, 0.0)
    def_proj = def_proj + jnp.where(own_proj >= 0, prod[None, :], 0.0) * tail
    return (t2, travel_now, travel_best, window_open, sun_blocked,
            reinforce_race, def_proj, own_proj)


def nav_edge(s, me, o_traj, s_traj, geom=None):
    """(P,P,7) + t2. Adds the two me-relative channels (R4 same_owner,
    R5 capture_margin) onto the shared seat-independent `geom`.
    R0 travel_now, R1 travel_best, R2 window_open, R3 sun_blocked,
    R4 same_owner(3way +1/0/-1), R5 capture_margin(signed_log), R6 reinforce_race."""
    fdt = s.p_x.dtype
    am = s.p_active & NON_COMET
    not_self = ~jnp.eye(SJ.MAX_P, dtype=bool)
    if geom is None:
        geom = _nav_geom(s, o_traj, s_traj)
    (t2, travel_now, travel_best, window_open, sun_blocked,
     reinforce_race, def_proj, own_proj) = geom

    # R4 same_owner 3-way: both-mine +1 / same-rival 0 / different -1.
    oi, oj = s.p_owner[:, None], s.p_owner[None, :]
    both_mine = (oi == me) & (oj == me)
    same_rival = (oi == oj) & (oi >= 0) & (oi != me)
    same_owner = jnp.where(both_mine, 1.0, jnp.where(same_rival, 0.0, -1.0)).astype(fdt)

    # R5 capture_margin: signed_log(ships_i - defenders_at_arrival_j); 0 if j mine.
    defenders = jnp.where(own_proj == me, 0.0, def_proj)
    capture_margin = _signed_log(s.p_ships[:, None] - defenders)

    E = jnp.stack([travel_now, travel_best, window_open, sun_blocked,
                   same_owner, capture_margin, reinforce_race], axis=-1)
    valid = (am[:, None] & am[None, :]) & not_self
    return E * valid[:, :, None], t2


# ---- BATTLE edge: sparse, destination-first (E[i,j] = traffic j->i) ----------
def battle_edge(s):
    """(P,P,7). SEAT-INDEPENDENT (no `me`). Row i = DESTINATION; col j = SOURCE.
    Populated only where a
    committed fleet from source planet j has resolved destination i (else 0).
    R0 exists, R1 total_ships, R2 earliest_eta, R3 num_fleets, R4 is_reinforce,
    R5 is_attack, R6 agg_speed. Multiple fleets on (j->i) aggregated; cross-source
    structure preserved by distinct source columns."""
    fdt = s.p_x.dtype
    P = SJ.MAX_P
    am = s.p_active & NON_COMET
    valid = s.f_active & (s.f_target >= 0)
    dest = jnp.clip(s.f_target, 0, P - 1)                       # resolved dest slot
    # source SLOT from f_from (a planet ID): match against p_id.
    match = (s.p_id[None, :] == s.f_from[:, None]) & (s.f_from[:, None] >= 0)
    has_src = match.any(1)
    src = jnp.argmax(match, axis=1)
    use = valid & has_src
    flat = dest * P + src                                       # (F,) edge id
    fsh = jnp.where(use, s.f_ships, 0.0)
    trel = (s.f_arrival - s.step).astype(fdt)

    z = jnp.zeros((P * P,), fdt)
    total = z.at[flat].add(fsh)
    count = z.at[flat].add(use.astype(fdt))
    maxsh = z.at[flat].max(jnp.where(use, s.f_ships, 0.0))
    eta_min = jnp.full((P * P,), BIG, fdt).at[flat].min(jnp.where(use, trel, BIG))

    total = total.reshape(P, P)
    count = count.reshape(P, P)
    maxsh = maxsh.reshape(P, P)
    eta_min = eta_min.reshape(P, P)
    exists = (count > 0).astype(fdt)

    total_ships = jnp.log1p(total) / LOG501
    earliest_eta = jnp.tanh(jnp.where(exists > 0, eta_min, 0.0) / 20.0)
    num_fleets = jnp.tanh(count / 4.0)
    agg_speed = jnp.tanh(_speed(maxsh + 1.0, s.max_speed) / 6.0) * exists

    # ownership relation src j -> dest i (rows=i dest, cols=j src)
    oi = s.p_owner[:, None]          # destination owner
    oj = s.p_owner[None, :]          # source owner
    is_reinforce = ((oj == oi) & (oj >= 0)).astype(fdt) * exists
    is_attack = ((oj != oi) & (oj >= 0) & (oi >= 0)).astype(fdt) * exists

    E = jnp.stack([exists, total_ships, earliest_eta, num_fleets,
                   is_reinforce, is_attack, agg_speed], axis=-1)
    block = (am[:, None] & am[None, :])
    return E * block[:, :, None]


# ---- PLANET token (44) -------------------------------------------------------
def _planet_conflict_shared(s, t2):
    """SEAT-INDEPENDENT conflict ingredients: (in_fr, in_en, nearby_pct). The
    expensive bits — fleet scatter onto destinations + k-nearest over t2."""
    fdt = s.p_x.dtype
    pm = s.p_active & NON_COMET
    owner = s.p_owner
    valid_f = s.f_active & (s.f_target >= 0)
    tgt = jnp.clip(s.f_target, 0, SJ.MAX_P - 1)
    towner = owner[tgt]
    friendly_f = valid_f & (s.f_owner == towner)
    enemy_f = valid_f & (s.f_owner != towner)
    z = jnp.zeros(SJ.MAX_P, fdt)
    in_fr = z.at[tgt].add(jnp.where(friendly_f, s.f_ships, 0.0))
    in_en = z.at[tgt].add(jnp.where(enemy_f, s.f_ships, 0.0))
    not_self = ~jnp.eye(SJ.MAX_P, dtype=bool)
    nb_ok = pm[None, :] & not_self
    neg = jnp.where(nb_ok, -t2, -BIG)
    topv, topi = jax.lax.top_k(neg, K_NEAREST)
    sel_ok = topv > (-BIG / 2)
    same_nb = (owner[topi] == owner[:, None]) & sel_ok
    nearby_pct = same_nb.sum(1) / jnp.maximum(sel_ok.sum(1), 1.0)
    return in_fr, in_en, nearby_pct


def planet_features(s, me, o_traj, s_traj, t2, gfeat, owner_facts, conflict_sh=None):
    """(feats (MAX_P,44), token_mask (MAX_P,)). token_mask = active NON-COMET.
    conflict_sh = precomputed (in_fr, in_en, nearby_pct) from _planet_conflict_shared
    (seat-independent); recomputed here when None."""
    fdt = s.p_x.dtype
    pm = s.p_active & NON_COMET
    x, y = s.p_x, s.p_y
    owner = s.p_owner
    base_a = jnp.arctan2(y - CENTER, x - CENTER)
    dist_sun = jnp.hypot(x - CENTER, y - CENTER)
    is_comet = ~NON_COMET

    static = [
        (x - CENTER) / CENTER,
        (y - CENTER) / CENTER,
        jnp.cos(base_a),
        jnp.sin(base_a),
        s.p_rot.astype(fdt),
        dist_sun / CENTER,
        s.p_prod / 5.0,
        _ships_norm(s.p_ships),
        (owner == me).astype(fdt),
        (owner == -1).astype(fdt),
        is_comet.astype(fdt),
        jnp.zeros_like(x),                     # expiry_norm (comet schedule unwired -> 0)
    ]                                          # 12

    share, rank, prod_share = owner_facts
    ob = _owner_block(s, owner, share, rank, prod_share)        # (P,3)

    # ---- conflict / threat (resolved destinations, owner-relative) ----
    # all seat-independent -> shared across seats (the scatter + k-nearest)
    if conflict_sh is None:
        in_fr, in_en, nearby_pct = _planet_conflict_shared(s, t2)
    else:
        in_fr, in_en, nearby_pct = conflict_sh
    cur = jnp.maximum(s.p_ships, 1.0)
    conflict = [
        (in_en > 0).astype(fdt),
        jnp.log1p(in_en) / LOG501,
        jnp.log1p(in_fr) / LOG501,
        jnp.tanh((in_en - in_fr) / cur),
        jnp.tanh(in_fr / cur),
        nearby_pct,
    ]                                          # 6

    # ---- projection block (20) ----
    proj = []
    for h in HORIZONS:
        o_h, s_h = o_traj[h], s_traj[h]
        proj.append(_ships_norm(s_h))
        proj.append((o_h == me).astype(fdt))
        proj.append(((o_h != me) & (o_h != -1)).astype(fdt))
        proj.append(_owner_share_at(s, o_traj, s_traj, h))

    feats = jnp.stack(static + conflict + proj, axis=1)         # (P, 12+6+20=38)
    feats = jnp.concatenate([feats, ob, jnp.broadcast_to(gfeat[None, :], (SJ.MAX_P, N_GLOBAL))], axis=1)
    return feats * pm[:, None], pm


# ---- FLEET token (14) + fleet->dest bias ------------------------------------
def fleet_features(s, me, gfeat, owner_facts):
    """(feats (MAX_F,14), mask, dest_slot (MAX_F,), dbias (MAX_F,3)).
    dest_slot/dbias drive the fleet->destination attention bias in the model."""
    fdt = s.p_x.dtype
    fm = s.f_active
    has_tgt = fm & (s.f_target >= 0)
    trel = (s.f_arrival - s.step).astype(fdt)
    t_impact = jnp.where(has_tgt, jnp.tanh(trel / T_NORM), 1.0)
    will_die_sun = fm & (s.f_target == -2)
    ships_norm = _ships_norm(s.f_ships)

    share, rank, prod_share = owner_facts
    ob = _owner_block(s, s.f_owner, share, rank, prod_share)    # (F,3)

    entity = jnp.stack([
        (s.f_x - CENTER) / CENTER,
        (s.f_y - CENTER) / CENTER,
        jnp.cos(s.f_angle),
        jnp.sin(s.f_angle),
        ships_norm,
        (s.f_owner == me).astype(fdt),
        t_impact,
        will_die_sun.astype(fdt),
    ], axis=1)                                                  # (F,8)
    feats = jnp.concatenate(
        [entity, ob, jnp.broadcast_to(gfeat[None, :], (SJ.MAX_F, N_GLOBAL))], axis=1)

    # fleet->dest bias: [t_impact, ships_norm, is_reinforce(owner(fleet)==owner(dest))]
    dest_slot = jnp.clip(s.f_target, 0, SJ.MAX_P - 1)
    dest_owner = s.p_owner[dest_slot]
    is_reinf = (has_tgt & (s.f_owner == dest_owner)).astype(fdt)
    dbias = jnp.stack([t_impact, ships_norm, is_reinf], axis=1)
    return feats * fm[:, None], fm, dest_slot, dbias


# ---- assembly ----------------------------------------------------------------
def _extract_one(s, me, o_traj, s_traj):
    """Canonical single-seat extraction (reference for parity/gate/numpy port).
    Recomputes everything; extract_seat is the shared-context fast path."""
    gfeat = global_features(s)
    of = _owner_facts(s)
    nav, t2 = nav_edge(s, me, o_traj, s_traj)
    battle = battle_edge(s)
    pf, pm = planet_features(s, me, o_traj, s_traj, t2, gfeat, of)
    ff, fm, fdest, fdbias = fleet_features(s, me, gfeat, of)
    return pf, pm, ff, fm, nav, battle, fdest, fdbias


# ---- shared-context fast path (compute seat-INDEPENDENT work ONCE per state) --
def shared_context(s, o_traj, s_traj):
    """All seat-independent precompute (the expensive geometry/scatters): global
    facts, owner facts, nav geometry, the whole battle edge, and the planet
    conflict block. Reused by every seat via extract_seat -> in self-play the
    intercept solve / tau-scan / fleet scatter / k-nearest run ONCE not 4x."""
    gfeat = global_features(s)
    of = _owner_facts(s)
    geom = _nav_geom(s, o_traj, s_traj)
    battle = battle_edge(s)
    conflict = _planet_conflict_shared(s, geom[0])              # geom[0] = t2
    return gfeat, of, geom, battle, conflict


def extract_seat(s, me, o_traj, s_traj, shared):
    """Seat `me` assembled from precomputed `shared`. Bit-identical to
    _extract_one (verified by features_4p_share_test); only the cheap me-relative
    channels are computed here."""
    gfeat, of, geom, battle, conflict = shared
    nav, t2 = nav_edge(s, me, o_traj, s_traj, geom=geom)
    pf, pm = planet_features(s, me, o_traj, s_traj, t2, gfeat, of, conflict_sh=conflict)
    ff, fm, fdest, fdbias = fleet_features(s, me, gfeat, of)
    return pf, pm, ff, fm, nav, battle, fdest, fdbias


def projection_b(state_b):
    return jax.vmap(garrison_projection)(state_b)


def extract(state_b, me, proj_b=None):
    if proj_b is None:
        proj_b = projection_b(state_b)
    return jax.vmap(lambda s, o, t: _extract_one(s, me, o, t))(state_b, *proj_b)


def extract_pe(state_b, me_b, proj_b=None):
    """Per-env seat me_b (B,) for seat-randomized self-play. Returns
    pf, pm, ff, fm, nav_edge, battle_edge, fdest, fdbias."""
    if proj_b is None:
        proj_b = projection_b(state_b)
    return jax.vmap(_extract_one)(state_b, me_b, *proj_b)


def shared_context_b(state_b, proj_b=None):
    """Batched shared_context. proj_b = (o_traj_b, s_traj_b)."""
    if proj_b is None:
        proj_b = projection_b(state_b)
    return jax.vmap(shared_context)(state_b, *proj_b), proj_b


def extract_seat_b(state_b, me_b, proj_b, shared_b):
    """Batched extract_seat: per-env seat me_b (B,) using shared_b context."""
    return jax.vmap(extract_seat)(state_b, me_b, proj_b[0], proj_b[1], shared_b)
