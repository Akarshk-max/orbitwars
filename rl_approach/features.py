"""Vectorized JAX feature extraction v2: EnvState -> tokens + edge tensor.

Design philosophy: the transformer is a PURE STRATEGIST. All physics —
distances, orbital projection, travel times, fleet impact resolution — is
precomputed here and handed in as numbers. The network never sees a distance
formula. features_np.py mirrors this file exactly for the Kaggle agent;
feature_parity_test.py asserts the two paths produce identical numbers.

Token features (per entity, + 4 globals appended to every token):
  PLANETS (22): ownership(3), ships, prod, x, y, is_orbiting, dist_sun,
    incoming_my, incoming_enemy, t_first_my_impact, t_first_enemy_impact,
    + projection block (v3): will_lose, will_gain, t_change, min_garrison_dip,
    garrison_at_horizon — from a do-nothing engine-rule rollout of the known
    fleet intents over PROJ_H turns (orbit_lite's garrison_status, distilled).
    — incoming/t_first/projection are EXACT, read from the impact intent the
    sim annotates at launch (sim_jax.f_target / f_arrival).
  FLEETS (15): ownership(2), ships, x, y, cos, sin, turns_to_impact,
    target_is_mine, target_is_other, will_die.
  GLOBALS (4): game_phase, ship_share-0.5, prod_share-0.5, ang_vel_norm.

Edge tensor (MAX_P, MAX_P, N_EDGE=4) for the pointer target head — pair
physics i->j computed with a 2-pass fixed point (capture-sized fleet, no
opinion margins): travel_turns, cost_to_capture, affordable, sun_blocked.

Comets are EXCLUDED for now: comet slots are masked out of pm and edges
(and sim_jax excludes them as impact candidates). Their garrisons still
count in ship_share — they are real score.

All single-env functions; `extract` vmaps them over the batch.
"""
import jax
import jax.numpy as jnp

import sim_jax as SJ

CENTER = 50.0
SUN_RADIUS = 10.0
LOG1000 = jnp.log(1000.0)
LOG501 = jnp.log1p(500.0)
BIG = 1e9
T_NORM = 20.0        # tanh scale for impact-time features
EDGE_T_NORM = 40.0   # tanh scale for edge travel time
AV_MID, AV_HALF = 0.0375, 0.0125   # ang_vel range [0.025, 0.05] -> [-1, 1]

PLANET_FEAT_DIM = 22   # 18 entity + 4 global (v3: +5 projection features)
FLEET_FEAT_DIM = 15    # 11 entity + 4 global
N_EDGE = 4
PROJ_H = 8             # do-nothing garrison projection horizon (turns; was 16)
PROJ_T_NORM = 8.0      # tanh scale for flip-time feature

NON_COMET = jnp.arange(SJ.MAX_P) < (SJ.MAX_P - SJ.NUM_COMETS)


def _speed(n, max_speed):
    return jnp.minimum(max_speed, 1.0 + (max_speed - 1.0) *
                       (jnp.log(jnp.maximum(n, 1.0)) / LOG1000) ** 1.5)


def _ships_norm(s):
    return jnp.log1p(jnp.maximum(s, 0.0)) / LOG501


def global_features(s: SJ.EnvState, me):
    """(4,): game_phase, ship_share-0.5, prod_share-0.5, ang_vel_norm.
    ship_share counts ALL owned ships (planets incl. comets + fleets) — the
    actual score race. prod_share counts non-comet planets only."""
    fdt = s.p_x.dtype
    mine_p = s.p_active & (s.p_owner == me)
    enemy_p = s.p_active & (s.p_owner != me) & (s.p_owner != -1)
    mine_f = s.f_active & (s.f_owner == me)
    enemy_f = s.f_active & (s.f_owner != me)
    mine = (s.p_ships * mine_p).sum() + (s.f_ships * mine_f).sum()
    enemy = (s.p_ships * enemy_p).sum() + (s.f_ships * enemy_f).sum()
    ship_share = mine / (mine + enemy + 1e-9) - 0.5
    myprod = (s.p_prod * (mine_p & NON_COMET)).sum()
    enprod = (s.p_prod * (enemy_p & NON_COMET)).sum()
    prod_share = myprod / (myprod + enprod + 1e-9) - 0.5
    phase = s.step.astype(fdt) / 500.0
    avn = (s.ang_vel - AV_MID) / AV_HALF
    return jnp.stack([phase, ship_share, prod_share, avn]).astype(fdt)


def _incoming(s: SJ.EnvState, me):
    """Exact per-planet inbound aggregation from launch-time impact intent.
    Returns (in_my, in_en, t_my, t_en) each (MAX_P,); t_* = BIG if none."""
    fdt = s.p_x.dtype
    valid = s.f_active & (s.f_target >= 0)
    tgt = jnp.clip(s.f_target, 0, SJ.MAX_P - 1)
    fmine = valid & (s.f_owner == me)
    fen = valid & (s.f_owner != me)
    z = jnp.zeros(SJ.MAX_P, fdt)
    in_my = z.at[tgt].add(jnp.where(fmine, s.f_ships, 0.0))
    in_en = z.at[tgt].add(jnp.where(fen, s.f_ships, 0.0))
    trel = (s.f_arrival - s.step).astype(fdt)
    big = jnp.full(SJ.MAX_P, BIG, fdt)
    t_my = big.at[tgt].min(jnp.where(fmine, trel, BIG))
    t_en = big.at[tgt].min(jnp.where(fen, trel, BIG))
    return in_my, in_en, t_my, t_en


def garrison_projection(s: SJ.EnvState):
    """Do-nothing future per planet over PROJ_H turns with the ENGINE combat
    rule (production -> top1-top2 survivor -> garrison fight -> flip), fed by
    the exact launch-time fleet intents. Player-agnostic — compute ONCE per
    state and share between planet/edge features (orbit_lite's
    PlanetGarrisonStatus, distilled). Returns (owner_traj, ships_traj), each
    (PROJ_H+1, MAX_P), step 0 = now."""
    fdt = s.p_x.dtype
    valid = s.f_active & (s.f_target >= 0)
    tgt = jnp.clip(s.f_target, 0, SJ.MAX_P - 1)
    krel = (s.f_arrival - s.step).astype(jnp.int32)
    inwin = valid & (krel >= 1) & (krel <= PROJ_H)
    kk = jnp.clip(krel, 1, PROJ_H) - 1
    own01 = jnp.clip(s.f_owner, 0, SJ.NUM_AGENTS - 1)
    arr = jnp.zeros((PROJ_H, SJ.MAX_P, SJ.NUM_AGENTS), fdt)
    arr = arr.at[kk, tgt, own01].add(jnp.where(inwin, s.f_ships, 0.0))

    # lax.scan over the PROJ_H combat steps (was a Python-unrolled loop): the
    # recurrence is identical, but scanning compiles the body ONCE instead of
    # baking PROJ_H copies into the graph -> much smaller graph / faster compile.
    # Bit-identical output (same ops, same order).
    def _step(carry, a_k):
        owner, ships = carry
        ships = ships + jnp.where(owner >= 0, s.p_prod, 0.0)
        if SJ.NUM_AGENTS == 2:               # cheap top1/top2 (no sort)
            top = jnp.maximum(a_k[..., 0], a_k[..., 1])
            second = jnp.minimum(a_k[..., 0], a_k[..., 1])
            surv_owner = (a_k[..., 1] > a_k[..., 0]).astype(owner.dtype)
        else:
            top = a_k.max(axis=-1)
            second = jnp.sort(a_k, axis=-1)[..., -2]
            surv_owner = a_k.argmax(axis=-1)
        surv = jnp.where(top == second, 0.0, top - second)
        has = surv > 0.0
        same = owner == surv_owner
        diff = ships - surv
        ships = jnp.where(has, jnp.where(same, ships + surv, jnp.abs(diff)),
                          ships)
        owner = jnp.where(has & ~same & (diff < 0.0), surv_owner, owner)
        return (owner, ships), (owner, ships)

    _, (o_seq, s_seq) = jax.lax.scan(_step, (s.p_owner, s.p_ships), arr)
    o_steps = jnp.concatenate([s.p_owner[None], o_seq], axis=0)
    s_steps = jnp.concatenate([s.p_ships[None], s_seq], axis=0)
    return o_steps, s_steps


def planet_features(s: SJ.EnvState, me, o_traj, s_traj):
    """Returns (feats (MAX_P, PLANET_FEAT_DIM), mask (MAX_P,)). Comets masked.
    o_traj/s_traj: garrison_projection output."""
    fdt = s.p_x.dtype
    pm = s.p_active & NON_COMET
    owner = s.p_owner
    is_mine = pm & (owner == me)
    is_enemy = pm & (owner != me) & (owner != -1)
    is_neutral = pm & (owner == -1)
    x, y = s.p_x, s.p_y

    in_my, in_en, t_my, t_en = _incoming(s, me)
    t_my_f = jnp.where(t_my >= BIG, 1.0, jnp.tanh(t_my / T_NORM))
    t_en_f = jnp.where(t_en >= BIG, 1.0, jnp.tanh(t_en / T_NORM))

    dist_sun = jnp.hypot(x - CENTER, y - CENTER)

    # projection block: does the do-nothing future change this planet's owner
    # relative to ME, when, and how low does its garrison go
    fut = o_traj[1:]                                  # (PROJ_H, MAX_P)
    lose = (owner == me)[None, :] & (fut != me)
    gain = (owner != me)[None, :] & (fut == me)
    chg = lose | gain
    will_lose = lose.any(axis=0)
    will_gain = gain.any(axis=0)
    t_chg = jnp.argmax(chg, axis=0).astype(fdt) + 1.0
    t_chg_f = jnp.where(chg.any(axis=0), jnp.tanh(t_chg / PROJ_T_NORM), 1.0)
    dip = s_traj.min(axis=0)
    at_h = s_traj[-1]

    feats = jnp.stack([
        is_mine.astype(fdt),
        is_enemy.astype(fdt),
        is_neutral.astype(fdt),
        _ships_norm(s.p_ships),
        s.p_prod / 5.0,
        (x - CENTER) / CENTER,
        (y - CENTER) / CENTER,
        s.p_rot.astype(fdt),
        dist_sun / CENTER,
        _ships_norm(in_my),
        _ships_norm(in_en),
        t_my_f,
        t_en_f,
        will_lose.astype(fdt),
        will_gain.astype(fdt),
        t_chg_f,
        _ships_norm(dip),
        _ships_norm(at_h),
    ], axis=1)                                       # (MAX_P, 18)

    g = jnp.broadcast_to(global_features(s, me)[None, :], (SJ.MAX_P, 4))
    feats = jnp.concatenate([feats, g], axis=1)      # (MAX_P, 22)
    return feats * pm[:, None], pm


def fleet_features(s: SJ.EnvState, me):
    """Returns (feats (MAX_F, FLEET_FEAT_DIM), mask (MAX_F,))."""
    fdt = s.p_x.dtype
    fm = s.f_active
    is_mine = fm & (s.f_owner == me)
    is_enemy = fm & (s.f_owner != me)

    has_tgt = fm & (s.f_target >= 0)
    tgt = jnp.clip(s.f_target, 0, SJ.MAX_P - 1)
    trel = (s.f_arrival - s.step).astype(fdt)
    t_imp = jnp.where(has_tgt, jnp.tanh(trel / T_NORM), 1.0)
    tgt_owner = s.p_owner[tgt]
    tgt_mine = has_tgt & (tgt_owner == me)
    tgt_other = has_tgt & (tgt_owner != me)
    will_die = fm & (s.f_target == -2)

    feats = jnp.stack([
        is_mine.astype(fdt),
        is_enemy.astype(fdt),
        _ships_norm(s.f_ships),
        (s.f_x - CENTER) / CENTER,
        (s.f_y - CENTER) / CENTER,
        jnp.cos(s.f_angle),
        jnp.sin(s.f_angle),
        t_imp,
        tgt_mine.astype(fdt),
        tgt_other.astype(fdt),
        will_die.astype(fdt),
    ], axis=1)                                        # (MAX_F, 11)

    g = jnp.broadcast_to(global_features(s, me)[None, :], (SJ.MAX_F, 4))
    feats = jnp.concatenate([feats, g], axis=1)       # (MAX_F, 15)
    return feats * fm[:, None], fm


def edge_features(s: SJ.EnvState, me, o_traj, s_traj):
    """Pair physics for the pointer head. (MAX_P, MAX_P, N_EDGE), row=src i,
    col=tgt j: E1 travel_turns, E2 defenders-at-arrival, E3 affordable,
    E4 sun_blocked. v3: E2/E3 read the do-nothing PROJECTION at the arrival
    turn — in-flight fleets included — instead of ships+prod*t (run-1 agents
    threw whole fleets at planets whose reinforcements were already flying).
    A target projected MINE at arrival costs 0 (reinforcement)."""
    fdt = s.p_x.dtype
    pm = s.p_active & NON_COMET
    x, y, ships, prod, rot = s.p_x, s.p_y, s.p_ships, s.p_prod, s.p_rot
    owned = (s.p_owner != -1).astype(fdt)
    base_a = jnp.arctan2(y - CENTER, x - CENTER)
    orb_r = jnp.hypot(x - CENTER, y - CENTER)

    def pos_at(t):  # t (P,P): future position of target j (cols), per pair
        a = base_a[None, :] + s.ang_vel * t
        px = jnp.where(rot[None, :], CENTER + orb_r[None, :] * jnp.cos(a), x[None, :])
        py = jnp.where(rot[None, :], CENTER + orb_r[None, :] * jnp.sin(a), y[None, :])
        return px, py

    d0 = jnp.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    t1 = jnp.clip(d0 / _speed(ships + 1.0, s.max_speed)[None, :], 0.0, 200.0)
    px1, py1 = pos_at(t1)
    d1 = jnp.hypot(px1 - x[:, None], py1 - y[:, None])
    g1 = ships[None, :] + (owned * prod)[None, :] * t1
    t2 = jnp.clip(d1 / _speed(g1 + 1.0, s.max_speed), 0.0, 200.0)
    px2, py2 = pos_at(t2)

    # defenders at arrival from the projection (clipped to its horizon; the
    # tail beyond PROJ_H extrapolates with production from the horizon state).
    # The 1e-6 keeps ceil() off the knife edge: jnp/np trig round t2 ~1e-16
    # apart, which otherwise flips the arrival bucket (seen on the diagonal).
    k2 = jnp.ceil(t2 - 1e-6).astype(jnp.int32)
    k2c = jnp.clip(k2, 0, PROJ_H)
    cols = jnp.broadcast_to(jnp.arange(SJ.MAX_P)[None, :],
                            (SJ.MAX_P, SJ.MAX_P))
    def_proj = s_traj[k2c, cols]
    own_proj = o_traj[k2c, cols]
    tail = jnp.maximum(t2 - PROJ_H, 0.0)
    def_proj = def_proj + jnp.where(own_proj >= 0, prod[None, :], 0.0) * tail
    defenders = jnp.where(own_proj == me, 0.0, def_proj)

    # sun block: segment from src now -> tgt intercept point
    dx, dy = px2 - x[:, None], py2 - y[:, None]
    l2 = dx * dx + dy * dy
    safe = jnp.where(l2 == 0.0, 1.0, l2)
    tt = jnp.clip(((CENTER - x[:, None]) * dx + (CENTER - y[:, None]) * dy) / safe, 0.0, 1.0)
    sd = jnp.hypot(x[:, None] + tt * dx - CENTER, y[:, None] + tt * dy - CENTER)
    sun_blocked = jnp.where(l2 == 0.0,
                            jnp.hypot(x[:, None] - CENTER, y[:, None] - CENTER) < SUN_RADIUS,
                            sd < SUN_RADIUS)

    E = jnp.stack([
        jnp.tanh(t2 / EDGE_T_NORM),
        jnp.log1p(jnp.maximum(defenders + 1.0, 0.0)) / LOG501,
        (defenders + 1.0 <= ships[:, None]).astype(fdt),
        sun_blocked.astype(fdt),
    ], axis=-1)                                       # (MAX_P, MAX_P, 4)
    # diagonal zeroed: self-targeting is masked in the model, and the i==i
    # cell sits exactly on the ceil() boundary (t2 ~ 0 +/- float noise)
    valid = (pm[:, None] & pm[None, :]) & ~jnp.eye(SJ.MAX_P, dtype=bool)
    return E * valid[:, :, None]


def _extract_one(s, me, o_traj, s_traj):
    pf, pm = planet_features(s, me, o_traj, s_traj)
    ff, fm = fleet_features(s, me)
    edge = edge_features(s, me, o_traj, s_traj)
    return pf, pm, ff, fm, edge


def projection_b(state_b):
    """Batched garrison projection: (o_traj, s_traj) with leading batch dim.
    Seat-INDEPENDENT and state-only — compute ONCE per state, share it
    between both seats' extractions and store it with the rollout so the PPO
    minibatches never recompute it (it is the priciest feature block)."""
    return jax.vmap(garrison_projection)(state_b)


def extract(state_b, me, proj_b=None):
    """Batched: vmap the single-env feature fns over a batch of EnvStates.
    Returns pf, pm, ff, fm, edge with leading batch dim. proj_b: optional
    precomputed projection_b output."""
    if proj_b is None:
        proj_b = projection_b(state_b)
    return jax.vmap(lambda s, o, t: _extract_one(s, me, o, t))(
        state_b, *proj_b)


def extract_pe(state_b, me_b, proj_b=None):
    """Like extract, but with a PER-ENV seat: me_b is (B,) int. Needed for
    seat-randomized training, where the learner's player index differs
    across envs."""
    if proj_b is None:
        proj_b = projection_b(state_b)
    return jax.vmap(_extract_one)(state_b, me_b, *proj_b)
