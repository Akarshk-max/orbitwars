"""JAX vectorized Orbit Wars dynamics — WITH COMETS.

Pure-functional, fully vectorized; jittable and vmappable across thousands of
games. Logic mirrors sim_numpy.py (the validated oracle).

Comets: their paths are seed-derived, so we DON'T generate them in JAX. The map
bank pre-bakes a per-step comet SCHEDULE (spawn/move/expire + positions) into
fixed arrays; the sim plays it into the last 4 planet slots (one comet group is
ever live at a time, so 4 slots suffice). The schedule is indexed by the env's
own step counter, so it works under vmap with per-env maps.
"""
from typing import NamedTuple
import math
import jax
import jax.numpy as jnp

CENTER = 50.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
BOARD_SIZE = 100.0
COMET_RADIUS = 1.0
COMET_PRODUCTION = 1.0
LOG1000 = math.log(1000.0)   # Python float — avoid jnp at import (Kaggle ptxas)

MAX_P = 48
MAX_F = 1024
NUM_AGENTS = 2
NUM_COMETS = 4
_COMET_SLOT_IDS = tuple(range(MAX_P - NUM_COMETS, MAX_P))  # last 4 planet slots
IMPACT_HORIZON = 100  # future ticks scanned when annotating a new fleet's impact


class EnvState(NamedTuple):
    p_id: jnp.ndarray; p_owner: jnp.ndarray; p_x: jnp.ndarray; p_y: jnp.ndarray
    p_r: jnp.ndarray; p_ships: jnp.ndarray; p_prod: jnp.ndarray; p_active: jnp.ndarray
    p_orb_r: jnp.ndarray; p_init_a: jnp.ndarray; p_rot: jnp.ndarray
    f_owner: jnp.ndarray; f_x: jnp.ndarray; f_y: jnp.ndarray; f_angle: jnp.ndarray
    f_from: jnp.ndarray; f_ships: jnp.ndarray; f_active: jnp.ndarray
    # impact intent (annotated at launch, inert to dynamics):
    #   f_target  : planet SLOT this fleet will first hit (-2 = none/dies)
    #   f_arrival : absolute step of that first event (0 if none found)
    f_target: jnp.ndarray; f_arrival: jnp.ndarray
    step: jnp.ndarray; ang_vel: jnp.ndarray; max_speed: jnp.ndarray


class CometSched(NamedTuple):
    # each (T, NUM_COMETS); indexed by the env step counter
    spawn: jnp.ndarray; birth: jnp.ndarray; move: jnp.ndarray
    sx: jnp.ndarray; sy: jnp.ndarray; check: jnp.ndarray; expire: jnp.ndarray


def _seg_point_dist(px, py, vx, vy, wx, wy):
    l2 = (vx - wx) ** 2 + (vy - wy) ** 2
    safe = jnp.where(l2 == 0.0, 1.0, l2)
    t = jnp.clip(((px - vx) * (wx - vx) + (py - vy) * (wy - vy)) / safe, 0.0, 1.0)
    d = jnp.hypot(px - (vx + t * (wx - vx)), py - (vy + t * (wy - vy)))
    return jnp.where(l2 == 0.0, jnp.hypot(px - vx, py - vy), d)


def _set(arr, idx, vals, mask):
    """arr.at[idx] = where(mask, vals, arr[idx])."""
    return arr.at[idx].set(jnp.where(mask, vals, arr[idx]))


def _annotate_impacts(ex, ey, dcos, dsin, spd, alive,
                      px, py, pr, prot, cand, av, step_now, idt):
    """Predict each new fleet's FIRST future event by scanning IMPACT_HORIZON
    ticks with the engine's swept-collision quadratic (planets rotate from
    their CURRENT angle — exact, since rotation is angle-additive).

    ex/ey: fleet end-of-tick positions (NF,). px/py: planet end-of-tick
    positions. cand: candidate-target mask (active non-comet planets).
    step_now: step counter of the state these positions belong to.
    Returns (target slot | -2 if it dies or nothing within horizon,
             arrival absolute step | 0 if no event found).
    Mirrored exactly by features_np._impact_np — keep the two in sync."""
    fdt = ex.dtype
    base_a = jnp.arctan2(py - CENTER, px - CENTER)
    orb_r = jnp.hypot(px - CENTER, py - CENTER)

    def ppos(t):
        a = base_a + av * t
        return (jnp.where(prot, CENTER + orb_r * jnp.cos(a), px),
                jnp.where(prot, CENTER + orb_r * jnp.sin(a), py))

    def body(k, carry):
        found, tgt, kf = carry
        kk = k.astype(fdt)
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
        sq = jnp.sqrt(jnp.maximum(disc, 0.0))
        t1 = (-b - sq) / (2.0 * a)
        t2 = (-b + sq) / (2.0 * a)
        hit_quad = (disc >= 0.0) & (t2 >= 0.0) & (t1 <= 1.0)
        hit = jnp.where(a < 1e-12, c <= 0.0, hit_quad) & cand[None, :]
        hit_any = hit.any(axis=1)
        first = jnp.argmax(hit.astype(jnp.int32), axis=1).astype(idt)
        sun = _seg_point_dist(CENTER, CENTER, fAx, fAy, fBx, fBy) < SUN_RADIUS
        oob = (fBx < 0) | (fBx > BOARD_SIZE) | (fBy < 0) | (fBy > BOARD_SIZE)
        event = alive & ~found & (hit_any | sun | oob)
        tgt = jnp.where(event, jnp.where(hit_any, first, jnp.asarray(-2, idt)), tgt)
        kf = jnp.where(event, k.astype(idt), kf)
        return found | event, tgt, kf

    found, tgt, kf = jax.lax.fori_loop(
        1, IMPACT_HORIZON + 1, body,
        (jnp.zeros_like(alive), jnp.full(ex.shape, -2, idt),
         jnp.zeros(ex.shape, idt)))
    arrival = jnp.where(found, step_now + kf, 0)
    return tgt.astype(idt), arrival.astype(idt)


def step(s: EnvState, act_angle, act_ships, cs: CometSched) -> EnvState:
    fdt = s.p_x.dtype
    idt = s.p_owner.dtype
    T = cs.spawn.shape[0]
    S = jnp.minimum(s.step, T - 1)
    sp = cs.spawn[S]; birth = cs.birth[S]; mv = cs.move[S]
    sx = cs.sx[S]; sy = cs.sy[S]; chk = cs.check[S]; exp = cs.expire[S]
    ci = jnp.asarray(_COMET_SLOT_IDS)

    # ---- 0b. Comet spawn (write into reserved comet slots) ----
    p_active = _set(s.p_active, ci, jnp.ones(NUM_COMETS, bool), sp)
    p_owner = _set(s.p_owner, ci, jnp.full(NUM_COMETS, -1, idt), sp)
    p_ships = _set(s.p_ships, ci, birth.astype(fdt), sp)
    p_x = _set(s.p_x, ci, jnp.full(NUM_COMETS, -99.0, fdt), sp)
    p_y = _set(s.p_y, ci, jnp.full(NUM_COMETS, -99.0, fdt), sp)
    p_r = s.p_r; p_prod = s.p_prod; p_id = s.p_id

    # ---- 1. Launch ----
    can = p_active & (p_owner != -1) & (act_ships > 0) & (p_ships >= act_ships)
    launch_ships = jnp.where(can, act_ships, 0.0).astype(fdt)
    p_ships = p_ships - launch_ships
    nf_x = p_x + jnp.cos(act_angle) * (p_r + 0.1)
    nf_y = p_y + jnp.sin(act_angle) * (p_r + 0.1)

    w_owner = jnp.concatenate([s.f_owner, p_owner])
    w_x = jnp.concatenate([s.f_x, nf_x.astype(fdt)])
    w_y = jnp.concatenate([s.f_y, nf_y.astype(fdt)])
    w_angle = jnp.concatenate([s.f_angle, act_angle.astype(fdt)])
    w_from = jnp.concatenate([s.f_from, p_id])
    w_ships = jnp.concatenate([s.f_ships, launch_ships])
    w_active = jnp.concatenate([s.f_active, can])

    # ---- 2. Production ----
    prod_mask = p_active & (p_owner != -1)
    p_ships = p_ships + jnp.where(prod_mask, p_prod, 0.0).astype(fdt)

    # ---- 3. Planet paths: rotation for planets, schedule for comets ----
    cur_a = s.p_init_a + s.ang_vel * S.astype(fdt)
    rot = p_active & s.p_rot
    p_new_x = jnp.where(rot, CENTER + s.p_orb_r * jnp.cos(cur_a), p_x)
    p_new_y = jnp.where(rot, CENTER + s.p_orb_r * jnp.sin(cur_a), p_y)
    # comet movement: where move -> sched pos; else (expire/inactive) stay put
    cnx = jnp.where(mv, sx.astype(fdt), p_x[ci])
    cny = jnp.where(mv, sy.astype(fdt), p_y[ci])
    p_new_x = p_new_x.at[ci].set(cnx)
    p_new_y = p_new_y.at[ci].set(cny)
    # collision-checkable mask: True for active planets; comets skip on 1st placement
    checkable = p_active.at[ci].set(p_active[ci] & jnp.where(mv, chk, True))

    # ---- 4. Fleet movement + swept collision ----
    speed = 1.0 + (s.max_speed - 1.0) * (jnp.log(jnp.maximum(w_ships, 1.0)) / LOG1000) ** 1.5
    speed = jnp.minimum(speed, s.max_speed)
    newx = w_x + jnp.cos(w_angle) * speed
    newy = w_y + jnp.sin(w_angle) * speed

    Ax, Ay = w_x[:, None], w_y[:, None]
    Bx, By = newx[:, None], newy[:, None]
    P0x, P0y = p_x[None, :], p_y[None, :]
    P1x, P1y = p_new_x[None, :], p_new_y[None, :]
    r = p_r[None, :]
    d0x, d0y = Ax - P0x, Ay - P0y
    dvx = (Bx - Ax) - (P1x - P0x)
    dvy = (By - Ay) - (P1y - P0y)
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    disc = b * b - 4.0 * a * c
    sq = jnp.sqrt(jnp.maximum(disc, 0.0))
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    hit_quad = (disc >= 0.0) & (t2 >= 0.0) & (t1 <= 1.0)
    hit = jnp.where(a < 1e-12, c <= 0.0, hit_quad)
    hit = hit & checkable[None, :] & w_active[:, None]

    collided = jnp.any(hit, axis=1)
    first = jnp.argmax(hit.astype(jnp.int32), axis=1)
    target = jnp.where(collided, first, 0)

    oob = (newx < 0) | (newx > BOARD_SIZE) | (newy < 0) | (newy > BOARD_SIZE)
    sun = _seg_point_dist(CENTER, CENTER, w_x, w_y, newx, newy) < SUN_RADIUS
    removed = collided | (~collided & (oob | sun))
    survive = w_active & (~removed)

    # ---- 4b. Annotate new launches with their predicted first impact ----
    nc_active = p_active.at[ci].set(False)        # comets excluded as targets
    tail = slice(MAX_F, MAX_F + MAX_P)
    tgt_new, arr_new = _annotate_impacts(
        newx[tail], newy[tail], jnp.cos(act_angle).astype(fdt),
        jnp.sin(act_angle).astype(fdt), speed[tail], survive[tail],
        p_new_x, p_new_y, p_r, s.p_rot, nc_active, s.ang_vel, s.step + 1, idt)
    w_target = jnp.concatenate([s.f_target, tgt_new])
    w_arrival = jnp.concatenate([s.f_arrival, arr_new])

    # ---- 7. Combat ----
    cols = []
    for o in range(NUM_AGENTS):
        contrib = (w_ships * ((w_owner == o) & collided)).astype(fdt)
        cols.append(jnp.zeros(MAX_P, fdt).at[target].add(contrib))
    owner_ships = jnp.stack(cols, axis=1)
    top1_owner = jnp.argmax(owner_ships, axis=1)
    sd = jnp.sort(owner_ships, axis=1)[:, ::-1]
    survivor_ships = sd[:, 0] - sd[:, 1]
    apply_mask = survivor_ships > 0
    survivor_owner = jnp.where(apply_mask, top1_owner, -1)

    same = p_owner == survivor_owner
    contested = p_ships - survivor_ships
    captured = (~same) & (contested < 0)
    new_ships = jnp.where(same, p_ships + survivor_ships,
                          jnp.where(captured, -contested, contested))
    new_owner = jnp.where(captured, survivor_owner, p_owner)
    p_ships = jnp.where(apply_mask, new_ships, p_ships).astype(fdt)
    p_owner = jnp.where(apply_mask, new_owner, p_owner)

    # ---- 6. Drop expired comets (after combat) ----
    p_active = p_active.at[ci].set(p_active[ci] & ~exp)
    p_ships = _set(p_ships, ci, jnp.zeros(NUM_COMETS, fdt), exp)
    p_owner = _set(p_owner, ci, jnp.full(NUM_COMETS, -1, idt), exp)

    # ---- compact surviving fleets ----
    order = jnp.argsort(~survive)
    keep = lambda arr: arr[order][:MAX_F]
    f_active_n = survive[order][:MAX_F]

    return s._replace(
        p_id=p_id, p_owner=p_owner, p_x=p_new_x.astype(fdt), p_y=p_new_y.astype(fdt),
        p_r=p_r, p_ships=p_ships, p_prod=p_prod, p_active=p_active,
        f_owner=jnp.where(f_active_n, keep(w_owner), -1),
        f_x=keep(newx).astype(fdt), f_y=keep(newy).astype(fdt),
        f_angle=keep(w_angle).astype(fdt), f_from=keep(w_from),
        f_ships=keep(w_ships).astype(fdt), f_active=f_active_n,
        f_target=jnp.where(f_active_n, keep(w_target), -2),
        f_arrival=jnp.where(f_active_n, keep(w_arrival), 0),
        step=s.step + 1,
    )


# ---- termination / scoring (README: most total ships at step 500 wins;
# early end when <=1 player still has any planet or fleet) ----
def outcome(s: EnvState, episode_steps=500):
    """Returns (done (), scores (NUM_AGENTS,), winner ()): winner -1 = tie.
    score = ships on owned planets (incl. comets) + ships in fleets.

    Generic over NUM_AGENTS (2p and 4p). `winner` is the engine's win rule
    expressed as a single scalar: the unique top scorer when max>0, else -1
    (ties at the top or an all-zero board => -1). This is exactly the old 2p
    behaviour when NUM_AGENTS==2, and the natural extension for 4p. Note the
    engine awards reward +1 to EVERY player tied at the max>0; a scalar winner
    is lossy for that multi-winner case, so a placement/rank reward should read
    `scores` directly rather than this scalar."""
    scores = []
    alive = []
    for o in range(NUM_AGENTS):
        po = s.p_active & (s.p_owner == o)
        fo = s.f_active & (s.f_owner == o)
        scores.append((s.p_ships * po).sum() + (s.f_ships * fo).sum())
        alive.append(po.any() | fo.any())
    scores = jnp.stack(scores)
    n_alive = jnp.stack(alive).sum()
    done = (s.step >= episode_steps) | (n_alive <= 1)
    mx = scores.max()
    n_top = (scores == mx).sum()
    winner = jnp.where((n_top == 1) & (mx > 0), jnp.argmax(scores), -1)
    return done, scores, winner.astype(s.p_owner.dtype)


# ---- builders ----
def init_state(m, ang_vel, max_speed=6.0, fdtype=jnp.float32, idtype=jnp.int32):
    """Build an EnvState from one map's arrays (incl. pre-set comet slots)."""
    z = jnp.zeros(MAX_F, fdtype)
    return EnvState(
        p_id=jnp.asarray(m["p_id"], idtype), p_owner=jnp.asarray(m["p_owner"], idtype),
        p_x=jnp.asarray(m["p_x"], fdtype), p_y=jnp.asarray(m["p_y"], fdtype),
        p_r=jnp.asarray(m["p_r"], fdtype), p_ships=jnp.asarray(m["p_ships"], fdtype),
        p_prod=jnp.asarray(m["p_prod"], fdtype), p_active=jnp.asarray(m["p_active"], bool),
        p_orb_r=jnp.asarray(m["p_orb_r"], fdtype), p_init_a=jnp.asarray(m["p_init_a"], fdtype),
        p_rot=jnp.asarray(m["p_rot"], bool),
        f_owner=jnp.full(MAX_F, -1, idtype), f_x=z, f_y=z, f_angle=z,
        f_from=jnp.full(MAX_F, -1, idtype), f_ships=z, f_active=jnp.zeros(MAX_F, bool),
        f_target=jnp.full(MAX_F, -2, idtype), f_arrival=jnp.zeros(MAX_F, idtype),
        step=jnp.asarray(0, idtype), ang_vel=jnp.asarray(ang_vel, fdtype),
        max_speed=jnp.asarray(max_speed, fdtype),
    )


def make_sched(d, fdtype=jnp.float32):
    """Build a CometSched from baked schedule arrays (dict of (T,NUM_COMETS))."""
    return CometSched(
        spawn=jnp.asarray(d["cs_spawn"], bool), birth=jnp.asarray(d["cs_birth"], fdtype),
        move=jnp.asarray(d["cs_move"], bool), sx=jnp.asarray(d["cs_sx"], fdtype),
        sy=jnp.asarray(d["cs_sy"], fdtype), check=jnp.asarray(d["cs_check"], bool),
        expire=jnp.asarray(d["cs_expire"], bool),
    )


# ---- host-side readout for parity ----
def planets_by_id(s):
    pid = jax.device_get(s.p_id); act = jax.device_get(s.p_active)
    ow = jax.device_get(s.p_owner); x = jax.device_get(s.p_x); y = jax.device_get(s.p_y)
    r = jax.device_get(s.p_r); sh = jax.device_get(s.p_ships); pr = jax.device_get(s.p_prod)
    return {int(pid[i]): (int(ow[i]), float(x[i]), float(y[i]), float(r[i]),
                          int(round(float(sh[i]))), int(round(float(pr[i]))))
            for i in range(len(pid)) if act[i]}


def fleets_content(s):
    act = jax.device_get(s.f_active)
    ow = jax.device_get(s.f_owner); x = jax.device_get(s.f_x); y = jax.device_get(s.f_y)
    an = jax.device_get(s.f_angle); fr = jax.device_get(s.f_from); sh = jax.device_get(s.f_ships)
    return [(int(ow[i]), float(x[i]), float(y[i]), float(an[i]), int(fr[i]),
             int(round(float(sh[i])))) for i in range(len(act)) if act[i]]
