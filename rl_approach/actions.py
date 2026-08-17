"""Action translation: model output (target, fraction) -> sim input (angle, ships).

The strategist picks WHAT (target planet + fraction of garrison); this layer
does the HOW: fleet size -> known speed -> fixed-point on arrival time against
the target's projected orbit -> launch angle, with the spawn-point correction
(fleet spawns at p_r + 0.1 outside the planet, so the final angle is recomputed
from the spawn point, not the planet center).

No chicken-and-egg here: the fraction head fixed the ship count FIRST, so
speed is known. The arrival solve is a SCAN, not a naive fixed point: for a
slow fleet chasing a fast orbiter (tangential speed up to orb_r*ang_vel ~ 2.4
vs fleet speed >= 1.0) the fixed point t <- d(t)/speed is not a contraction
and diverges (same wrong-basin family as the devlog's Newton-Raphson don't).
Instead: evaluate reachability over integer turns 1..HORIZON (vectorized),
take the FIRST reachable turn, then bisect to the continuous crossing time
so fleet and planet coincide mid-tick (the engine's swept check interpolates
linearly within a tick, so continuous-time aiming is what actually connects).

SOURCE MASKING LIVES HERE and is correctness-critical: sim_jax.step's launch
guard checks owner != -1 but NOT owner == me, so any nonzero act_ships row on
a planet the player doesn't own would launch the OPPONENT's ships. translate()
zeroes every row not owned by `me`; merge() combines both seats' disjoint rows.

A FIRE decision never silently no-ops (devlog don't): ships = max(1, floor(
fraction * garrison)) whenever the planet has >= 1 ship. Sun-blocked shots are
NOT masked — they fly and die; that's a real consequence the policy learns from.
"""
import jax.numpy as jnp

import sim_jax as SJ

HOLD = SJ.MAX_P
HORIZON = 200      # integer turns scanned for first reachable arrival
N_BISECT = 12
LOG1000 = jnp.log(1000.0)
CENTER = 50.0


def _speed(n, max_speed):
    return jnp.minimum(max_speed, 1.0 + (max_speed - 1.0) *
                       (jnp.log(jnp.maximum(n, 1.0)) / LOG1000) ** 1.5)


def _translate(s: SJ.EnvState, target, frac, me):
    """Continuous-fraction core. target (MAX_P,) int [0,MAX_P] (HOLD=MAX_P);
    frac (MAX_P,) in (0,1]. Returns (act_angle, act_ships) with source masking
    (zero ships on planets `me` doesn't own and on HOLD rows)."""
    fdt = s.p_x.dtype
    mine = s.p_active & (s.p_owner == me)
    fire = mine & (target != HOLD) & (s.p_ships >= 1.0)
    tgt = jnp.clip(target, 0, SJ.MAX_P - 1)

    ships = jnp.maximum(jnp.floor(frac * s.p_ships), 1.0)
    ships = jnp.where(fire, jnp.minimum(ships, s.p_ships), 0.0)

    # arrival solve: first reachable integer turn, then bisect to the
    # continuous crossing time (speed known from ships)
    spd = _speed(ships, s.max_speed)
    sx, sy = s.p_x, s.p_y
    tx0, ty0 = s.p_x[tgt], s.p_y[tgt]
    rot = s.p_rot[tgt]
    base_a = jnp.arctan2(ty0 - CENTER, tx0 - CENTER)
    orb_r = jnp.hypot(tx0 - CENTER, ty0 - CENTER)

    def pos_at(t):  # t: (MAX_P,) or (MAX_P, T)
        a = (base_a[:, None] if t.ndim > 1 else base_a) + s.ang_vel * t
        cx = (orb_r[:, None] if t.ndim > 1 else orb_r)
        rr = (rot[:, None] if t.ndim > 1 else rot)
        x0 = (tx0[:, None] if t.ndim > 1 else tx0)
        y0 = (ty0[:, None] if t.ndim > 1 else ty0)
        return (jnp.where(rr, CENTER + cx * jnp.cos(a), x0),
                jnp.where(rr, CENTER + cx * jnp.sin(a), y0))

    ts = jnp.broadcast_to(jnp.arange(1, HORIZON + 1, dtype=fdt)[None, :],
                          (SJ.MAX_P, HORIZON))

    def solve(ox, oy):
        """Earliest continuous crossing time + aim point, from origin (ox, oy)."""
        def dist_at(t):
            px, py = pos_at(t)
            oxx = ox[:, None] if t.ndim > 1 else ox
            oyy = oy[:, None] if t.ndim > 1 else oy
            return jnp.hypot(px - oxx, py - oyy)

        reach = dist_at(ts) <= spd[:, None] * ts
        t_hi = jnp.where(reach.any(axis=1),
                         jnp.argmax(reach, axis=1).astype(fdt) + 1.0,
                         jnp.full(SJ.MAX_P, float(HORIZON), fdt))
        lo, hi = t_hi - 1.0, t_hi
        for _ in range(N_BISECT):
            mid = 0.5 * (lo + hi)
            ok = spd * mid >= dist_at(mid)
            hi = jnp.where(ok, mid, hi)
            lo = jnp.where(ok, lo, mid)
        px, py = pos_at(hi)
        return px, py

    # pass 1 from planet center -> approximate heading -> spawn point;
    # pass 2 from the spawn point (the fleet's true origin) -> final aim
    tx, ty = solve(sx, sy)
    a0 = jnp.arctan2(ty - sy, tx - sx)
    spx = sx + jnp.cos(a0) * (s.p_r + 0.1)
    spy = sy + jnp.sin(a0) * (s.p_r + 0.1)
    tx, ty = solve(spx, spy)
    angle = jnp.arctan2(ty - spy, tx - spx)
    return jnp.where(fire, angle, 0.0).astype(fdt), ships.astype(fdt)


def translate(s: SJ.EnvState, target, frac_bin, me):
    """Bin wrapper (2p path): frac_bin (MAX_P,) 0..9 -> (bin+1)/10 fraction."""
    frac = (frac_bin + 1).astype(s.p_x.dtype) / 10.0
    return _translate(s, target, frac, me)


def merge_n_cont(s: SJ.EnvState, targets, fracs):
    """Like merge_n but CONTINUOUS fractions (Beta head). targets/fracs:
    (NUM_AGENTS, MAX_P); per-owner source masking keeps rows disjoint."""
    ang = jnp.zeros(SJ.MAX_P, s.p_x.dtype)
    shp = jnp.zeros(SJ.MAX_P, s.p_x.dtype)
    for me in range(SJ.NUM_AGENTS):
        a, n = _translate(s, targets[me], fracs[me], me)
        ang = jnp.where(n > 0, a, ang)
        shp = shp + n
    return ang, shp


def merge(s: SJ.EnvState, t0, f0, t1, f1):
    """Combine both seats' decisions into the sim's single per-planet action
    arrays. Ownership makes the rows disjoint."""
    a0, n0 = translate(s, t0, f0, 0)
    a1, n1 = translate(s, t1, f1, 1)
    return jnp.where(n0 > 0, a0, a1), n0 + n1


def merge_n(s: SJ.EnvState, targets, fracs):
    """Combine NUM_AGENTS owners' decisions into the sim's single per-planet
    action arrays. targets/fracs: (NUM_AGENTS, MAX_P). translate() source-masks
    each owner to its own (disjoint) planets, so the rows never collide: ships
    sum, and angle is taken wherever that owner actually launched."""
    ang = jnp.zeros(SJ.MAX_P, s.p_x.dtype)
    shp = jnp.zeros(SJ.MAX_P, s.p_x.dtype)
    for me in range(SJ.NUM_AGENTS):
        a, n = translate(s, targets[me], fracs[me], me)
        ang = jnp.where(n > 0, a, ang)
        shp = shp + n
    return ang, shp
