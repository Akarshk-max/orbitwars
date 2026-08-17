"""§0/§3 NON-NEGOTIABLE correctness guards for the committed-state PROJECTOR.

The frame-exact engine parity (jax_parity_test_4p.py) validates sim_jax.step's
combat. The PROJECTOR (features.garrison_projection) is a SEPARATE combat
reimplementation used by every downstream feature, so it gets its own guard:

  GUARD 1  grouped multi-attacker resolution (NOT sequential fold)
    (a) two equal rival fleets at one planet  -> garrison & owner UNCHANGED
    (b) 50 vs 48 attackers                     -> survivor 2 then fights garrison
        (b2) same, weak garrison               -> survivor captures
    (c) shuffle fleet order                    -> identical resolved state
  GUARD 2  resolved arrival timing
    (d) a fleet arriving on turn 3 changes nothing before turn 3

Run: python proj_guard_4p.py   (CPU is fine; tiny)
"""
import numpy as np
import jax.numpy as jnp

import sim_jax as SJ
SJ.NUM_AGENTS = 4                 # 4-owner combat path (must precede features import)

import features as FE             # garrison_projection (the projector)

MAX_P, MAX_F = SJ.MAX_P, SJ.MAX_F


def build_state(planets, fleets, step=0):
    """planets: [(slot, owner, ships, prod)]; fleets: [(owner, ships, tgt, arrival)]."""
    p_owner = np.full(MAX_P, -1, np.int32)
    p_ships = np.zeros(MAX_P, np.float32)
    p_prod = np.zeros(MAX_P, np.float32)
    p_active = np.zeros(MAX_P, bool)
    for slot, owner, ships, prod in planets:
        p_owner[slot], p_ships[slot], p_prod[slot], p_active[slot] = owner, ships, prod, True
    f_owner = np.full(MAX_F, -1, np.int32)
    f_ships = np.zeros(MAX_F, np.float32)
    f_active = np.zeros(MAX_F, bool)
    f_target = np.full(MAX_F, -2, np.int32)
    f_arrival = np.zeros(MAX_F, np.int32)
    for i, (owner, ships, tgt, arr) in enumerate(fleets):
        f_owner[i], f_ships[i], f_active[i] = owner, ships, True
        f_target[i], f_arrival[i] = tgt, arr
    z, zf = np.zeros(MAX_P, np.float32), np.zeros(MAX_F, np.float32)
    return SJ.EnvState(
        p_id=jnp.arange(MAX_P, dtype=jnp.int32), p_owner=jnp.asarray(p_owner),
        p_x=jnp.asarray(z), p_y=jnp.asarray(z), p_r=jnp.asarray(z),
        p_ships=jnp.asarray(p_ships), p_prod=jnp.asarray(p_prod),
        p_active=jnp.asarray(p_active), p_orb_r=jnp.asarray(z),
        p_init_a=jnp.asarray(z), p_rot=jnp.zeros(MAX_P, bool),
        f_owner=jnp.asarray(f_owner), f_x=jnp.asarray(zf), f_y=jnp.asarray(zf),
        f_angle=jnp.asarray(zf), f_from=jnp.full(MAX_F, -1, jnp.int32),
        f_ships=jnp.asarray(f_ships), f_active=jnp.asarray(f_active),
        f_target=jnp.asarray(f_target), f_arrival=jnp.asarray(f_arrival),
        step=jnp.asarray(step, jnp.int32), ang_vel=jnp.asarray(0.0375, jnp.float32),
        max_speed=jnp.asarray(6.0, jnp.float32))


def proj_at(state, h, slot):
    o, s = FE.garrison_projection(state)
    return int(o[h, slot]), float(s[h, slot])


def main():
    P = 0          # the contested planet slot
    fails = []

    # (a) two equal rivals cancel -> owner 0 keeps 100
    st = build_state([(P, 0, 100, 0)], [(1, 50, P, 1), (2, 50, P, 1)])
    o, s = proj_at(st, 1, P)
    if not (o == 0 and abs(s - 100) < 1e-4):
        fails.append(f"(a) equal rivals: got owner={o} ships={s}, want 0/100")

    # (b) 50 vs 48 -> survivor 2 fights garrison 100 -> defender holds, 98 left
    st = build_state([(P, 0, 100, 0)], [(1, 50, P, 1), (2, 48, P, 1)])
    o, s = proj_at(st, 1, P)
    if not (o == 0 and abs(s - 98) < 1e-4):
        fails.append(f"(b) 50v48 vs garr100: got owner={o} ships={s}, want 0/98")

    # (b2) same attackers, weak garrison 1 -> survivor 2 captures, 1 ship
    st = build_state([(P, 0, 1, 0)], [(1, 50, P, 1), (2, 48, P, 1)])
    o, s = proj_at(st, 1, P)
    if not (o == 1 and abs(s - 1) < 1e-4):
        fails.append(f"(b2) 50v48 vs garr1: got owner={o} ships={s}, want 1/1")

    # (c) order invariance: shuffle the same three arrivals
    base = [(1, 50, P, 1), (2, 48, P, 1), (3, 30, P, 1)]
    ref = proj_at(build_state([(P, 0, 100, 0)], base), 1, P)
    for perm in ([base[2], base[0], base[1]], [base[1], base[2], base[0]],
                 list(reversed(base))):
        got = proj_at(build_state([(P, 0, 100, 0)], perm), 1, P)
        if got != ref:
            fails.append(f"(c) order-dependence: {perm} -> {got} != {ref}")

    # (d) arrival timing: fleet lands turn 3, garrison only grows by prod before
    st = build_state([(P, 0, 100, 2)], [(1, 500, P, 3)])
    o2, s2 = proj_at(st, 2, P)        # before arrival: 100 + 2*prod
    o3, _ = proj_at(st, 3, P)         # arrival turn: captured by the 500 fleet
    if not (o2 == 0 and abs(s2 - 104) < 1e-4):
        fails.append(f"(d) pre-arrival turn2: got owner={o2} ships={s2}, want 0/104")
    if o3 != 1:
        fails.append(f"(d) arrival turn3: owner={o3}, want 1 (captured)")

    print("PROJECTOR GUARDS (NUM_AGENTS=4)")
    if fails:
        for f in fails:
            print("  FAIL", f)
        print("\nRESULT: FAIL — projector combat is wrong; do NOT build features on it")
    else:
        print("  (a) equal rivals cancel        OK")
        print("  (b) 50v48 -> survivor 2        OK")
        print("  (b2) 50v48 -> capture          OK")
        print("  (c) fleet-order invariance     OK")
        print("  (d) resolved arrival timing    OK")
        print("\nRESULT: PASS — grouped resolution + resolved arrival verified")


if __name__ == "__main__":
    main()
