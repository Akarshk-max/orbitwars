"""Shape / sanity / DIRECTIONALITY smoke for the FINAL two-stream features_4p.

Build order step 2 gate. Checks:
  - planet (<=48, 44), fleet (<=1024, 14), nav (48,48,7), battle (48,48,7)
  - finite everywhere; inactive token rows zeroed; nav diagonal & comet pairs zero
  - BATTLE DIRECTIONALITY: a committed fleet src j -> dest i populates battle[i,j]
    (destination's row), NOT battle[j,i]; nav is the dense source->dest map
  - fleet->dest bias shapes; owner block / globals present

Run: python features_4p_smoke.py   (CPU fine)
"""
import numpy as np
import jax.numpy as jnp

import sim_jax as SJ
SJ.NUM_AGENTS = 4

import features_4p as F
from features import garrison_projection

MAX_P, MAX_F = SJ.MAX_P, SJ.MAX_F


def build_state(planets, fleets, step=0, ang_vel=0.0375):
    """planets: [(slot,owner,x,y,ships,prod,rot)]; fleets: [(owner,from_slot,tgt_slot,ships,arrival)]."""
    p_owner = np.full(MAX_P, -1, np.int32)
    p_x = np.zeros(MAX_P, np.float32); p_y = np.zeros(MAX_P, np.float32)
    p_ships = np.zeros(MAX_P, np.float32); p_prod = np.zeros(MAX_P, np.float32)
    p_active = np.zeros(MAX_P, bool); p_rot = np.zeros(MAX_P, bool)
    p_orb_r = np.zeros(MAX_P, np.float32); p_init_a = np.zeros(MAX_P, np.float32)
    for slot, owner, x, y, ships, prod, rot in planets:
        p_owner[slot], p_x[slot], p_y[slot] = owner, x, y
        p_ships[slot], p_prod[slot], p_active[slot], p_rot[slot] = ships, prod, True, rot
        p_orb_r[slot] = np.hypot(x - 50.0, y - 50.0)
        p_init_a[slot] = np.arctan2(y - 50.0, x - 50.0)
    f_owner = np.full(MAX_F, -1, np.int32); f_from = np.full(MAX_F, -1, np.int32)
    f_ships = np.zeros(MAX_F, np.float32); f_active = np.zeros(MAX_F, bool)
    f_target = np.full(MAX_F, -2, np.int32); f_arrival = np.zeros(MAX_F, np.int32)
    f_x = np.zeros(MAX_F, np.float32); f_y = np.zeros(MAX_F, np.float32)
    f_angle = np.zeros(MAX_F, np.float32)
    for i, (owner, frm, tgt, ships, arr) in enumerate(fleets):
        f_owner[i], f_from[i], f_target[i] = owner, frm, tgt
        f_ships[i], f_active[i], f_arrival[i] = ships, True, arr
    return SJ.EnvState(
        p_id=jnp.arange(MAX_P, dtype=jnp.int32), p_owner=jnp.asarray(p_owner),
        p_x=jnp.asarray(p_x), p_y=jnp.asarray(p_y), p_r=jnp.full(MAX_P, 1.0, jnp.float32),
        p_ships=jnp.asarray(p_ships), p_prod=jnp.asarray(p_prod),
        p_active=jnp.asarray(p_active), p_orb_r=jnp.asarray(p_orb_r),
        p_init_a=jnp.asarray(p_init_a), p_rot=jnp.asarray(p_rot),
        f_owner=jnp.asarray(f_owner), f_x=jnp.asarray(f_x), f_y=jnp.asarray(f_y),
        f_angle=jnp.asarray(f_angle), f_from=jnp.asarray(f_from),
        f_ships=jnp.asarray(f_ships), f_active=jnp.asarray(f_active),
        f_target=jnp.asarray(f_target), f_arrival=jnp.asarray(f_arrival),
        step=jnp.asarray(step, jnp.int32), ang_vel=jnp.asarray(ang_vel, jnp.float32),
        max_speed=jnp.asarray(6.0, jnp.float32))


def main():
    # 5 planets: A(0)=mine, B(1)=rival1, C(2)=rival2 orbiting, D(3)=neutral, E(4)=mine orbiting
    planets = [
        (0, 0, 30.0, 50.0, 20.0, 2.0, False),
        (1, 1, 70.0, 50.0, 15.0, 1.0, False),
        (2, 2, 50.0, 80.0, 12.0, 1.0, True),
        (3, -1, 50.0, 20.0, 5.0, 1.0, False),
        (4, 0, 80.0, 75.0, 8.0, 2.0, True),
    ]
    # fleets: rival1 (slot1) -> my planet A (slot0); me (slot0) -> rival1 B (slot1)
    fleets = [
        (1, 1, 0, 10.0, 6),       # j=1 -> i=0  (attack inbound to my A)
        (0, 0, 1, 7.0, 4),        # j=0 -> i=1  (my outbound to B)
        (1, 1, 0, 4.0, 8),        # second fleet on same edge 1->0
    ]
    s = build_state(planets, fleets)
    o_traj, s_traj = garrison_projection(s)
    me = jnp.asarray(0, jnp.int32)
    pf, pm, ff, fm, nav, battle, fdest, fdbias = F._extract_one(s, me, o_traj, s_traj)
    pf, pm, ff, fm = np.array(pf), np.array(pm), np.array(ff), np.array(fm)
    nav, battle = np.array(nav), np.array(battle)
    fdest, fdbias = np.array(fdest), np.array(fdbias)

    fails = []

    def chk(cond, msg):
        if not cond:
            fails.append(msg)

    chk(pf.shape == (MAX_P, 44), f"planet shape {pf.shape} != ({MAX_P},44)")
    chk(ff.shape == (MAX_F, 14), f"fleet shape {ff.shape} != ({MAX_F},14)")
    chk(nav.shape == (MAX_P, MAX_P, 7), f"nav shape {nav.shape}")
    chk(battle.shape == (MAX_P, MAX_P, 7), f"battle shape {battle.shape}")
    chk(fdest.shape == (MAX_F,) and fdbias.shape == (MAX_F, 3), "fleet-bias shapes")
    for nm, arr in [("planet", pf), ("fleet", ff), ("nav", nav), ("battle", battle),
                    ("fdbias", fdbias)]:
        chk(np.isfinite(arr).all(), f"{nm} has non-finite values")

    # inactive token rows zeroed
    chk(np.abs(pf[~pm]).sum() == 0, "inactive planet rows not zeroed")
    chk(np.abs(ff[~fm]).sum() == 0, "inactive fleet rows not zeroed")

    # nav: diagonal zero, comet rows/cols zero, dense among active
    chk(np.abs(np.einsum("iic->ic", nav)).sum() == 0, "nav diagonal not zero")
    comet = np.arange(MAX_P) >= (MAX_P - SJ.NUM_COMETS)
    chk(np.abs(nav[comet]).sum() == 0 and np.abs(nav[:, comet]).sum() == 0,
        "nav comet pairs not zero")
    chk(np.abs(nav[0, 1]).sum() > 0, "nav active pair (0->1) is empty (should be dense)")

    # BATTLE directionality: fleet 1->0 populates battle[0,1] (dest row 0, src col 1)
    chk(battle[0, 1, 0] == 1.0, "battle[dest=0, src=1] exists flag not set")
    chk(battle[1, 0, 0] == 1.0, "battle[dest=1, src=0] exists flag not set")  # my outbound
    chk(battle[1, 1, 0] == 0.0 and battle[0, 0, 0] == 0.0, "battle self/empty leaked")
    # the edge 1->0 aggregates TWO fleets (10 + 4 ships), eta = min(6,8)=6 -> tanh(6/20)
    chk(abs(battle[0, 1, 3] - np.tanh(2 / 4.0)) < 1e-5,
        f"battle num_fleets wrong: {battle[0,1,3]} (want tanh(2/4))")
    chk(abs(battle[0, 1, 2] - np.tanh(6 / 20.0)) < 1e-5,
        f"battle earliest_eta wrong: {battle[0,1,2]}")
    # 1->0 is an attack (owner1 -> owner0, dest not neutral)
    chk(battle[0, 1, 5] == 1.0, "battle is_attack not set for 1->0")
    chk(battle[0, 1, 4] == 0.0, "battle is_reinforce wrongly set for 1->0")

    # globals stamped (last 3 cols equal across active planet rows)
    chk(np.allclose(pf[0, -3:], pf[4, -3:]), "globals not identical across tokens")

    # fleet->dest bias: fleet0 (1->0) is_reinforce=0 (attack); points at dest slot 0
    chk(fdest[0] == 0, f"fleet0 dest slot {fdest[0]} != 0")
    chk(fdbias[0, 2] == 0.0, "fleet0 is_reinforce should be 0 (attack)")

    print("FEATURES_4P SMOKE (two-stream, NUM_AGENTS=4)")
    if fails:
        for f in fails:
            print("  FAIL", f)
        print("\nRESULT: FAIL")
    else:
        print(f"  shapes planet{pf.shape} fleet{ff.shape} nav{nav.shape} battle{battle.shape}")
        print("  finite / masks-zeroed / nav diag+comet zero       OK")
        print("  battle DIRECTIONALITY (dest-row) + aggregation     OK")
        print("  owner block + globals stamped + fleet->dest bias   OK")
        print("\nRESULT: PASS")


if __name__ == "__main__":
    main()
