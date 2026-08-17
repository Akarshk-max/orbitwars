"""M1: pre-bake a bank of REAL maps on CPU.

Map generation in the engine is rejection sampling with data-dependent loops —
impossible to vectorize in JAX and pointless to try (it runs once per ~500-step
game). Instead we call the engine's OWN generate_planets here, reproduce the
engine's init exactly (same RNG call order), and bake the result into fixed-size
padded numpy arrays. JAX just loads one row at reset — real maps, zero JAX cost.

We mirror interpreter()'s init block precisely:
    init_rng = random.Random(seed)
    angular_velocity = init_rng.uniform(0.025, 0.05)   # 1st RNG draw
    planets = generate_planets(init_rng)               # 2nd
    home_group = init_rng.randint(0, num_groups-1)     # 3rd
So a given seed reproduces the exact map that running the engine with that seed
would produce (verified in __main__ against the oracle).
"""
import random
import numpy as np

from kaggle_environments.envs.orbit_wars.orbit_wars import (
    generate_planets, generate_comet_paths, CENTER, ROTATION_RADIUS_LIMIT,
)

MAX_P = 48  # must match sim_numpy / sim_jax
NUM_COMETS = 4
COMET_SLOTS = list(range(MAX_P - NUM_COMETS, MAX_P))  # last 4 slots reserved
COMET_RADIUS = 1.0
COMET_PRODUCTION = 1
COMET_SPAWN_STEPS = [50, 150, 250, 350, 450]


def make_map(seed, num_agents=2):
    """Reproduce the engine's step-0 map for a seed. Returns (ang_vel, planets)."""
    rng = random.Random(seed)
    ang_vel = rng.uniform(0.025, 0.05)
    planets = generate_planets(rng)
    num_groups = len(planets) // 4
    if num_groups > 0:
        home = rng.randint(0, num_groups - 1)
        base = home * 4
        if num_agents == 2:
            planets[base][1] = 0;     planets[base][5] = 10
            planets[base + 3][1] = 1; planets[base + 3][5] = 10
        elif num_agents == 4:
            for j in range(4):
                planets[base + j][1] = j
                planets[base + j][5] = 10
    return ang_vel, planets


def map_to_arrays(ang_vel, planets, fdtype=np.float32):
    """Convert one map to fixed-size padded per-field arrays (length MAX_P).

    fdtype controls float precision: float32 for the training bank, float64 for
    the x64 parity check (so geometry isn't pre-rounded before JAX sees it)."""
    a = {
        "p_id":     np.full(MAX_P, -1, dtype=np.int32),
        "p_owner":  np.full(MAX_P, -1, dtype=np.int32),
        "p_x":      np.zeros(MAX_P, dtype=fdtype),
        "p_y":      np.zeros(MAX_P, dtype=fdtype),
        "p_r":      np.zeros(MAX_P, dtype=fdtype),
        "p_ships":  np.zeros(MAX_P, dtype=fdtype),
        "p_prod":   np.zeros(MAX_P, dtype=np.int32),
        "p_active": np.zeros(MAX_P, dtype=bool),
        "p_orb_r":  np.zeros(MAX_P, dtype=fdtype),
        "p_init_a": np.zeros(MAX_P, dtype=fdtype),
        "p_rot":    np.zeros(MAX_P, dtype=bool),
    }
    if len(planets) > MAX_P - NUM_COMETS:
        raise RuntimeError("too many planets for reserved comet slots")
    for slot, p in enumerate(planets):
        orb_r = np.hypot(p[2] - CENTER, p[3] - CENTER)
        a["p_id"][slot] = p[0]
        a["p_owner"][slot] = p[1]
        a["p_x"][slot] = p[2]
        a["p_y"][slot] = p[3]
        a["p_r"][slot] = p[4]
        a["p_ships"][slot] = p[5]
        a["p_prod"][slot] = p[6]
        a["p_active"][slot] = True
        a["p_orb_r"][slot] = orb_r
        a["p_init_a"][slot] = np.arctan2(p[3] - CENTER, p[2] - CENTER)
        a["p_rot"][slot] = (orb_r + p[4]) < ROTATION_RADIUS_LIMIT
    # reserve comet slots (inactive; id/radius/prod constant across all groups)
    orig_max = max(p[0] for p in planets)
    for j, slot in enumerate(COMET_SLOTS):
        a["p_id"][slot] = orig_max + 1 + j
        a["p_r"][slot] = COMET_RADIUS
        a["p_prod"][slot] = COMET_PRODUCTION
        # p_active=False, p_rot=False already
    return a


def bake_comets(seed, ang_vel, planets0, comet_speed=4.0, T=500, ncomet=NUM_COMETS,
                fdtype=np.float32):
    """Pre-compute the per-step comet schedule for one map, replicating the
    engine's seed-derived comet spawn exactly. Returns dict of (T, ncomet) arrays.
    fdtype: float32 for the bank, float64 for the x64 parity check."""
    sp = np.zeros((T, ncomet), bool); bi = np.zeros((T, ncomet), fdtype)
    mv = np.zeros((T, ncomet), bool); sx = np.zeros((T, ncomet), fdtype)
    sy = np.zeros((T, ncomet), fdtype); ck = np.zeros((T, ncomet), bool)
    ex = np.zeros((T, ncomet), bool)
    for spawn_step in COMET_SPAWN_STEPS:
        crng = random.Random(f"orbit_wars-comet-{seed}-{spawn_step}")
        paths = generate_comet_paths(planets0, ang_vel, spawn_step, set(),
                                     comet_speed, rng=crng)
        if not paths:
            continue
        comet_ships = min(crng.randint(1, 99), crng.randint(1, 99),
                          crng.randint(1, 99), crng.randint(1, 99))
        plen = len(paths[0])
        S0 = spawn_step - 1                       # sim step counter at spawn
        for c in range(ncomet):
            if 0 <= S0 < T:
                sp[S0, c] = True; bi[S0, c] = comet_ships
            for k in range(plen):
                S = S0 + k
                if S >= T:
                    break
                mv[S, c] = True
                sx[S, c] = paths[c][k][0]; sy[S, c] = paths[c][k][1]
                ck[S, c] = (k > 0)               # first placement: no collision
            Se = S0 + plen
            if 0 <= Se < T:
                ex[Se, c] = True
    return {"cs_spawn": sp, "cs_birth": bi, "cs_move": mv, "cs_sx": sx,
            "cs_sy": sy, "cs_check": ck, "cs_expire": ex}


def build_bank(n_maps, num_agents=2, seed0=100000, out_path="map_bank.npz", T=500):
    """Build a stacked bank of n_maps (planets + comet schedule) and save to npz."""
    rows = {}
    csrows = {}
    ang_vels = []
    for i in range(n_maps):
        seed = seed0 + i
        ang_vel, planets = make_map(seed, num_agents)
        arr = map_to_arrays(ang_vel, planets)
        cs = bake_comets(seed, ang_vel, planets, T=T)
        for k, v in arr.items():
            rows.setdefault(k, []).append(v)
        for k, v in cs.items():
            csrows.setdefault(k, []).append(v)
        ang_vels.append(ang_vel)
    stacked = {k: np.stack(v) for k, v in rows.items()}
    stacked["ang_vel"] = np.array(ang_vels, dtype=np.float32)
    for k, v in csrows.items():
        stacked[k] = np.stack(v)
    np.savez(out_path, **stacked)
    return out_path, stacked


if __name__ == "__main__":
    # 1) verify make_map reproduces the engine exactly (vs the oracle)
    from oracle import record_trace
    print("Verifying baked maps reproduce the real engine...")
    ok = True
    for seed in [7, 42, 123, 999]:
        tr = record_trace(seed=seed, n_steps=1)
        ang_vel, planets = make_map(seed, num_agents=2)
        if abs(ang_vel - tr["ang_vel"]) > 1e-9:
            print(f"  seed {seed}: ANG_VEL mismatch {ang_vel} vs {tr['ang_vel']}"); ok = False; continue
        eng = {p[0]: tuple(p) for p in tr["planets0"]}
        mine = {p[0]: tuple(p) for p in planets}
        if eng != mine:
            print(f"  seed {seed}: PLANET mismatch"); ok = False; continue
        print(f"  seed {seed}: match ({len(planets)} planets, ang_vel={ang_vel:.5f})")
    print("repro:", "OK" if ok else "FAILED")

    # 2) build a small bank
    path, stacked = build_bank(n_maps=64, num_agents=2)
    print(f"\nBuilt bank -> {path}")
    print("fields:", [k for k in stacked])
    print("p_active shape:", stacked["p_active"].shape,
          "| avg planets/map:", round(float(stacked["p_active"].sum(1).mean()), 1))
