"""
Take a stuck step from log_29_2 and trace exactly why solve_attack returns None
for every (source, target) pair.
"""
import json
import math
import sys
import types
from collections import namedtuple

# Stub the kaggle_environments module so iter_7 can import Planet
Planet = namedtuple("Planet", ["id", "owner", "x", "y", "radius", "ships", "production"])
fake_pkg = types.ModuleType("kaggle_environments")
fake_envs = types.ModuleType("kaggle_environments.envs")
fake_ow = types.ModuleType("kaggle_environments.envs.orbit_wars")
fake_ow_mod = types.ModuleType("kaggle_environments.envs.orbit_wars.orbit_wars")
fake_ow_mod.Planet = Planet
sys.modules["kaggle_environments"] = fake_pkg
sys.modules["kaggle_environments.envs"] = fake_envs
sys.modules["kaggle_environments.envs.orbit_wars"] = fake_ow
sys.modules["kaggle_environments.envs.orbit_wars.orbit_wars"] = fake_ow_mod

sys.path.insert(0, r"C:\Users\Amogh Shukla\Downloads\orbit_wars")
import iter_8 as iter_7  # use new agent under same alias

LOG = r"C:\Users\Amogh Shukla\Downloads\orbit_wars\agent_logs\log_29_2.json"
ME = 1
STEP_IDX = 120  # 5 planets, 261 idle ships, 0 launches

with open(LOG, "r") as f:
    data = json.load(f)

# Reset persistent state — we want a clean read for THIS step
iter_7._UNDER_ATTACK = {}

# Pull the observation from my slot
step = data["steps"][STEP_IDX]
obs_raw = None
for slot in step:
    o = slot.get("observation", {})
    if "planets" in o:
        obs_raw = o
        break

obs = {
    "player": ME,
    "planets": obs_raw["planets"],
    "fleets": obs_raw["fleets"],
    "angular_velocity": obs_raw.get("angular_velocity", 0.03),
    "initial_planets": obs_raw.get("initial_planets", []),
    "comet_planet_ids": obs_raw.get("comet_planet_ids", []),
}

ang_vel = obs["angular_velocity"]
initial_planets = obs["initial_planets"]
planets = [Planet(*p) for p in obs["planets"]]
turn_offset = iter_7.derive_turn_offset(planets, ang_vel, initial_planets)

my_planets = [p for p in planets if p.owner == ME]
enemies = [p for p in planets if p.owner not in (ME, -1)]
neutrals = [p for p in planets if p.owner == -1]

print(f"Step {STEP_IDX}: turn_offset={turn_offset}")
print(f"My planets:    {len(my_planets)}  -> {[(p.id, p.ships) for p in my_planets]}")
print(f"Enemy planets: {len(enemies)}    -> {[(p.id, p.ships) for p in enemies]}")
print(f"Neutrals:      {len(neutrals)}   -> {[(p.id, p.ships) for p in neutrals]}")
print()

# Patch solve_attack to log every gate
orig_compute = iter_7.compute_intercept_fp
orig_verify = iter_7.verify_hit

verify_calls = []

def trace_verify(sx, sy, heading, n_ships, target, av, orb_r, init_a, t_off, arr):
    res = orig_verify(sx, sy, heading, n_ships, target, av, orb_r, init_a, t_off, arr)
    verify_calls.append((target.id, n_ships, arr, res))
    return res

iter_7.verify_hit = trace_verify

# Now manually iterate (src, tgt) and call solve_attack, but log what compute_intercept_fp
# returns and what solve_attack does at each gate.

def trace_solve_attack(source, target, ang_vel, initial_planets, turn_offset, available):
    if iter_7.is_static(target):
        orb_r, init_a = 0.0, 0.0
    else:
        orb_r, init_a = iter_7.get_orbit_params(target, initial_planets)
    sx, sy = source.x, source.y
    candidates = orig_compute(sx, sy, target, ang_vel, orb_r, init_a, turn_offset)

    cap = min(available, iter_7.MAX_FLEET_SIZE)

    if not candidates:
        return None, "no_candidates", []

    reasons = []
    for j, fleet_cost, angle, tx, ty in candidates:
        if fleet_cost > cap:
            reasons.append(("too_expensive", j, fleet_cost, cap))
            continue
        if iter_7.sun_blocks(sx, sy, tx, ty):
            reasons.append(("sun_center", j, fleet_cost))
            continue
        spawn_x = sx + (source.radius + iter_7.SPAWN_EPS) * math.cos(angle)
        spawn_y = sy + (source.radius + iter_7.SPAWN_EPS) * math.sin(angle)
        true_angle = math.atan2(ty - spawn_y, tx - spawn_x)
        if iter_7.sun_blocks(spawn_x, spawn_y, tx, ty):
            reasons.append(("sun_spawn", j, fleet_cost))
            continue
        if not iter_7.is_static(target):
            hit = orig_verify(
                spawn_x, spawn_y, true_angle, fleet_cost,
                target, ang_vel, orb_r, init_a, turn_offset, j,
            )
            if not hit:
                reasons.append(("verify_fail", j, fleet_cost))
                continue
        return (true_angle, fleet_cost, j), "ok", reasons
    return None, "all_failed", reasons


sources = sorted(my_planets, key=lambda p: -p.production)

for src in sources:
    targets = neutrals + enemies
    available = src.ships - iter_7.MIN_GARRISON
    print(f"=== SRC {src.id}: ships={src.ships} prod={src.production} static={iter_7.is_static(src)} avail={available} ===")
    print(f"  targets considered: {[t.id for t in targets]}")
    if available < 1:
        print("  no ships available, skip")
        continue

    feasible_count = 0
    for tgt in targets:
        result, status, reasons = trace_solve_attack(
            src, tgt, ang_vel, initial_planets, turn_offset, available
        )
        if result is not None:
            print(f"  TGT {tgt.id} static={iter_7.is_static(tgt)} ships={tgt.ships} owner={tgt.owner}: OK j={result[2]} ships={result[1]}")
            feasible_count += 1
        else:
            # Summarize reasons
            cnt = {}
            for r in reasons:
                cnt[r[0]] = cnt.get(r[0], 0) + 1
            n_cand = len(reasons) if reasons else 0
            print(f"  TGT {tgt.id} static={iter_7.is_static(tgt)} ships={tgt.ships} owner={tgt.owner}: FAIL ({status}) candidates={n_cand} reasons={cnt}")
    print(f"  Feasible targets for src {src.id}: {feasible_count}")
    print()
