import json
import math

with open(r'C:\Users\Amogh Shukla\Downloads\orbit_wars\agent_logs\log_28_3.json') as f:
    data = json.load(f)

steps = data['steps']
print(f"Total steps: {len(steps)}\n")

# Planet format: [id, owner, x, y, radius, ships, production]
# Fleet format: [fleet_id, owner, x, y, angle, ?, ships]
# steps[N]['action'] responds to steps[N-1]['observation']

def get_obs(step_idx):
    return steps[step_idx][0]['observation']

def get_action(step_idx):
    return steps[step_idx][0]['action']

def angle_from_to(x1, y1, x2, y2):
    return math.atan2(y2 - y1, x2 - x1)

def angle_diff(a, b):
    """Smallest angular difference between two angles"""
    diff = abs(a - b)
    return min(diff, 2 * math.pi - diff)

def get_planet_by_id(planets, pid):
    for p in planets:
        if p[0] == pid:
            return p
    return None

# =====================================================================
# PART 1: What planet is planet 26 targeting in steps 37-48?
# =====================================================================
print("=" * 70)
print("PART 1: Planet 26 targeting analysis (steps 37-48)")
print("=" * 70)

TARGET_ANGLE = -1.7723093819279752

for step_n in range(37, 49):
    # action at step_n responds to obs at step_n-1
    obs_idx = step_n - 1
    action = get_action(step_n)
    obs = get_obs(obs_idx)
    planets = obs['planets']

    # Find launches from planet 26
    p26_actions = [a for a in action if isinstance(a, list) and len(a) >= 3 and a[0] == 26]
    if not p26_actions:
        continue

    p26 = get_planet_by_id(planets, 26)
    if not p26:
        print(f"Step {step_n}: Planet 26 not found!")
        continue

    print(f"\nStep {step_n}: p26 ships={p26[5]}, action={p26_actions}")

    for act in p26_actions:
        fleet_angle = act[1]
        fleet_ships = act[2]

        # Find closest planet by angle
        best_planet = None
        best_diff = float('inf')
        for p in planets:
            if p[0] == 26:
                continue
            a = angle_from_to(p26[2], p26[3], p[2], p[3])
            diff = angle_diff(fleet_angle, a)
            if diff < best_diff:
                best_diff = diff
                best_planet = p

        # Show top 3 candidates
        candidates = []
        for p in planets:
            if p[0] == 26:
                continue
            a = angle_from_to(p26[2], p26[3], p[2], p[3])
            diff = angle_diff(fleet_angle, a)
            owner_str = {0: "ours", 1: "enemy", -1: "neutral"}.get(p[1], "?")
            candidates.append((diff, p[0], owner_str, p[5], a))
        candidates.sort()

        print(f"  Fleet angle={fleet_angle:.4f} ships={fleet_ships}")
        print(f"  Top 3 angle matches:")
        for diff, pid, owner_str, ships, a in candidates[:3]:
            print(f"    Planet {pid} ({owner_str}) ships={ships} angle={a:.4f} diff={diff:.4f}")

# =====================================================================
# PART 2: All 98 fleet launches analysis
# =====================================================================
print("\n\n" + "=" * 70)
print("PART 2: All player 0 fleet launches analysis")
print("=" * 70)

SUN_X, SUN_Y = 50, 50
MIN_GARRISON = 3

all_launches = []

for step_n in range(1, len(steps)):
    obs_idx = step_n - 1
    action = get_action(step_n)
    obs = get_obs(obs_idx)
    planets = obs['planets']

    if not action:
        continue

    for act in action:
        if not isinstance(act, list) or len(act) < 3:
            continue

        src_id = act[0]
        fleet_angle = act[1]
        fleet_ships = act[2]

        src_planet = get_planet_by_id(planets, src_id)
        if not src_planet:
            continue

        # Find best target planet by angle
        candidates = []
        for p in planets:
            if p[0] == src_id:
                continue
            a = angle_from_to(src_planet[2], src_planet[3], p[2], p[3])
            diff = angle_diff(fleet_angle, a)
            owner_str = {0: "ours", 1: "enemy", -1: "neutral"}.get(p[1], "?")
            candidates.append((diff, p[0], p[1], p[5], p[6], a, p[2], p[3]))
        candidates.sort()

        if not candidates:
            continue

        best = candidates[0]
        target_id = best[1]
        target_owner = best[2]
        target_ships = best[3]
        target_prod = best[4]
        target_angle = best[5]
        target_x, target_y = best[6], best[7]
        angle_match_diff = best[0]

        # Required ships to capture:
        # For neutral: target_ships + 1
        # For enemy: target_ships + 1
        if target_owner in (-1, 1):
            required = target_ships + 1
        else:
            required = 0  # friendly, no requirement

        # Available ships from source at decision time
        available = src_planet[5] - MIN_GARRISON

        is_underpowered = (fleet_ships < required) and (target_owner != 0)

        launch = {
            'step': step_n,
            'src_id': src_id,
            'src_ships': src_planet[5],
            'src_x': src_planet[2],
            'src_y': src_planet[3],
            'fleet_angle': fleet_angle,
            'fleet_ships': fleet_ships,
            'target_id': target_id,
            'target_owner': target_owner,
            'target_ships': target_ships,
            'target_prod': target_prod,
            'target_x': target_x,
            'target_y': target_y,
            'angle_match_diff': angle_match_diff,
            'required': required,
            'available': available,
            'is_underpowered': is_underpowered,
        }
        all_launches.append(launch)

print(f"\nTotal launches found: {len(all_launches)}")

# Check if fleet arrived and captured
# For each launch, find approximate travel time and check if target changed owner to 0
def dist(x1, y1, x2, y2):
    return math.sqrt((x2-x1)**2 + (y2-y1)**2)

FLEET_SPEED = 2.0  # typical speed, may need adjustment

for launch in all_launches:
    d = dist(launch['src_x'], launch['src_y'], launch['target_x'], launch['target_y'])
    travel_steps = int(d / FLEET_SPEED) + 1

    arrival_step = launch['step'] + travel_steps
    check_start = arrival_step
    check_end = min(arrival_step + 20, len(steps) - 1)

    captured = False
    for cs in range(check_start, check_end + 1):
        obs_c = get_obs(cs)
        tp = get_planet_by_id(obs_c['planets'], launch['target_id'])
        if tp and tp[1] == 0:
            captured = True
            break

    launch['travel_steps'] = travel_steps
    launch['arrival_step'] = arrival_step
    launch['captured'] = captured

# Summary
underpowered = [l for l in all_launches if l['is_underpowered']]
powered = [l for l in all_launches if not l['is_underpowered']]

print(f"Underpowered launches: {len(underpowered)} ({100*len(underpowered)/len(all_launches):.1f}%)")
print(f"Adequate launches: {len(powered)} ({100*len(powered)/len(all_launches):.1f}%)")

# Breakdown of underpowered
under_neutrals = [l for l in underpowered if l['target_owner'] == -1]
under_enemies = [l for l in underpowered if l['target_owner'] == 1]
print(f"\nUnderpowered breakdown:")
print(f"  vs Neutrals: {len(under_neutrals)}")
print(f"  vs Enemies:  {len(under_enemies)}")

# Fleet size distribution for underpowered
print("\nUnderpowered fleet sizes (sent vs required):")
for l in sorted(underpowered, key=lambda x: x['step']):
    owner_str = {0: "ours", 1: "enemy", -1: "neutral"}.get(l['target_owner'], "?")
    print(f"  Step {l['step']:3d}: src={l['src_id']} -> Planet {l['target_id']} ({owner_str}) "
          f"sent={l['fleet_ships']} required={l['required']} target_ships={l['target_ships']} "
          f"src_ships={l['src_ships']} angle_diff={l['angle_match_diff']:.3f} captured={l['captured']}")

# =====================================================================
# PART 3: Steps 37-48 detailed analysis
# =====================================================================
print("\n\n" + "=" * 70)
print("PART 3: Steps 37-48 deep dive - what exactly is happening")
print("=" * 70)

p26_launches_37_48 = [l for l in all_launches if l['src_id'] == 26 and 37 <= l['step'] <= 48]
print(f"\nPlanet 26 launches in steps 37-48: {len(p26_launches_37_48)}")
for l in p26_launches_37_48:
    owner_str = {0: "ours", 1: "enemy", -1: "neutral"}.get(l['target_owner'], "?")
    print(f"  Step {l['step']}: sent={l['fleet_ships']} -> Planet {l['target_id']} ({owner_str}) "
          f"ships={l['target_ships']} required={l['required']} "
          f"angle_diff={l['angle_match_diff']:.4f} underpowered={l['is_underpowered']}")

# Show all fleets at step 37-38 (what existing fleets are in the air?)
print("\n\nFleets in air at step 36 (observation for step 37 action):")
obs36 = get_obs(36)
for fl in obs36.get('fleets', []):
    owner_str = {0: "ours", 1: "enemy"}.get(fl[1], "?")
    print(f"  Fleet {fl[0]} owner={fl[1]}({owner_str}) pos=({fl[2]:.1f},{fl[3]:.1f}) angle={fl[4]:.4f} ships={fl[6]}")

# =====================================================================
# PART 4: Committed map analysis - what's the "committed" logic?
# =====================================================================
print("\n\n" + "=" * 70)
print("PART 4: All launches from planet 26 across all steps")
print("=" * 70)

p26_all = [l for l in all_launches if l['src_id'] == 26]
print(f"Total planet 26 launches: {len(p26_all)}")
for l in p26_all:
    owner_str = {0: "ours", 1: "enemy", -1: "neutral"}.get(l['target_owner'], "?")
    print(f"  Step {l['step']:3d}: sent={l['fleet_ships']} -> Planet {l['target_id']} ({owner_str}) "
          f"ships={l['target_ships']} required={l['required']} underpowered={l['is_underpowered']} captured={l['captured']}")

# =====================================================================
# PART 5: Pattern analysis for small 1-ship fleets
# =====================================================================
print("\n\n" + "=" * 70)
print("PART 5: 1-ship fleets - what are they doing?")
print("=" * 70)

single_ship = [l for l in all_launches if l['fleet_ships'] == 1]
print(f"Total 1-ship fleets: {len(single_ship)}")
for l in single_ship:
    owner_str = {0: "ours", 1: "enemy", -1: "neutral"}.get(l['target_owner'], "?")
    print(f"  Step {l['step']:3d}: src={l['src_id']} -> Planet {l['target_id']} ({owner_str}) "
          f"target_ships={l['target_ships']} underpowered={l['is_underpowered']} captured={l['captured']}")

# =====================================================================
# PART 6: Why does the agent send 1-ship fleets to high-garrison planets?
# Check what angles look like and what the "committed_ships" logic might be
# =====================================================================
print("\n\n" + "=" * 70)
print("PART 6: Examine what happens around steps 37-48 in detail")
print("=" * 70)

for step_n in range(35, 50):
    action = get_action(step_n) if step_n < len(steps) else []
    obs = get_obs(step_n - 1) if step_n > 0 else {}
    p26 = get_planet_by_id(obs.get('planets', []), 26) if obs else None
    fleets = obs.get('fleets', []) if obs else []
    our_fleets = [f for f in fleets if f[1] == 0]

    if action or p26:
        ships_str = f"ships={p26[5]}" if p26 else "p26=None"
        print(f"  Step {step_n}: action={action} | p26 {ships_str} | our_fleets_in_air={len(our_fleets)}")

# =====================================================================
# PART 7: Understand the "committed map" - are there repeated fleets to same target?
# =====================================================================
print("\n\n" + "=" * 70)
print("PART 7: How many fleets sent to each planet?")
print("=" * 70)

from collections import Counter, defaultdict
target_counts = Counter(l['target_id'] for l in all_launches)
print("Launches by target planet:")
for pid, count in sorted(target_counts.items(), key=lambda x: -x[1]):
    tgt_owner_launches = [l for l in all_launches if l['target_id'] == pid]
    owners_at_launch = set(l['target_owner'] for l in tgt_owner_launches)
    captured_count = sum(1 for l in tgt_owner_launches if l['captured'])
    print(f"  Planet {pid}: {count} launches, initial_owners={owners_at_launch}, captured={captured_count}")

# =====================================================================
# PART 8: Underpowered fleet - check if the fleet was part of a multi-fleet attack
# i.e. were there other fleets already en route to same target?
# =====================================================================
print("\n\n" + "=" * 70)
print("PART 8: Underpowered fleets - were there companion fleets?")
print("=" * 70)

for l in underpowered[:20]:  # first 20
    obs_idx = l['step'] - 1
    obs = get_obs(obs_idx)
    fleets_in_air = obs.get('fleets', [])
    our_fleets = [f for f in fleets_in_air if f[1] == 0]

    # Fleets heading toward same target?
    owner_str = {0: "ours", 1: "enemy", -1: "neutral"}.get(l['target_owner'], "?")

    # Check angle of each fleet in air vs target angle
    src_planet = get_planet_by_id(obs['planets'], l['src_id'])
    target_planet = get_planet_by_id(obs['planets'], l['target_id'])

    companion_fleets = []
    if target_planet:
        for f in our_fleets:
            # Angle from fleet pos to target
            a = angle_from_to(f[2], f[3], target_planet[2], target_planet[3])
            if angle_diff(a, f[4]) < 0.2:  # fleet heading toward target
                companion_fleets.append(f)

    total_companion_ships = sum(f[6] for f in companion_fleets)

    print(f"  Step {l['step']:3d}: src={l['src_id']} -> P{l['target_id']}({owner_str}) "
          f"sent={l['fleet_ships']} required={l['required']} "
          f"companion_fleets={len(companion_fleets)} companion_ships={total_companion_ships} "
          f"total={l['fleet_ships']+total_companion_ships} captured={l['captured']}")

print("\n\nDone!")
