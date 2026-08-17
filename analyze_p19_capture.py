import json
import math

with open(r'C:\Users\Amogh Shukla\Downloads\orbit_wars\agent_logs\log_28_3.json') as f:
    data = json.load(f)

steps = data['steps']

def get_obs(step_idx):
    return steps[step_idx][0]['observation']

def get_action(step_idx):
    return steps[step_idx][0]['action']

def get_planet_by_id(planets, pid):
    for p in planets:
        if p[0] == pid:
            return p
    return None

def angle_from_to(x1, y1, x2, y2):
    return math.atan2(y2 - y1, x2 - x1)

def angle_diff(a, b):
    diff = abs(a - b)
    return min(diff, 2 * math.pi - diff)

# =============================================================
# When does Planet 19 actually get captured?
# =============================================================
print("=== Planet 19 ownership timeline ===")
prev_owner = None
for s in range(len(steps)):
    obs = get_obs(s)
    p19 = get_planet_by_id(obs['planets'], 19)
    if p19 is None:
        print(f"  Step {s}: Planet 19 NOT FOUND")
        continue
    owner = p19[1]
    ships = p19[5]
    if owner != prev_owner:
        owner_str = {0: "ours", 1: "enemy", -1: "neutral"}.get(owner, str(owner))
        print(f"  Step {s}: owner changed to {owner}({owner_str}), ships={ships}")
        prev_owner = owner

# =============================================================
# Look at the actual fleets in the air headed to P19
# =============================================================
print("\n=== Fleets in air each step (steps 36-60), looking at angle toward P19 ===")
for s in range(36, 61):
    obs = get_obs(s)
    p19 = get_planet_by_id(obs['planets'], 19)
    if p19 is None:
        continue
    fleets = obs.get('fleets', [])

    p19_fleets = []
    for f in fleets:
        if f[1] != 0:  # only our fleets
            continue
        # angle from fleet to p19
        a = angle_from_to(f[2], f[3], p19[2], p19[3])
        diff = angle_diff(a, f[4])
        if diff < 0.3:
            p19_fleets.append((f[0], f[6], diff, f[2], f[3]))

    total_our_toward_p19 = sum(x[1] for x in p19_fleets)
    p19_ships = p19[5]
    p19_owner = {0: "ours", 1: "enemy", -1: "neutral"}.get(p19[1], str(p19[1]))

    if p19_fleets or p19[1] == 0:
        print(f"  Step {s}: P19 owner={p19_owner} ships={p19_ships} | "
              f"our fleets toward it: {len(p19_fleets)} total_ships={total_our_toward_p19}")
        for fid, fships, fdiff, fx, fy in p19_fleets:
            print(f"    Fleet {fid}: ships={fships} at ({fx:.1f},{fy:.1f}) angle_diff={fdiff:.4f}")

# =============================================================
# Check what the angle from p26 is CHANGING to -- is p26 itself moving?
# =============================================================
print("\n=== Planet 26 position over time ===")
prev_pos = None
for s in range(30, 60):
    obs = get_obs(s)
    p26 = get_planet_by_id(obs['planets'], 26)
    if p26:
        pos = (round(p26[2], 3), round(p26[3], 3))
        if pos != prev_pos:
            print(f"  Step {s}: p26 pos=({p26[2]:.3f},{p26[3]:.3f}) ships={p26[5]}")
            prev_pos = pos

# =============================================================
# The angle from p26 is CHANGING every step - so p26 must be orbiting!
# Let's see where the fleet angle actually points each step
# It's always ~0.006 diff from p19 in steps 41-48 -- so IS targeting p19
# =============================================================
print("\n=== Fleet angle analysis: is p26 computing angle to a MOVING p19? ===")
print("(Both planets orbit the sun, so angle between them changes)")
for s in range(36, 50):
    obs = get_obs(s)
    p26 = get_planet_by_id(obs['planets'], 26)
    p19 = get_planet_by_id(obs['planets'], 19)
    if p26 and p19:
        angle = angle_from_to(p26[2], p26[3], p19[2], p19[3])
        action = get_action(s + 1) if s + 1 < len(steps) else []
        acts26 = [a for a in action if isinstance(a, list) and len(a) >= 2 and a[0] == 26]
        act_angle = acts26[0][1] if acts26 else "N/A"
        act_ships = acts26[0][2] if acts26 else "N/A"
        if acts26:
            diff = angle_diff(angle, act_angle)
            print(f"  Obs at step {s}: p26=({p26[2]:.2f},{p26[3]:.2f}) p19=({p19[2]:.2f},{p19[3]:.2f}) "
                  f"-> angle_to_p19={angle:.4f} | action[{s+1}] angle={act_angle:.4f} diff={diff:.4f} ships={act_ships}")

# =============================================================
# Key question: why send only 1 ship?
# Check what the committed_ships map looks like
# How many ships does p26 think are committed to p19 each step?
# =============================================================
print("\n=== Why 1 ship? What committed ships are already en route to p19? ===")
print("Tracking all launched ships toward p19 (cumulative):")

cumulative_toward_p19 = 0
p19_garrison = 25

for s in range(37, 55):
    obs = get_obs(s - 1)  # obs that action at step s responds to
    p26 = get_planet_by_id(obs['planets'], 26)
    p19 = get_planet_by_id(obs['planets'], 19)
    fleets = obs.get('fleets', [])

    # Count all our fleets going toward p19
    our_toward_p19 = []
    if p19:
        for f in fleets:
            if f[1] != 0:
                continue
            a = angle_from_to(f[2], f[3], p19[2], p19[3])
            diff = angle_diff(a, f[4])
            if diff < 0.3:
                our_toward_p19.append(f)

    committed_ships = sum(f[6] for f in our_toward_p19)
    action = get_action(s)
    acts26 = [a for a in action if isinstance(a, list) and len(a) >= 2 and a[0] == 26]

    p26_ships = p26[5] if p26 else "?"
    p19_ships = p19[5] if p19 else "?"
    p19_owner = p19[1] if p19 else "?"

    print(f"  Step {s}: p26_ships={p26_ships} p19_ships={p19_ships}(owner={p19_owner}) "
          f"our_fleets_toward_p19={len(our_toward_p19)} committed={committed_ships} "
          f"action={acts26}")

# =============================================================
# Check the "committed map" calculation:
# If agent tracks committed_ships[19] = already_sent, and only sends max(0, required - committed)
# then the 1-ship fleets make sense IF there's already a big fleet committed to p19
# =============================================================
print("\n=== Check step 36 obs - what committed fleet is already heading to p19? ===")
obs36 = get_obs(36)
p26_36 = get_planet_by_id(obs36['planets'], 26)
p19_36 = get_planet_by_id(obs36['planets'], 19)
print(f"p26 ships: {p26_36[5]}")
print(f"p19 ships: {p19_36[5]}")
print(f"p19 required: {p19_36[5] + 1} = {p19_36[5]} + 1")
print(f"p26 available: {p26_36[5] - 3} = {p26_36[5]} - 3 (min_garrison=3)")

print("\nAll fleets in obs at step 36:")
for f in obs36.get('fleets', []):
    owner_str = {0: "ours", 1: "enemy"}.get(f[1], "?")
    print(f"  Fleet {f[0]} owner={owner_str} pos=({f[2]:.1f},{f[3]:.1f}) angle={f[4]:.4f} ships={f[6]}")

# Check which of these are heading toward p19
print(f"\np19 pos: ({p19_36[2]:.2f}, {p19_36[3]:.2f})")
for f in obs36.get('fleets', []):
    if f[1] != 0:
        continue
    a = angle_from_to(f[2], f[3], p19_36[2], p19_36[3])
    diff = angle_diff(a, f[4])
    print(f"  Fleet {f[0]} at ({f[2]:.1f},{f[3]:.1f}) heading {f[4]:.4f}: angle_to_p19={a:.4f} diff={diff:.4f} ships={f[6]}")

# =============================================================
# CRITICAL: What does step 34 show? (When p26 first tries to attack p6 with 7 ships)
# Before the 1-ship fleets start, was there a big committed fleet launched?
# =============================================================
print("\n\n=== What happened before step 37? What big fleet was committed? ===")
print("All player 0 actions from step 30-37:")
for s in range(30, 38):
    action = get_action(s)
    obs = get_obs(s - 1)
    p26 = get_planet_by_id(obs['planets'], 26) if obs else None
    p26_ships = p26[5] if p26 else "?"
    if action:
        print(f"  Step {s}: action={action} (p26_ships_in_obs={p26_ships})")

# =============================================================
# Step 34 action: [26, angle, 7] -- but what's the target?
# =============================================================
print("\n=== Step 34 action target analysis ===")
obs33 = get_obs(33)
p26_33 = get_planet_by_id(obs33['planets'], 26)
action34 = get_action(34)
print(f"Step 34 action: {action34}")
print(f"p26 at obs33: pos=({p26_33[2]:.2f},{p26_33[3]:.2f}) ships={p26_33[5]}")

# Find target angle
for a in action34:
    if isinstance(a, list) and a[0] == 26:
        fleet_angle = a[1]
        fleet_ships = a[2]
        print(f"\nFleet angle={fleet_angle:.4f} ships={fleet_ships}")
        for p in obs33['planets']:
            if p[0] == 26:
                continue
            ang = angle_from_to(p26_33[2], p26_33[3], p[2], p[3])
            diff = angle_diff(fleet_angle, ang)
            if diff < 0.1:
                owner_str = {0: "ours", 1: "enemy", -1: "neutral"}.get(p[1], "?")
                print(f"  Close match: Planet {p[0]} ({owner_str}) ships={p[5]} angle={ang:.4f} diff={diff:.4f}")

print("\n\nDone!")
