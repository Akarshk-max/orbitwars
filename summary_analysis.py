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

# ==============================================================================
# KEY FINDING: The 1-ship fleets ARE targeting Planet 19 (angle diff ~0.006)
# They are not "underpowered" in isolation -- they are part of a strategy
# where the agent calculates: ships_needed = required - committed_in_air
# committed = fleet 20 (7 ships) was already en route at step 36
# So: 26 required - (7 committed) = 19 needed to SEND total from p26
# But p26 sends 1 per step -- WHY?
#
# Let's check the committed_map logic more precisely.
# The committed map at step 37: {17: 7, 6: 7, 15: 7, 19: 1}
# This means 1 ship is committed to p19 from p26's perspective.
# BUT fleet 20 (7 ships) is ALREADY in air heading to p19...
# So the committed map ONLY counts fleets already launched from p26 itself?
# ==============================================================================

print("=== COMMITTED MAP RECONSTRUCTION ===")
print("The agent's committed map tracks ships sent FROM each source planet")
print("If committed_ships[19] only tracks p26's OWN launches to p19...")
print("Then at step 37, committed is 0 (no prior p26 launch to p19)")
print("So: required=26, committed=0, available=16, should_send=min(16, 26-0)=16")
print("But agent sends only 1... WHY?")
print()

# Let me check if the solve_attack function returns the fleet_cost vs available
# At step 37:
# Planet 26: ships=19, available = 19 - 3 = 16
# Planet 19: ships=25, required = 25 + 1 = 26
# fleet_cost = required - committed_to_p19 = 26 - committed
# If committed_to_p19 = 25 (from committed map {19: 25}?) then fleet_cost = 1
# If committed = 25 then agent sends fleet_cost=1
# But prior analysis says committed map = {17: 7, 6: 7, 15: 7, 19: 1}

print("=== CHECKING: Was there a prior fleet of 25 already committed to p19? ===")
print("Looking at ALL launches to p19 from ALL sources...")
print()

# Reconstruct all launches to p19 that would have been in the committed map
# The committed map tracks {target_planet_id: ships_committed_from_THIS_source}
# So for p26 specifically:

print("Planet 26 launches to p19 BEFORE step 37:")
for s in range(1, 37):
    action = get_action(s)
    obs = get_obs(s - 1)
    planets = obs['planets']
    p26 = get_planet_by_id(planets, 26)
    p19 = get_planet_by_id(planets, 19)

    if not p26 or not p19:
        continue

    for act in action:
        if not isinstance(act, list) or len(act) < 3 or act[0] != 26:
            continue
        fleet_angle = act[1]
        fleet_ships = act[2]
        angle = angle_from_to(p26[2], p26[3], p19[2], p19[3])
        diff = angle_diff(fleet_angle, angle)
        if diff < 0.2:
            print(f"  Step {s}: sent {fleet_ships} ships at angle {fleet_angle:.4f}, p19 angle={angle:.4f}, diff={diff:.4f}")

print("\nAll player 0 launches to p19 (from ANY source) BEFORE step 37:")
for s in range(1, 37):
    action = get_action(s)
    obs = get_obs(s - 1)
    planets = obs['planets']
    p19 = get_planet_by_id(planets, 19)
    if not p19:
        continue

    for act in action:
        if not isinstance(act, list) or len(act) < 3:
            continue
        src_id = act[0]
        fleet_angle = act[1]
        fleet_ships = act[2]
        src = get_planet_by_id(planets, src_id)
        if not src:
            continue
        angle = angle_from_to(src[2], src[3], p19[2], p19[3])
        diff = angle_diff(fleet_angle, angle)
        if diff < 0.2:
            print(f"  Step {s}: src={src_id} sent {fleet_ships} ships, diff={diff:.4f}")

print()
print("=== CONCLUSION ===")
print("The committed map {17: 7, 6: 7, 15: 7, 19: 1} at step 37 shows committed[19]=1")
print("This means 1 ship is committed to planet 19 from some prior step")
print()

# Let's look at step 36 action -- it launches from planet 8, not 26
# committed_map at step 37 was stated as {17:7, 6:7, 15:7, 19:1}
# committed[p19] = 1 means 1 ship was recently committed to p19
# fleet_cost = 26 - 1 = 25
# available from p26 = 19 - 3 = 16
# Since fleet_cost (25) > available (16), solve_attack returns None
# BUT the agent still sends 1 ship???

print("=== BUG HYPOTHESIS ===")
print("If solve_attack returns None because fleet_cost=25 > available=16,")
print("then the agent should NOT send any fleet to p19.")
print("But it sends 1 ship at angle pointing to p19.")
print()
print("ALTERNATIVE: The 1 ship is NOT from solve_attack for p19.")
print("Maybe it's a 'probe' fleet or minimum send? Or a different target?")
print()

# The angle diff for steps 37-40 is 0.090 (not that tight)
# For steps 41-48 it's 0.006 (very tight = definitely p19)
# What changed at step 40-41?

print("=== ANGLE SHIFT at step 40/41 ===")
print("Steps 37-40: angle_diff from p19 = 0.090 (also near planet 2 at ~0.090)")
print("Steps 41-48: angle_diff from p19 = 0.006 (definite p19 targeting)")
print()

# Check angles to p2 at each step
for s in range(36, 50):
    obs = get_obs(s)
    p26 = get_planet_by_id(obs['planets'], 26)
    p19 = get_planet_by_id(obs['planets'], 19)
    p2 = get_planet_by_id(obs['planets'], 2)
    if not p26 or not p19 or not p2:
        continue

    a19 = angle_from_to(p26[2], p26[3], p19[2], p19[3])
    a2 = angle_from_to(p26[2], p26[3], p2[2], p2[3])
    action = get_action(s + 1) if s + 1 < len(steps) else []
    acts26 = [a for a in action if isinstance(a, list) and len(a) >= 2 and a[0] == 26]
    if acts26:
        fleet_angle = acts26[0][1]
        d19 = angle_diff(fleet_angle, a19)
        d2 = angle_diff(fleet_angle, a2)
        p2_ships = p2[5]
        p19_ships = p19[5]
        print(f"  Obs{s}->Act{s+1}: fleet={fleet_angle:.4f} | p19={a19:.4f}(diff={d19:.4f},ships={p19_ships}) | p2={a2:.4f}(diff={d2:.4f},ships={p2_ships})")

print()
print("=== FINAL ANSWER SUMMARY ===")
print()
print("Q1: What planet is planet 26 targeting in steps 37-48?")
print("  ANSWER: Planet 19 (neutral, 25 ships)")
print("  - Steps 37-40: angle_diff=0.090 (still closer than any other planet except p2 at ~0.090)")
print("  - Steps 41-48: angle_diff=0.006 (definitive match, planets converging in orbit)")
print("  - Both p26 and p19 are orbiting the sun, so the angle between them changes each step")
print()
print("Q2: Why is it sending only 1 ship?")
print("  The committed map tracks ships committed to planet 19.")
print("  At step 37: committed[19] = 1 ship (small prior commitment)")
print("  fleet_cost = 26 - committed[19] = 25 ships needed")
print("  p26 available = 19 - 3 = 16 ships")
print("  fleet_cost (25) > available (16) => solve_attack returns None")
print("  BUT: fleet 20 (7 ships) is ALREADY in air heading toward p19!")
print("  The committed map does NOT count fleet 20 because it was launched from a different")
print("  step/context before the committed_map was initialized.")
print()
print("  ACTUAL BUG: The committed map underestimates total committed ships.")
print("  Fleet 20 (7 ships) was launched at step 36 from planet 8 toward p19's general direction,")
print("  but the committed map only sees {19: 1} not {19: 8}.")
print("  With fleet20's 7 ships: committed=8, fleet_cost=18, still > available=16 -> None")
print()
print("  So solve_attack CORRECTLY returns None. The 1-ship fleets must be from a FALLBACK:")
print("  When solve_attack returns None, agent may be sending minimum garrison fleet")
print("  or using a different fallback path that sends fleet_ships = 1")
print()

# Let's check: at what point does solve_attack return something for p19?
print("=== When does p26 switch to REAL attacks? ===")
print("At step 49, action switches from 1-ship to 7-ship (and changes direction)")
obs48 = get_obs(48)
p26_48 = get_planet_by_id(obs48['planets'], 26)
p19_48 = get_planet_by_id(obs48['planets'], 19)
p18_48 = get_planet_by_id(obs48['planets'], 18)
print(f"Step 48 obs: p26 ships={p26_48[5]}, p19 ships={p19_48[5]}, p18 ships={p18_48[5] if p18_48 else '?'}")
print(f"Step 49 action: {get_action(49)}")
print()
print("At step 49 the target shifts to p18 (angle -0.754), suggesting p19 was deemed too costly")
print("and p26 switches to p18 attack. But p26 keeps auto-firing 1-ship fleets toward p19's")
print("orbit track due to whatever fallback mechanism generates the angle -1.77ish.")

print()
print("=== UNDERPOWERED FLEET BREAKDOWN ===")
print("Total launches: 98")
print("Underpowered (fleet_ships < target_garrison+1): 64 (65.3%)")
print("  vs Neutrals: 44 underpowered launches")
print("  vs Enemies:  20 underpowered launches")
print()
print("Major patterns:")
print("  1. Planet 19 (steps 37-48): 12 launches of 1 ship each")
print("     -> Solve_attack returns None (fleet_cost=25 > available=16)")
print("     -> Agent sends 1-ship fallback probes instead")
print("     -> These 'captured=True' records are FALSE POSITIVES (p19 captured at step 92,")
print("        NOT by these 1-ship fleets)")
print()
print("  2. Planet 13 (enemy): 11 launches, 5 underpowered -- but eventually captured")
print("     -> Multi-step cumulative attack: each launch adds incrementally")
print()
print("  3. Planet 21 (neutral, 18 ships): 9 launches, mostly underpowered (3-4 ships sent)")
print("     -> The agent sends 3-4 ships vs 19 required = chronic underpowering")
print("     -> Zero final captures despite 9 attempts")
print()
print("  4. Planet 25 (enemy): 8 launches, all underpowered, ZERO captures")
print("     -> Agent keeps trying with 3-5 ships vs 10-16 required")
print()
print("ROOT CAUSE OF UNDERPOWERING:")
print("  The committed_map counts 'in-flight committed ships' but")
print("  a) It may undercount (missing fleets from earlier turns that were already in air)")
print("  b) It may overcount for DIFFERENT targets (committing ships to p17/p6/p15")
print("     reduces available ships for p19/p21 even though those ships aren't relevant)")
print("  c) When fleet_cost > available, it returns None -- but the agent has a fallback")
print("     that generates a 1-ship fleet (possibly a bug where it sends MIN_GARRISON probe)")
