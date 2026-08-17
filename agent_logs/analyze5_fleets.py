import json, math

with open("log_29_5.json","r") as f:
    data = json.load(f)

steps = data["steps"]
our_idx = 0
opp_idx = 1

# Planet positions from step 0 (they orbit so positions change, but we use heading angle to infer target)
# For target matching we'll use: at the step the fleet is launched, check heading vs planet angles
# Heading matching: compute angle from fleet position to each planet, pick closest to heading

def angle_diff(a, b):
    """Absolute angular difference in degrees, wrapped to [0, 180]"""
    d = abs(a - b) % 360
    if d > 180:
        d = 360 - d
    return d

# Collect all actions by our player
print("=== ALL OUR ACTIONS ===")
print("Step | Planet | Angle   | Ships")
print("-"*45)
all_our_actions = []
for si in range(len(steps)):
    step_data = steps[si]
    action = step_data[our_idx].get("action", [])
    if action:
        for move in action:
            planet_id, angle, ships = move[0], move[1], move[2]
            print(f"{si:>4} | {planet_id:>6} | {angle:>7.2f} | {ships:>5}")
            all_our_actions.append((si, planet_id, angle, ships))

print()
print("Total our actions:", len(all_our_actions))
print()

# Collect all opponent actions
print("=== ALL OPPONENT ACTIONS ===")
print("Step | Planet | Angle   | Ships")
print("-"*45)
all_opp_actions = []
for si in range(len(steps)):
    step_data = steps[si]
    action = step_data[opp_idx].get("action", [])
    if action:
        for move in action:
            planet_id, angle, ships = move[0], move[1], move[2]
            print(f"{si:>4} | {planet_id:>6} | {angle:>7.2f} | {ships:>5}")
            all_opp_actions.append((si, planet_id, angle, ships))

print()
print("Total opponent actions:", len(all_opp_actions))
