import json
import math

with open(r'C:\Users\Amogh Shukla\Downloads\orbit_wars\agent_logs\log_28_3.json') as f:
    data = json.load(f)

steps = data['steps']
print(f"Total steps: {len(steps)}")

# Planet format: [id, owner, x, y, radius, ships, production]
# Fleet format: [fleet_id, owner, x, y, angle, ?, ships]
# steps[N]['action'] responds to steps[N-1]['observation']

def get_obs(step_idx):
    return steps[step_idx][0]['observation']

def get_action(step_idx):
    return steps[step_idx][0]['action']

def angle_from_to(x1, y1, x2, y2):
    return math.atan2(y2 - y1, x2 - x1)

# Print step 36 obs (which step 37 action responds to)
obs36 = get_obs(36)
planets36 = obs36['planets']
fleets36 = obs36.get('fleets', [])

print("\n=== Step 36 observation (step 37 action responds to this) ===")
print("Our planets (owner=0):")
for p in planets36:
    if p[1] == 0:
        print(f"  Planet {p[0]}: pos=({p[2]:.1f},{p[3]:.1f}) ships={p[5]} prod={p[6]}")

print("Neutral planets (owner=-1):")
for p in planets36:
    if p[1] == -1:
        print(f"  Planet {p[0]}: pos=({p[2]:.1f},{p[3]:.1f}) ships={p[5]} prod={p[6]}")

print("Enemy planets (owner=1):")
for p in planets36:
    if p[1] == 1:
        print(f"  Planet {p[0]}: pos=({p[2]:.1f},{p[3]:.1f}) ships={p[5]} prod={p[6]}")

print(f"\nStep 37 action: {get_action(37)}")

# Find planet 26 at step 36
p26 = next((p for p in planets36 if p[0] == 26), None)
if p26:
    print(f"\nPlanet 26 at step 36: pos=({p26[2]:.2f},{p26[3]:.2f}) ships={p26[5]}")

    # Compute angles from planet 26 to all other planets
    print("\nAngles from planet 26 to all other planets:")
    for p in planets36:
        if p[0] != 26:
            angle = angle_from_to(p26[2], p26[3], p[2], p[3])
            owner_str = {0: "ours", 1: "enemy", -1: "neutral"}.get(p[1], "?")
            print(f"  -> Planet {p[0]} ({owner_str}) at ({p[2]:.1f},{p[3]:.1f}) ships={p[5]}: angle={angle:.4f}")

print("\n\nTarget angle is ~-1.77")
print("Which planet is closest in angle to -1.77 from planet 26?")
