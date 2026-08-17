import json, math

with open("log_29_5.json","r") as f:
    data = json.load(f)

steps = data["steps"]
our_idx = 0
opp_idx = 1

# Planet format: [id, owner, x, y, radius, ships, production]
# Fleet format: check step 1 to see fleet structure

# Look at fleet structure
for si in range(1, 15):
    obs = steps[si][our_idx]["observation"]
    fleets = obs.get("fleets", [])
    if fleets:
        print(f"Step {si} fleets:")
        for fl in fleets:
            print("  Fleet:", fl)
        break

print()

# Understand fleet format
# Let's check a step where we know there were actions
obs_s5 = steps[5][our_idx]["observation"]
print("Step 5 observation fleets:", obs_s5.get("fleets"))
obs_s4 = steps[4][our_idx]["observation"]
print("Step 4 action:", steps[4][our_idx]["action"])
obs_s5_check = steps[5][our_idx]["observation"]
print("Step 5 planets (our):", [p for p in obs_s5_check["planets"] if p[1] == 0])
print()

# Check step 10 for fleets
for si in range(1, 20):
    obs = steps[si][our_idx]["observation"]
    fleets = obs.get("fleets", [])
    if fleets:
        print(f"Step {si} - Number of fleets: {len(fleets)}")
        for fl in fleets:
            print(f"  {fl}")
