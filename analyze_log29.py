import json
import math
from collections import defaultdict

LOG = r"C:\Users\Amogh Shukla\Downloads\orbit_wars\agent_logs\log_29_2.json"

with open(LOG, "r") as f:
    data = json.load(f)

# Metadata
info = data.get("info", {})
teams = info.get("TeamNames", [])
print("=" * 70)
print("METADATA")
print("=" * 70)
print(f"Teams: {teams}")

cfg = data.get("configuration", {})
print(f"Players: {cfg.get('numPlayers')}, ang_vel: {cfg.get('angular_velocity', 'n/a')}")

steps = data["steps"]
print(f"Total steps: {len(steps)}")

# Find which player slot is "me"
# Try to find by team name
me = 0
for i, t in enumerate(teams):
    if "iter_7" in str(t) or "my" in str(t).lower() or "akarsh" in str(t).lower():
        me = i
        break
print(f"Assuming player slot {me} ({teams[me] if teams else '?'}) = me")

# Final reward
final_step = steps[-1]
rewards = [p.get("reward") for p in final_step]
print(f"Final rewards: {rewards}")

# Each step entry: list of dicts, one per player
# steps[i][j] = {"action": ..., "observation": {...}, "reward": ...}
# Observation typically lives in player 0's slot

def get_obs(step):
    for slot in step:
        obs = slot.get("observation", {})
        if "planets" in obs:
            return obs
    return None

# Step 0 has the initial observation
init_obs = get_obs(steps[0])
if init_obs is None:
    init_obs = get_obs(steps[1])

initial_planets = init_obs.get("initial_planets", [])
ang_vel = init_obs.get("angular_velocity", 0.03)
comet_ids = set(init_obs.get("comet_planet_ids", []))
print(f"Initial planet count: {len(initial_planets)}")
print(f"Comets: {sorted(comet_ids)}")

# Track ownership over time
own_history = []  # list of (step, my_planets, my_ships_planets, my_ships_fleets, enemy_planets, enemy_ships_planets, enemy_ships_fleets)

# Initial planet positions for orbit reconstruction
ip_map = {r[0]: r for r in initial_planets}

SUN = (50.0, 50.0)
SUN_R = 10.0
ORBIT_LIM = 50.0

def is_static_planet(rec):
    """rec = [id, owner, x, y, radius, ships, production]"""
    x, y, r = rec[2], rec[3], rec[4]
    return math.hypot(x - SUN[0], y - SUN[1]) + r >= ORBIT_LIM

# Stats
my_actions_by_step = {}  # step -> list of [src_id, angle, ships]
my_fleets_seen = {}  # fleet_id -> info dict

for step_idx, step in enumerate(steps):
    obs = get_obs(step)
    if obs is None:
        continue
    planets = obs.get("planets", [])
    fleets = obs.get("fleets", [])

    my_planets = [p for p in planets if p[1] == me]
    en_planets = [p for p in planets if p[1] not in (me, -1)]
    nu_planets = [p for p in planets if p[1] == -1]

    my_ship_p = sum(p[5] for p in my_planets)
    en_ship_p = sum(p[5] for p in en_planets)

    my_ship_f = sum(f[6] for f in fleets if f[1] == me)
    en_ship_f = sum(f[6] for f in fleets if f[1] not in (me,))

    own_history.append({
        "step": step_idx,
        "my_p": len(my_planets),
        "en_p": len(en_planets),
        "nu_p": len(nu_planets),
        "my_ship_p": my_ship_p,
        "en_ship_p": en_ship_p,
        "my_ship_f": my_ship_f,
        "en_ship_f": en_ship_f,
        "my_fleet_count": sum(1 for f in fleets if f[1] == me),
        "en_fleet_count": sum(1 for f in fleets if f[1] not in (me,)),
    })

    # Get my action this step (typically in slot[me]["action"])
    if me < len(step):
        a = step[me].get("action")
        if a is not None and isinstance(a, list) and len(a) > 0:
            my_actions_by_step[step_idx] = a

# Print summary trajectory
print()
print("=" * 70)
print("OWNERSHIP TRAJECTORY (every 10 steps)")
print("=" * 70)
print(f"{'step':>4} {'myP':>3} {'enP':>3} {'nuP':>3} {'myShipP':>7} {'enShipP':>7} {'myShipF':>7} {'enShipF':>7} {'myFC':>4} {'enFC':>4}")
for h in own_history[::10]:
    print(f"{h['step']:>4} {h['my_p']:>3} {h['en_p']:>3} {h['nu_p']:>3} {h['my_ship_p']:>7} {h['en_ship_p']:>7} {h['my_ship_f']:>7} {h['en_ship_f']:>7} {h['my_fleet_count']:>4} {h['en_fleet_count']:>4}")

# Print final
h = own_history[-1]
print(f"FINAL: step {h['step']} myP={h['my_p']} enP={h['en_p']} nuP={h['nu_p']} myShipP={h['my_ship_p']} enShipP={h['en_ship_p']}")

# Total actions launched
total_my_launches = sum(len(a) for a in my_actions_by_step.values())
print()
print(f"Total fleet launch actions by me: {total_my_launches}")
print(f"Steps where I launched anything: {len(my_actions_by_step)} / {len(steps)}")

# Action volume by step bins
print()
print("Launches per 50-step window:")
bins = defaultdict(int)
for st, actions in my_actions_by_step.items():
    bins[st // 50] += len(actions)
for b in sorted(bins):
    print(f"  steps {b*50}-{b*50+49}: {bins[b]} launches")

# Enemy launches: actions for non-me players
en_launches_by_step = defaultdict(int)
for step_idx, step in enumerate(steps):
    for j, slot in enumerate(step):
        if j == me:
            continue
        a = slot.get("action")
        if a is not None and isinstance(a, list):
            en_launches_by_step[step_idx] += len(a)
total_en_launches = sum(en_launches_by_step.values())
print()
print(f"Total enemy launches: {total_en_launches}")
print(f"Ratio enemy/me: {total_en_launches / max(1, total_my_launches):.2f}")

en_bins = defaultdict(int)
for st, n in en_launches_by_step.items():
    en_bins[st // 50] += n
print("Enemy launches per 50-step window:")
for b in sorted(en_bins):
    print(f"  steps {b*50}-{b*50+49}: {en_bins[b]} launches")

# Fleet lifecycle tracking
print()
print("=" * 70)
print("FLEET LIFECYCLE")
print("=" * 70)

# Build map fleet_id -> (first_seen, last_seen, ships_at_birth, owner, from_planet, angle, fate, target_planet)
fleet_info = {}
prev_fleet_set = set()
prev_planets_by_id = {}

for step_idx, step in enumerate(steps):
    obs = get_obs(step)
    if obs is None:
        continue
    planets = obs.get("planets", [])
    fleets = obs.get("fleets", [])
    cur_ids = set(f[0] for f in fleets)

    # New fleets
    for f in fleets:
        fid = f[0]
        if fid not in fleet_info:
            fleet_info[fid] = {
                "id": fid,
                "owner": f[1],
                "x0": f[2],
                "y0": f[3],
                "angle": f[4],
                "from_planet": f[5],
                "ships": f[6],
                "first_seen": step_idx,
                "last_seen": step_idx,
                "last_x": f[2],
                "last_y": f[3],
                "fate": None,
                "target": None,
                "captured": None,
            }
        else:
            fleet_info[fid]["last_seen"] = step_idx
            fleet_info[fid]["last_x"] = f[2]
            fleet_info[fid]["last_y"] = f[3]

    # Disappeared fleets — figure out their fate
    disappeared = prev_fleet_set - cur_ids
    for fid in disappeared:
        if fid not in fleet_info or fleet_info[fid]["fate"] is not None:
            continue
        last_x = fleet_info[fid]["last_x"]
        last_y = fleet_info[fid]["last_y"]
        # Check if they hit a planet by comparing ownership changes
        # Find nearest planet on this step
        best = None
        best_d = 1e9
        for p in planets:
            d = math.hypot(p[2] - last_x, p[3] - last_y)
            if d < best_d:
                best_d = d
                best = p
        if best is not None and best_d <= best[4] + 3:
            # Likely hit
            fleet_info[fid]["fate"] = "HIT"
            fleet_info[fid]["target"] = best[0]
            # Determine capture: check if planet ownership changed from prev step
            prev_p = prev_planets_by_id.get(best[0])
            if prev_p is not None:
                if prev_p[1] != best[1] and best[1] == fleet_info[fid]["owner"]:
                    fleet_info[fid]["captured"] = True
                else:
                    fleet_info[fid]["captured"] = False
        else:
            # Out of bounds or sun
            if math.hypot(last_x - SUN[0], last_y - SUN[1]) < SUN_R + 3:
                fleet_info[fid]["fate"] = "SUN"
            elif not (0 <= last_x <= 100 and 0 <= last_y <= 100):
                fleet_info[fid]["fate"] = "OOB"
            else:
                fleet_info[fid]["fate"] = "VANISH"

    prev_fleet_set = cur_ids
    prev_planets_by_id = {p[0]: p for p in planets}

# Mark still-in-flight
for fid, fi in fleet_info.items():
    if fi["fate"] is None:
        fi["fate"] = "IN_FLIGHT"

# Summarize my fleets
my_fleets = [fi for fi in fleet_info.values() if fi["owner"] == me]
en_fleets = [fi for fi in fleet_info.values() if fi["owner"] != me]

print(f"My fleets total: {len(my_fleets)}")
print(f"Enemy fleets total: {len(en_fleets)}")

# Fate breakdown
def fate_breakdown(fleets, label):
    fates = defaultdict(int)
    cap = 0
    hit_no_cap = 0
    ships_launched = 0
    ships_in_captures = 0
    for fi in fleets:
        fates[fi["fate"]] += 1
        ships_launched += fi["ships"]
        if fi["fate"] == "HIT":
            if fi["captured"]:
                cap += 1
                ships_in_captures += fi["ships"]
            else:
                hit_no_cap += 1
    print(f"\n{label} fleet fates:")
    for k, v in sorted(fates.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")
    print(f"  CAPTURED: {cap}, HIT_BUT_NOT_CAPTURED: {hit_no_cap}")
    print(f"  Total ships launched: {ships_launched}")
    print(f"  Ships in capturing fleets: {ships_in_captures}")
    return fates, cap, hit_no_cap, ships_launched

fate_breakdown(my_fleets, "MY")
fate_breakdown(en_fleets, "ENEMY")

# Target distribution: which planets did my fleets aim at (by hit/disappearance)?
print()
print("=" * 70)
print("MY FLEET TARGET BREAKDOWN (HITs only)")
print("=" * 70)
tgt_count = defaultdict(lambda: {"hit": 0, "cap": 0, "ships": 0})
for fi in my_fleets:
    if fi["fate"] == "HIT" and fi["target"] is not None:
        t = fi["target"]
        tgt_count[t]["hit"] += 1
        if fi["captured"]:
            tgt_count[t]["cap"] += 1
        tgt_count[t]["ships"] += fi["ships"]

for tid in sorted(tgt_count, key=lambda x: -tgt_count[x]["hit"]):
    rec = tgt_count[tid]
    print(f"  planet {tid}: {rec['hit']} hits, {rec['cap']} captures, {rec['ships']} ships")

# Wasted ships
print()
print("=" * 70)
print("SHIP ACCOUNTING (MY SIDE)")
print("=" * 70)

total_launched = sum(fi["ships"] for fi in my_fleets)
captured_ships = sum(fi["ships"] for fi in my_fleets if fi["fate"] == "HIT" and fi["captured"])
hit_not_cap_ships = sum(fi["ships"] for fi in my_fleets if fi["fate"] == "HIT" and not fi["captured"])
oob_ships = sum(fi["ships"] for fi in my_fleets if fi["fate"] == "OOB")
sun_ships = sum(fi["ships"] for fi in my_fleets if fi["fate"] == "SUN")
vanish_ships = sum(fi["ships"] for fi in my_fleets if fi["fate"] == "VANISH")
inflight_ships = sum(fi["ships"] for fi in my_fleets if fi["fate"] == "IN_FLIGHT")

print(f"Total launched: {total_launched}")
print(f"  Captured-fleet ships: {captured_ships} ({100*captured_ships/max(1,total_launched):.1f}%)")
print(f"  Hit-but-bounced:      {hit_not_cap_ships} ({100*hit_not_cap_ships/max(1,total_launched):.1f}%)")
print(f"  Out-of-bounds:        {oob_ships}")
print(f"  Sun:                  {sun_ships}")
print(f"  Vanished (unclear):   {vanish_ships}")
print(f"  Still in flight:      {inflight_ships}")

waste = hit_not_cap_ships + oob_ships + sun_ships + vanish_ships
print(f"Waste percentage: {100*waste/max(1,total_launched):.1f}%")

# Compare ship economy
print()
print("=" * 70)
print("PRODUCTION COMPARISON")
print("=" * 70)
# Approximate: take peak planet count to estimate prod
peak_my = max(h["my_p"] for h in own_history)
peak_en = max(h["en_p"] for h in own_history)
end_my = own_history[-1]["my_p"]
end_en = own_history[-1]["en_p"]
print(f"My planets: peak {peak_my}, end {end_my}")
print(f"Enemy planets: peak {peak_en}, end {end_en}")

# Show idle ships at key moments
print()
print("=" * 70)
print("IDLE SHIP ANALYSIS — steps where I had 30+ idle ships on a planet but didn't fire")
print("=" * 70)
idle_count = 0
idle_total_ships = 0
for step_idx, step in enumerate(steps):
    obs = get_obs(step)
    if obs is None:
        continue
    planets = obs.get("planets", [])
    my = [p for p in planets if p[1] == me]
    if not my:
        continue
    big_idle = [p for p in my if p[5] >= 30]
    if not big_idle:
        continue
    n_launches_this_step = len(my_actions_by_step.get(step_idx, []))
    n_planets_with_idle = len(big_idle)
    if n_planets_with_idle > n_launches_this_step:
        idle_count += 1
        idle_total_ships += sum(p[5] for p in big_idle)
print(f"Steps with idle planets that did NOT fire: {idle_count}")

# Find specific idle moments late game
print("\nLate-game idle samples (steps 100-150):")
for step_idx in range(100, min(150, len(steps)), 5):
    if step_idx >= len(steps):
        break
    obs = get_obs(steps[step_idx])
    if obs is None:
        continue
    planets = obs.get("planets", [])
    my = [p for p in planets if p[1] == me]
    if not my:
        continue
    total_ships = sum(p[5] for p in my)
    n_launches = len(my_actions_by_step.get(step_idx, []))
    big = sum(1 for p in my if p[5] >= 30)
    print(f"  step {step_idx}: {len(my)} planets, {total_ships} ships idle, {big} planets with 30+, {n_launches} fleets launched")

# Capture timing
print()
print("=" * 70)
print("CAPTURE TIMING")
print("=" * 70)
cap_my = [fi for fi in my_fleets if fi["fate"] == "HIT" and fi["captured"]]
cap_en = [fi for fi in en_fleets if fi["fate"] == "HIT" and fi["captured"]]
print(f"My captures (HIT+ownership_change): {len(cap_my)}")
print(f"Enemy captures: {len(cap_en)}")

print("\nMy captures over time:")
my_cap_bins = defaultdict(int)
for fi in cap_my:
    my_cap_bins[fi["last_seen"] // 50] += 1
for b in sorted(my_cap_bins):
    print(f"  steps {b*50}-{b*50+49}: {my_cap_bins[b]} captures")

print("\nEnemy captures over time:")
en_cap_bins = defaultdict(int)
for fi in cap_en:
    en_cap_bins[fi["last_seen"] // 50] += 1
for b in sorted(en_cap_bins):
    print(f"  steps {b*50}-{b*50+49}: {en_cap_bins[b]} captures")

# Step when I peaked
peak_step = max(own_history, key=lambda h: h["my_p"])
print()
print(f"Peak planet count: {peak_step['my_p']} at step {peak_step['step']}")
print(f"At peak: my ships on planets={peak_step['my_ship_p']}, in fleets={peak_step['my_ship_f']}")

# Final phase analysis: what was happening in last 30 steps
print()
print("=" * 70)
print("LAST 30 STEPS — both sides")
print("=" * 70)
for h in own_history[-30::3]:
    print(f"  step {h['step']:>3}: myP={h['my_p']:>2} enP={h['en_p']:>2} myShipP={h['my_ship_p']:>4} enShipP={h['en_ship_p']:>4} myShipF={h['my_ship_f']:>3} enShipF={h['en_ship_f']:>3} myFC={h['my_fleet_count']:>3} enFC={h['en_fleet_count']:>3}")
