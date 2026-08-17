import json, math

with open("log_29_6.json","r") as f:
    data = json.load(f)

steps = data["steps"]
# In log_29_6.json: TeamNames = ["Gena", "Akarsh kumar shukla"]
# So our player is index 1
our_idx = 1
opp_idx = 0

team_names = data["info"]["TeamNames"]
print("TeamNames:", team_names)
print("Our player index:", our_idx, "=", team_names[our_idx])
print("Opponent:", opp_idx, "=", team_names[opp_idx])
print("Total steps:", len(steps))
final_rewards = [s["reward"] for s in steps[-1]]
print("Final rewards:", final_rewards)
print(f"Our reward: {final_rewards[our_idx]}, Opp reward: {final_rewards[opp_idx]}")
print()

# Fleet format: [fleet_id, owner, x, y, heading, steps_traveled, ships]
# Planet format: [id, owner, x, y, radius, ships, production]

def angle_diff_rad(a, b):
    d = abs(a - b) % (2*math.pi)
    if d > math.pi:
        d = 2*math.pi - d
    return d

def find_target_planet(fleet_x, fleet_y, heading, planets):
    best_planet = None
    best_score = float('inf')
    for p in planets:
        pid, powner, px, py = p[0], p[1], p[2], p[3]
        dx = px - fleet_x
        dy = py - fleet_y
        dist = math.sqrt(dx*dx + dy*dy)
        if dist < 0.001:
            continue
        angle_to_planet = math.atan2(dy, dx)
        diff = angle_diff_rad(heading, angle_to_planet)
        if diff < best_score:
            best_score = diff
            best_planet = (pid, powner, dist, diff)
    return best_planet

def get_planet_owners(obs):
    return {p[0]: p[1] for p in obs["planets"]}

# Planet ownership over time
def get_all_planet_stats(obs):
    planets = obs["planets"]
    stats = {}
    for owner in [-1, 0, 1]:
        owned = [p for p in planets if p[1] == owner]
        stats[owner] = (len(owned), sum(p[5] for p in owned))
    return stats

print("=== PLANET OWNERSHIP OVER TIME ===")
print("Step | OurPlanets | OurShips | OppPlanets | OppShips | Neutral")
print("-"*65)
key_steps_list = [0, 25, 50, 75, len(steps)-1]
for si in key_steps_list:
    if si >= len(steps): si = len(steps)-1
    obs = steps[si][our_idx]["observation"]
    s_all = get_all_planet_stats(obs)
    step_num = obs.get("step", si)
    print(f"{step_num:>4} | {s_all[our_idx][0]:>10} | {s_all[our_idx][1]:>8} | {s_all[opp_idx][0]:>10} | {s_all[opp_idx][1]:>8} | {s_all[-1][0]:>7}")

print()

# Full planet ownership at every step
print("=== PLANET COUNT PER STEP (all steps) ===")
print("Step | Ours | Opp | Neutral | OurShips | OppShips")
for si in range(len(steps)):
    obs = steps[si][our_idx]["observation"]
    s_all = get_all_planet_stats(obs)
    step_num = obs.get("step", si)
    print(f"{step_num:>4} | {s_all[our_idx][0]:>4} | {s_all[opp_idx][0]:>3} | {s_all[-1][0]:>7} | {s_all[our_idx][1]:>8} | {s_all[opp_idx][1]:>8}")

print()

# Track fleet lifetimes
fleet_history = {}

for si in range(len(steps)):
    obs = steps[si][our_idx]["observation"]
    fleets = obs.get("fleets", [])
    seen_ids = set()
    for fl in fleets:
        fid, fowner, fx, fy, fheading, ftravel, fships = fl
        seen_ids.add(fid)
        if fid not in fleet_history:
            fleet_history[fid] = {
                "birth": si,
                "death": None,
                "owner": fowner,
                "ships": fships,
                "heading": fheading,
                "birth_x": fx,
                "birth_y": fy,
                "last_x": fx,
                "last_y": fy,
                "last_step": si
            }
        else:
            fleet_history[fid]["last_x"] = fx
            fleet_history[fid]["last_y"] = fy
            fleet_history[fid]["last_step"] = si

    if si > 0:
        prev_obs = steps[si-1][our_idx]["observation"]
        prev_fleets = prev_obs.get("fleets", [])
        prev_ids = {fl[0] for fl in prev_fleets}
        died_ids = prev_ids - seen_ids
        for fid in died_ids:
            if fid in fleet_history and fleet_history[fid]["death"] is None:
                fleet_history[fid]["death"] = si

for fid, fdata in fleet_history.items():
    if fdata["death"] is None:
        fdata["death"] = len(steps) - 1

our_fleets = {fid: fdata for fid, fdata in fleet_history.items() if fdata["owner"] == our_idx}
opp_fleets = {fid: fdata for fid, fdata in fleet_history.items() if fdata["owner"] == opp_idx}

print(f"Our total fleets launched: {len(our_fleets)}")
print(f"Opponent total fleets launched: {len(opp_fleets)}")
print()

# Determine fate of each fleet
captures = 0
bounces = 0
misses = 0
in_flight = 0

fleet_log = []

for fid in sorted(our_fleets.keys()):
    fdata = our_fleets[fid]
    birth = fdata["birth"]
    death = fdata["death"]
    ships = fdata["ships"]
    heading = fdata["heading"]
    birth_x = fdata["birth_x"]
    birth_y = fdata["birth_y"]

    birth_obs = steps[birth][our_idx]["observation"]
    planets_at_birth = birth_obs["planets"]
    target_info = find_target_planet(birth_x, birth_y, heading, planets_at_birth)

    target_pid = target_info[0] if target_info else "?"
    target_owner_at_birth = target_info[1] if target_info else "?"
    heading_diff = target_info[3] if target_info else float('inf')

    fate = "?"
    verdict = "?"

    if death == len(steps) - 1 and fdata["last_step"] == len(steps) - 1:
        fate = "IN-FLIGHT"
        verdict = "IN-FLIGHT"
        in_flight += 1
    elif death < len(steps):
        if death > 0:
            prev_obs = steps[death-1][our_idx]["observation"]
            curr_obs = steps[death][our_idx]["observation"]
            prev_owners = get_planet_owners(prev_obs)
            curr_owners = get_planet_owners(curr_obs)

            gained = [pid for pid, owner in curr_owners.items()
                      if owner == our_idx and prev_owners.get(pid, -99) != our_idx]

            if gained and target_pid in gained:
                fate = "CAPTURE"
                verdict = "GOOD"
                captures += 1
            elif gained:
                fate = "CAPTURE?"
                verdict = "GOOD?"
                captures += 1
            else:
                if target_pid != "?" and curr_owners.get(target_pid) == our_idx and prev_owners.get(target_pid) == our_idx:
                    fate = "REINFORCE"
                    verdict = "OK"
                elif target_pid != "?" and curr_owners.get(target_pid) != our_idx:
                    fate = "BOUNCE"
                    verdict = "WASTED"
                    bounces += 1
                else:
                    fate = "MISS/OOB"
                    verdict = "WASTED"
                    misses += 1
        else:
            fate = "?"
            verdict = "?"

    target_owner_str = {-1: "neutral", 0: "Gena", 1: "ours"}.get(target_owner_at_birth, "?")
    fleet_log.append({
        "fid": fid,
        "birth": birth,
        "death": death,
        "ships": ships,
        "heading": heading,
        "target_pid": target_pid,
        "target_owner": target_owner_str,
        "heading_diff_deg": math.degrees(heading_diff) if isinstance(heading_diff, float) else "?",
        "fate": fate,
        "verdict": verdict
    })

print("=== OUR FLEET LOG ===")
print("FID | Birth | Death | Ships | Heading | Target | TargetOwner | Fate       | Verdict")
print("-"*100)
for fl in fleet_log:
    hd = f"{fl['heading']:.2f}"
    hdiff = f"{fl['heading_diff_deg']:.1f}" if isinstance(fl['heading_diff_deg'], float) else "?"
    print(f"{fl['fid']:>4} | {fl['birth']:>5} | {fl['death']:>5} | {fl['ships']:>5} | {hd:>7} | P{fl['target_pid']:>2} ({hdiff:>5} deg) | {fl['target_owner']:>11} | {fl['fate']:<10} | {fl['verdict']}")

print()
print(f"CAPTURES: {captures}")
print(f"BOUNCES: {bounces}")
print(f"MISSES: {misses}")
print(f"IN-FLIGHT: {in_flight}")
print(f"OTHER (reinforce/ok): {len(our_fleets) - captures - bounces - misses - in_flight}")
print()

# All our actions
print("=== ALL OUR ACTIONS ===")
print("Step | Planet | Angle   | Ships")
print("-"*45)
all_our_actions = []
for si in range(len(steps)):
    action = steps[si][our_idx].get("action", [])
    if action:
        for move in action:
            planet_id, angle, ships = move[0], move[1], move[2]
            print(f"{si:>4} | {planet_id:>6} | {angle:>7.2f} | {ships:>5}")
            all_our_actions.append((si, planet_id, angle, ships))

print()
print("Total our actions:", len(all_our_actions))

# All opponent actions
print()
print("=== ALL OPPONENT ACTIONS ===")
print("Step | Planet | Angle   | Ships")
print("-"*45)
all_opp_actions = []
for si in range(len(steps)):
    action = steps[si][opp_idx].get("action", [])
    if action:
        for move in action:
            planet_id, angle, ships = move[0], move[1], move[2]
            print(f"{si:>4} | {planet_id:>6} | {angle:>7.2f} | {ships:>5}")
            all_opp_actions.append((si, planet_id, angle, ships))

print()
print("Total opponent actions:", len(all_opp_actions))
print()

# Idle ship analysis
print("=== IDLE SHIP OPPORTUNITIES ===")
print("Steps where our planets had 15+ total ships but we launched NOTHING:")
print("Step | OurPlanetShips | Details")
print("-"*60)

action_steps = set()
for si in range(len(steps)):
    action = steps[si][our_idx].get("action", [])
    if action:
        action_steps.add(si)

idle_count = 0
for si in range(len(steps)):
    if si in action_steps:
        continue
    obs = steps[si][our_idx]["observation"]
    our_planets = [p for p in obs["planets"] if p[1] == our_idx]
    for p in our_planets:
        if p[5] >= 15:
            details = f"Planet {p[0]}: {p[5]} ships"
            print(f"{si:>4} | {p[5]:>14} | {details}")
            idle_count += 1
            break

print(f"\nTotal idle-ship steps: {idle_count}")
print()

# All planet ownership changes
print("=== ALL PLANET OWNERSHIP CHANGES ===")
print("Step | Planet | From        -> To          | Notes")
print("-"*75)
for si in range(1, len(steps)):
    prev_obs = steps[si-1][our_idx]["observation"]
    curr_obs = steps[si][our_idx]["observation"]
    prev_owners = get_planet_owners(prev_obs)
    curr_owners = get_planet_owners(curr_obs)

    for pid in prev_owners:
        if pid in curr_owners and prev_owners[pid] != curr_owners[pid]:
            prev_name = {-1: "neutral", 0: "Gena", 1: "US"}.get(prev_owners[pid], str(prev_owners[pid]))
            curr_name = {-1: "neutral", 0: "Gena", 1: "US"}.get(curr_owners[pid], str(curr_owners[pid]))
            arriving = [fid for fid, fdata in fleet_history.items()
                        if fdata["death"] == si]
            planet_info = next((p for p in curr_obs["planets"] if p[0] == pid), None)
            ships_after = planet_info[5] if planet_info else "?"
            print(f"{si:>4} | P{pid:>2}    | {prev_name:<11} -> {curr_name:<11} | ships after: {ships_after}, arriving fleets: {arriving}")

print()

# Ship accounting
print("=== SHIP ACCOUNTING ===")
total_our_ships_produced = 0
total_opp_ships_produced = 0
for si in range(len(steps)):
    obs = steps[si][our_idx]["observation"]
    for p in obs["planets"]:
        pid, powner, px, py, pradius, pships, pprod = p
        if powner == our_idx:
            total_our_ships_produced += pprod
        elif powner == opp_idx:
            total_opp_ships_produced += pprod

print(f"Ships produced (sum of production over owned steps):")
print(f"  Our total production: {total_our_ships_produced}")
print(f"  Opp total production: {total_opp_ships_produced}")

our_ships_launched = sum(fdata["ships"] for fdata in our_fleets.values())
opp_ships_launched = sum(fdata["ships"] for fdata in opp_fleets.values())

print(f"Ships launched:")
print(f"  Our ships launched: {our_ships_launched}")
print(f"  Opp ships launched: {opp_ships_launched}")

our_capture_ships = sum(fl["ships"] for fl in fleet_log if fl["verdict"] in ("GOOD", "GOOD?"))
our_wasted_ships = sum(fl["ships"] for fl in fleet_log if fl["verdict"] in ("WASTED", "BOUNCED"))
our_reinforce_ships = sum(fl["ships"] for fl in fleet_log if fl["fate"] == "REINFORCE")

print(f"Ship efficiency:")
print(f"  Productive capture ships: {our_capture_ships}")
print(f"  Wasted ships: {our_wasted_ships}")
print(f"  Reinforce ships: {our_reinforce_ships}")
if our_ships_launched > 0:
    print(f"  Waste %: {100*our_wasted_ships/our_ships_launched:.1f}%")

# Key turning points
print()
print("=== KEY TURNING POINTS ===")
our_counts = []
opp_counts = []
for si in range(len(steps)):
    obs = steps[si][our_idx]["observation"]
    ours = sum(1 for p in obs["planets"] if p[1] == our_idx)
    opps = sum(1 for p in obs["planets"] if p[1] == opp_idx)
    our_counts.append(ours)
    opp_counts.append(opps)

for si in range(len(steps)):
    if opp_counts[si] > our_counts[si] and (si == 0 or opp_counts[si-1] <= our_counts[si-1]):
        print(f"Step {si}: Opponent (Gena) overtook us in planet count ({opp_counts[si]} vs {our_counts[si]})")
    if our_counts[si] > opp_counts[si] and (si == 0 or our_counts[si-1] <= opp_counts[si-1]):
        print(f"Step {si}: We overtook opponent in planet count ({our_counts[si]} vs {opp_counts[si]})")

peak_step = max(range(len(steps)), key=lambda s: our_counts[s])
print(f"Our peak: Step {peak_step} with {our_counts[peak_step]} planets (opp had {opp_counts[peak_step]})")

for si in range(len(steps)):
    if our_counts[si] == 0:
        print(f"Step {si}: We hit 0 planets (eliminated)")
        break

print()
print("=== SUMMARY ===")
print(f"Game length: {len(steps)} steps")
print(f"Our start planets: {our_counts[0]} | Peak: {our_counts[peak_step]} at step {peak_step} | End: {our_counts[-1]}")
print(f"Opp start planets: {opp_counts[0]} | Peak: {max(opp_counts)} at step {opp_counts.index(max(opp_counts))} | End: {opp_counts[-1]}")
print(f"Winner: {'US (Akarsh)' if data['rewards'][our_idx] > 0 else 'OPPONENT (Gena)'}")
print(f"Final rewards: US={data['rewards'][our_idx]}, OPP={data['rewards'][opp_idx]}")
