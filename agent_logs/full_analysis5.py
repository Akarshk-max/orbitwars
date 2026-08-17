import json, math

with open("log_29_5.json","r") as f:
    data = json.load(f)

steps = data["steps"]
our_idx = 0
opp_idx = 1

# Fleet format: [fleet_id, owner, x, y, heading, steps_traveled, ships]
# Planet format: [id, owner, x, y, radius, ships, production]

def angle_diff_rad(a, b):
    """Absolute angular difference in radians, wrapped to [0, pi]"""
    d = abs(a - b) % (2*math.pi)
    if d > math.pi:
        d = 2*math.pi - d
    return d

def find_target_planet(fleet_x, fleet_y, heading, planets):
    """Given fleet position and heading, find the planet most aligned with heading direction"""
    best_planet = None
    best_score = float('inf')
    dx_head = math.cos(heading)
    dy_head = math.sin(heading)
    for p in planets:
        pid, powner, px, py = p[0], p[1], p[2], p[3]
        dx = px - fleet_x
        dy = py - fleet_y
        dist = math.sqrt(dx*dx + dy*dy)
        if dist < 0.001:
            continue
        # angle from fleet to planet
        angle_to_planet = math.atan2(dy, dx)
        diff = angle_diff_rad(heading, angle_to_planet)
        # also weight by distance (nearer planets on similar heading are more likely targets)
        score = diff  # just angle diff for now
        if score < best_score:
            best_score = score
            best_planet = (pid, powner, dist, diff)
    return best_planet

# STEP 1: Track fleet lifetimes
# For each fleet_id, track: birth_step, death_step, owner, ships, heading
fleet_history = {}  # fleet_id -> {birth, death, owner, ships, heading, last_x, last_y}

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

    # Check for deaths: fleets seen in previous step but not this step
    if si > 0:
        prev_obs = steps[si-1][our_idx]["observation"]
        prev_fleets = prev_obs.get("fleets", [])
        prev_ids = {fl[0] for fl in prev_fleets}
        died_ids = prev_ids - seen_ids
        for fid in died_ids:
            if fid in fleet_history and fleet_history[fid]["death"] is None:
                fleet_history[fid]["death"] = si

# Mark remaining fleets as in-flight
for fid, fdata in fleet_history.items():
    if fdata["death"] is None:
        fdata["death"] = len(steps) - 1  # still active

# STEP 2: For each of our fleet deaths, check what happened to planets at that step
print("=== FLEET TRACKING FOR OUR FLEETS ===")
print()

our_fleets = {fid: fdata for fid, fdata in fleet_history.items() if fdata["owner"] == our_idx}
opp_fleets = {fid: fdata for fid, fdata in fleet_history.items() if fdata["owner"] == opp_idx}

print(f"Our total fleets launched: {len(our_fleets)}")
print(f"Opponent total fleets launched: {len(opp_fleets)}")
print()

# For each of our fleet arrivals, determine fate
# When fleet dies at step S, check planet ownership changes between step S-1 and step S
def get_planet_owners(obs):
    return {p[0]: p[1] for p in obs["planets"]}

def get_planet_ships(obs):
    return {p[0]: p[5] for p in obs["planets"]}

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

    # Find target planet based on heading at birth
    birth_obs = steps[birth][our_idx]["observation"]
    planets_at_birth = birth_obs["planets"]
    target_info = find_target_planet(birth_x, birth_y, heading, planets_at_birth)

    target_pid = target_info[0] if target_info else "?"
    target_owner_at_birth = target_info[1] if target_info else "?"
    heading_diff = target_info[3] if target_info else float('inf')

    # Determine fate
    fate = "?"
    verdict = "?"

    # Check if this fleet was still active at end of game
    if death == len(steps) - 1 and fdata["last_step"] == len(steps) - 1:
        fate = "IN-FLIGHT"
        verdict = "IN-FLIGHT"
        in_flight += 1
    elif death < len(steps):
        # Check planet ownership change at death step
        if death > 0:
            prev_obs = steps[death-1][our_idx]["observation"]
            curr_obs = steps[death][our_idx]["observation"]
            prev_owners = get_planet_owners(prev_obs)
            curr_owners = get_planet_owners(curr_obs)

            # Find planets that changed to our ownership
            gained = [pid for pid, owner in curr_owners.items()
                      if owner == our_idx and prev_owners.get(pid, -99) != our_idx]
            # Find planets that stayed not-ours
            stayed_enemy = [pid for pid, owner in curr_owners.items()
                            if owner != our_idx and prev_owners.get(pid, -99) != our_idx
                            and prev_owners.get(pid, -99) == opp_idx]

            if gained and target_pid in gained:
                fate = "CAPTURE"
                verdict = "GOOD"
                captures += 1
            elif gained:
                # Some planet was captured, but maybe not the target
                fate = "CAPTURE?"
                verdict = "GOOD?"
                captures += 1
            else:
                # No capture - was the target already ours?
                if target_pid != "?" and curr_owners.get(target_pid) == our_idx and prev_owners.get(target_pid) == our_idx:
                    # Fleet reinforced own planet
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

    target_owner_str = {-1: "neutral", 0: "ours", 1: "enemy"}.get(target_owner_at_birth, "?")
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

print("Fleet ID | Birth | Death | Ships | Heading | Target | TargetOwner | Fate       | Verdict")
print("-"*100)
for fl in fleet_log:
    hd = f"{fl['heading']:.2f}"
    hdiff = f"{fl['heading_diff_deg']:.1f}" if isinstance(fl['heading_diff_deg'], float) else "?"
    print(f"{fl['fid']:>8} | {fl['birth']:>5} | {fl['death']:>5} | {fl['ships']:>5} | {hd:>7} | P{fl['target_pid']:>2} ({hdiff:>5} deg) | {fl['target_owner']:>11} | {fl['fate']:<10} | {fl['verdict']}")

print()
print(f"CAPTURES: {captures}")
print(f"BOUNCES: {bounces}")
print(f"MISSES: {misses}")
print(f"IN-FLIGHT: {in_flight}")
print(f"OTHER (reinforce/ok): {len(our_fleets) - captures - bounces - misses - in_flight}")
print()

# STEP 3: Idle ship analysis - steps where we had 15+ ships but didn't launch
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
            break  # one per step

print(f"\nTotal idle-ship steps: {idle_count}")
print()

# STEP 4: Planet ownership changes per step - capture events
print("=== ALL PLANET OWNERSHIP CHANGES ===")
print("Step | Planet | From        -> To          | Notes")
print("-"*65)
for si in range(1, len(steps)):
    prev_obs = steps[si-1][our_idx]["observation"]
    curr_obs = steps[si][our_idx]["observation"]
    prev_owners = get_planet_owners(prev_obs)
    curr_owners = get_planet_owners(curr_obs)

    for pid in prev_owners:
        if pid in curr_owners and prev_owners[pid] != curr_owners[pid]:
            prev_name = {-1: "neutral", 0: "US", 1: "OPP"}.get(prev_owners[pid], str(prev_owners[pid]))
            curr_name = {-1: "neutral", 0: "US", 1: "OPP"}.get(curr_owners[pid], str(curr_owners[pid]))
            # Find if any fleet died at this step heading to this planet
            arriving = [fid for fid, fdata in fleet_history.items()
                        if fdata["death"] == si]
            planet_info = next((p for p in curr_obs["planets"] if p[0] == pid), None)
            ships_after = planet_info[5] if planet_info else "?"
            print(f"{si:>4} | P{pid:>2}    | {prev_name:<11} -> {curr_name:<11} | ships after: {ships_after}, arriving fleets: {arriving}")

print()

# STEP 5: Ship accounting
print("=== SHIP ACCOUNTING ===")
print()

# Estimate ships produced
# For each planet, production rate * steps owned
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
print()

our_ships_launched = sum(fdata["ships"] for fdata in our_fleets.values())
opp_ships_launched = sum(fdata["ships"] for fdata in opp_fleets.values())

print(f"Ships launched:")
print(f"  Our ships launched: {our_ships_launched}")
print(f"  Opp ships launched: {opp_ships_launched}")
print()

our_capture_ships = sum(fl["ships"] for fl in fleet_log if fl["verdict"] in ("GOOD", "GOOD?"))
our_wasted_ships = sum(fl["ships"] for fl in fleet_log if fl["verdict"] in ("WASTED", "BOUNCED"))
our_reinforce_ships = sum(fl["ships"] for fl in fleet_log if fl["fate"] == "REINFORCE")

print(f"Ship efficiency (our fleets):")
print(f"  Productive capture ships: {our_capture_ships}")
print(f"  Wasted ships: {our_wasted_ships}")
print(f"  Reinforce ships: {our_reinforce_ships}")
if our_ships_launched > 0:
    print(f"  Waste %: {100*our_wasted_ships/our_ships_launched:.1f}%")
print()

# STEP 6: Specific turning points
print("=== KEY TURNING POINTS ===")
print()
# Planet counts at each step
our_counts = []
opp_counts = []
for si in range(len(steps)):
    obs = steps[si][our_idx]["observation"]
    ours = sum(1 for p in obs["planets"] if p[1] == our_idx)
    opps = sum(1 for p in obs["planets"] if p[1] == opp_idx)
    our_counts.append(ours)
    opp_counts.append(opps)

# Find when opponent overtook us
for si in range(len(steps)):
    if opp_counts[si] > our_counts[si] and (si == 0 or opp_counts[si-1] <= our_counts[si-1]):
        print(f"Step {si}: Opponent overtook us in planet count ({opp_counts[si]} vs {our_counts[si]})")

# Our peak
peak_step = max(range(len(steps)), key=lambda s: our_counts[s])
print(f"Our peak: Step {peak_step} with {our_counts[peak_step]} planets (opp had {opp_counts[peak_step]})")

# When we hit 0 planets
for si in range(len(steps)):
    if our_counts[si] == 0:
        print(f"Step {si}: We hit 0 planets (eliminated)")
        break

print()

# Summary stats
print("=== SUMMARY ===")
print(f"Game length: {len(steps)} steps")
print(f"Our start planets: {our_counts[0]} | Peak: {our_counts[peak_step]} at step {peak_step} | End: {our_counts[-1]}")
print(f"Opp start planets: {opp_counts[0]} | Peak: {max(opp_counts)} at step {opp_counts.index(max(opp_counts))} | End: {opp_counts[-1]}")
print(f"Winner: {'US' if data['rewards'][our_idx] > 0 else 'OPPONENT'}")
print(f"Final rewards: US={data['rewards'][our_idx]}, OPP={data['rewards'][opp_idx]}")
