"""
Analyze logs 29_3 through 29_8 — iter_8 submissions.
Focus on determining what is going wrong in the games we lost.
"""
import json, math, os
from collections import defaultdict

LOG_DIR = r"C:\Users\Amogh Shukla\Downloads\orbit_wars\agent_logs"
ME_NAME = "Akarsh kumar shukla"  # match in TeamNames

SUN = (50.0, 50.0)
SUN_R = 10.0

def get_obs(step):
    """Return the observation dict from any slot that has 'planets'."""
    for slot in step:
        o = slot.get("observation", {})
        if "planets" in o:
            return o
    return None

def find_me(info):
    teams = info.get("TeamNames", [])
    for i, t in enumerate(teams):
        if t == ME_NAME:
            return i
    # fallback: substring
    for i, t in enumerate(teams):
        if "Akarsh" in str(t):
            return i
    return None

def analyze_log(path):
    name = os.path.basename(path)
    with open(path, "r") as f:
        data = json.load(f)

    info = data.get("info", {})
    teams = info.get("TeamNames", [])
    me = find_me(info)
    if me is None:
        return {"name": name, "error": f"Could not find me in teams {teams}"}

    steps = data["steps"]
    rewards = [p.get("reward") for p in steps[-1]]
    # Outcome
    my_reward = rewards[me] if me < len(rewards) else None
    if my_reward is None:
        outcome = "unknown"
    elif my_reward > 0:
        outcome = "WIN"
    elif my_reward < 0:
        outcome = "LOSS"
    else:
        outcome = "DRAW"

    init_obs = get_obs(steps[0]) or get_obs(steps[1] if len(steps) > 1 else steps[0])
    initial_planets = init_obs.get("initial_planets", []) if init_obs else []
    n_planets_total = len(initial_planets)
    comet_ids = set(init_obs.get("comet_planet_ids", [])) if init_obs else set()

    # Trajectory + actions
    own_history = []
    my_actions_by_step = {}
    en_actions_by_step = defaultdict(int)
    for step_idx, step in enumerate(steps):
        obs = get_obs(step)
        if obs is None:
            continue
        planets = obs.get("planets", [])
        fleets = obs.get("fleets", [])
        my_p = [p for p in planets if p[1] == me]
        en_p = [p for p in planets if p[1] not in (me, -1)]
        nu_p = [p for p in planets if p[1] == -1]
        own_history.append({
            "step": step_idx,
            "my_p": len(my_p),
            "en_p": len(en_p),
            "nu_p": len(nu_p),
            "my_ship_p": sum(p[5] for p in my_p),
            "en_ship_p": sum(p[5] for p in en_p),
            "my_ship_f": sum(f[6] for f in fleets if f[1] == me),
            "en_ship_f": sum(f[6] for f in fleets if f[1] not in (me,)),
            "my_fleet_count": sum(1 for f in fleets if f[1] == me),
            "en_fleet_count": sum(1 for f in fleets if f[1] not in (me,)),
        })

        # My action
        if me < len(step):
            a = step[me].get("action")
            if a is not None and isinstance(a, list) and len(a) > 0:
                my_actions_by_step[step_idx] = a
        # Enemy actions
        for j, slot in enumerate(step):
            if j == me:
                continue
            a = slot.get("action")
            if a is not None and isinstance(a, list):
                en_actions_by_step[step_idx] += len(a)

    total_my_launches = sum(len(a) for a in my_actions_by_step.values())
    total_en_launches = sum(en_actions_by_step.values())

    # Fleet lifecycle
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

        for f in fleets:
            fid = f[0]
            if fid not in fleet_info:
                fleet_info[fid] = {
                    "id": fid, "owner": f[1],
                    "ships": f[6], "from_planet": f[5],
                    "first_seen": step_idx, "last_seen": step_idx,
                    "last_x": f[2], "last_y": f[3],
                    "fate": None, "target": None, "captured": None,
                }
            else:
                fleet_info[fid]["last_seen"] = step_idx
                fleet_info[fid]["last_x"] = f[2]
                fleet_info[fid]["last_y"] = f[3]

        disappeared = prev_fleet_set - cur_ids
        for fid in disappeared:
            if fid not in fleet_info or fleet_info[fid]["fate"] is not None:
                continue
            lx = fleet_info[fid]["last_x"]; ly = fleet_info[fid]["last_y"]
            best = None; best_d = 1e9
            for p in planets:
                d = math.hypot(p[2] - lx, p[3] - ly)
                if d < best_d:
                    best_d = d; best = p
            if best is not None and best_d <= best[4] + 3:
                fleet_info[fid]["fate"] = "HIT"
                fleet_info[fid]["target"] = best[0]
                prev_p = prev_planets_by_id.get(best[0])
                if prev_p is not None:
                    if prev_p[1] != best[1] and best[1] == fleet_info[fid]["owner"]:
                        fleet_info[fid]["captured"] = True
                    else:
                        fleet_info[fid]["captured"] = False
            else:
                if math.hypot(lx - SUN[0], ly - SUN[1]) < SUN_R + 3:
                    fleet_info[fid]["fate"] = "SUN"
                elif not (0 <= lx <= 100 and 0 <= ly <= 100):
                    fleet_info[fid]["fate"] = "OOB"
                else:
                    fleet_info[fid]["fate"] = "VANISH"

        prev_fleet_set = cur_ids
        prev_planets_by_id = {p[0]: p for p in planets}

    for fid, fi in fleet_info.items():
        if fi["fate"] is None:
            fi["fate"] = "IN_FLIGHT"

    my_fleets = [fi for fi in fleet_info.values() if fi["owner"] == me]
    en_fleets = [fi for fi in fleet_info.values() if fi["owner"] != me]

    def ship_stats(fleets):
        total = sum(fi["ships"] for fi in fleets)
        cap_ships = sum(fi["ships"] for fi in fleets if fi["fate"] == "HIT" and fi["captured"])
        bounce_ships = sum(fi["ships"] for fi in fleets if fi["fate"] == "HIT" and not fi["captured"])
        oob = sum(fi["ships"] for fi in fleets if fi["fate"] == "OOB")
        sun = sum(fi["ships"] for fi in fleets if fi["fate"] == "SUN")
        vanish = sum(fi["ships"] for fi in fleets if fi["fate"] == "VANISH")
        in_flight = sum(fi["ships"] for fi in fleets if fi["fate"] == "IN_FLIGHT")
        cap_count = sum(1 for fi in fleets if fi["fate"] == "HIT" and fi["captured"])
        bounce_count = sum(1 for fi in fleets if fi["fate"] == "HIT" and not fi["captured"])
        return {
            "total_launched": total,
            "captured_ships": cap_ships,
            "bounce_ships": bounce_ships,
            "oob": oob, "sun": sun, "vanish": vanish, "in_flight": in_flight,
            "cap_count": cap_count, "bounce_count": bounce_count,
        }

    my_stats = ship_stats(my_fleets)
    en_stats = ship_stats(en_fleets)

    # Find the first long stretch where I had >=2 owned planets but launched 0 fleets
    silent_run = None  # (start, end)
    cur_start = None
    for st in range(len(own_history)):
        h = own_history[st]
        launched = st in my_actions_by_step
        if h["my_p"] >= 2 and h["my_ship_p"] >= 30 and not launched:
            if cur_start is None:
                cur_start = st
        else:
            if cur_start is not None and st - cur_start >= 10:
                if silent_run is None or (st - cur_start) > (silent_run[1] - silent_run[0]):
                    silent_run = (cur_start, st)
            cur_start = None
    if cur_start is not None and len(own_history) - cur_start >= 10:
        if silent_run is None or (len(own_history) - cur_start) > (silent_run[1] - silent_run[0]):
            silent_run = (cur_start, len(own_history))

    # Peak + final
    peak_p = max(own_history, key=lambda h: h["my_p"])
    final = own_history[-1]

    # Launches per 50-step window
    bins_me = defaultdict(int)
    bins_en = defaultdict(int)
    for st, acts in my_actions_by_step.items():
        bins_me[st // 50] += len(acts)
    for st, n in en_actions_by_step.items():
        bins_en[st // 50] += n

    return {
        "name": name,
        "outcome": outcome,
        "rewards": rewards,
        "teams": teams,
        "me_slot": me,
        "opponent": teams[1 - me] if len(teams) == 2 else "?",
        "total_steps": len(steps),
        "n_planets": n_planets_total,
        "n_comets": len(comet_ids),
        "peak_my_p": peak_p["my_p"],
        "peak_my_p_step": peak_p["step"],
        "final_my_p": final["my_p"],
        "final_en_p": final["en_p"],
        "final_my_ships_p": final["my_ship_p"],
        "final_en_ships_p": final["en_ship_p"],
        "total_my_launches": total_my_launches,
        "total_en_launches": total_en_launches,
        "ratio_en_me": total_en_launches / max(1, total_my_launches),
        "my_fleets": len(my_fleets),
        "en_fleets": len(en_fleets),
        "my_stats": my_stats,
        "en_stats": en_stats,
        "silent_run": silent_run,
        "bins_me": dict(bins_me),
        "bins_en": dict(bins_en),
        "own_history": own_history,
    }

# Analyze logs 29_3 through 29_8
results = []
for n in range(3, 9):
    path = os.path.join(LOG_DIR, f"log_29_{n}.json")
    if not os.path.exists(path):
        print(f"MISSING: {path}")
        continue
    r = analyze_log(path)
    results.append(r)

# Summary table
print("=" * 100)
print("SUMMARY — logs 29_3 to 29_8")
print("=" * 100)
print(f"{'log':<14}{'outcome':<8}{'steps':>6}{'plnts':>6}{'peakP':>6}{'endP':>5}{'me_fl':>7}{'en_fl':>7}{'ratio':>7}{'cap':>5}{'bnc':>5}{'silent_run':>14}")
for r in results:
    if "error" in r:
        print(f"{r['name']:<14} ERROR: {r['error']}")
        continue
    sr = f"{r['silent_run'][0]}-{r['silent_run'][1]}" if r["silent_run"] else "-"
    print(f"{r['name']:<14}{r['outcome']:<8}{r['total_steps']:>6}{r['n_planets']:>6}{r['peak_my_p']:>6}{r['final_my_p']:>5}{r['my_fleets']:>7}{r['en_fleets']:>7}{r['ratio_en_me']:>7.2f}{r['my_stats']['cap_count']:>5}{r['my_stats']['bounce_count']:>5}{sr:>14}")

print()
print("=" * 100)
print("PER-LOG DETAILS")
print("=" * 100)
for r in results:
    if "error" in r:
        continue
    print()
    print(f"--- {r['name']} ({r['outcome']}) vs {r['opponent']} ---")
    print(f"   rewards={r['rewards']} steps={r['total_steps']} planets={r['n_planets']} comets={r['n_comets']}")
    print(f"   peak: my={r['peak_my_p']} planets at step {r['peak_my_p_step']}")
    print(f"   end:  my={r['final_my_p']} planets ({r['final_my_ships_p']} ships), en={r['final_en_p']} planets ({r['final_en_ships_p']} ships)")
    print(f"   launches: me={r['total_my_launches']}, enemy={r['total_en_launches']}, ratio={r['ratio_en_me']:.2f}x")
    ms = r["my_stats"]; es = r["en_stats"]
    print(f"   my fleets: {r['my_fleets']} | launched_ships={ms['total_launched']} captured_ships={ms['captured_ships']} bounce_ships={ms['bounce_ships']} oob={ms['oob']} sun={ms['sun']} vanish={ms['vanish']} inflight={ms['in_flight']}")
    print(f"   my hits: {ms['cap_count']} captures / {ms['bounce_count']} bounces  (bounce rate = {100*ms['bounce_count']/max(1,ms['cap_count']+ms['bounce_count']):.1f}%)")
    print(f"   en fleets: {r['en_fleets']} | launched_ships={es['total_launched']} captured_ships={es['captured_ships']} bounce_ships={es['bounce_ships']}")
    print(f"   en hits: {es['cap_count']} captures / {es['bounce_count']} bounces")
    if r["silent_run"]:
        s0, s1 = r["silent_run"]
        idle_max = max(h["my_ship_p"] for h in r["own_history"][s0:s1])
        print(f"   SILENT_RUN: steps {s0}-{s1} ({s1-s0} steps), max idle ships during run = {idle_max}")
    print(f"   launches per 50-step window:")
    print(f"     me:    {dict(sorted(r['bins_me'].items()))}")
    print(f"     enemy: {dict(sorted(r['bins_en'].items()))}")

# Aggregate diagnosis
print()
print("=" * 100)
print("AGGREGATE")
print("=" * 100)
wins = sum(1 for r in results if r.get("outcome") == "WIN")
losses = sum(1 for r in results if r.get("outcome") == "LOSS")
draws = sum(1 for r in results if r.get("outcome") == "DRAW")
print(f"Wins: {wins}, Losses: {losses}, Draws: {draws} (out of {len(results)})")

# Show losses only
print()
print("LOSSES:")
for r in results:
    if r.get("outcome") == "LOSS":
        ms = r["my_stats"]
        br = 100 * ms['bounce_count'] / max(1, ms['cap_count']+ms['bounce_count'])
        print(f"  {r['name']}: peak {r['peak_my_p']}, end {r['final_my_p']}, my_fleets {r['my_fleets']} vs en {r['en_fleets']} ({r['ratio_en_me']:.1f}x), bounce {br:.0f}%, silent {r['silent_run']}")
print()
print("WINS:")
for r in results:
    if r.get("outcome") == "WIN":
        ms = r["my_stats"]
        br = 100 * ms['bounce_count'] / max(1, ms['cap_count']+ms['bounce_count'])
        print(f"  {r['name']}: peak {r['peak_my_p']}, end {r['final_my_p']}, my_fleets {r['my_fleets']} vs en {r['en_fleets']} ({r['ratio_en_me']:.1f}x), bounce {br:.0f}%")
