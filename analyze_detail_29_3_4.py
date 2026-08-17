"""
Detailed per-fleet + snowball-timeline analysis for log_29_3 and log_29_4.
Builds on analyze_29_3_to_8.py lifecycle logic but adds:
  - per-fleet table (launch step, src, ships, target via fate, captured, verdict)
  - ownership + ship-count timeline (to locate the snowball crossover)
  - idle-ship missed-opportunity detection per turn
  - reachable-neutral check during silent stretches
"""
import json, math, os
from collections import defaultdict

LOG_DIR = r"C:\Users\Amogh Shukla\Downloads\orbit_wars\agent_logs"
ME_NAME = "Akarsh kumar shukla"
SUN = (50.0, 50.0)
SUN_R = 10.0
ORBIT_LIM = 50.0

def get_obs(step):
    for slot in step:
        o = slot.get("observation", {})
        if "planets" in o:
            return o
    return None

def find_me(info):
    teams = info.get("TeamNames", [])
    for i, t in enumerate(teams):
        if t == ME_NAME or "Akarsh" in str(t):
            return i
    return None

def fleet_speed(n, mx=6.0):
    if n <= 0:
        return 1.0
    return min(mx, 1.0 + (mx - 1.0) * (math.log(max(n, 1)) / math.log(1000)) ** 1.5)

# planet record indices: [id, owner, x, y, radius, ships, production, ...]
def analyze(path):
    name = os.path.basename(path)
    data = json.load(open(path))
    info = data.get("info", {})
    teams = info.get("TeamNames", [])
    me = find_me(info)
    steps = data["steps"]
    rewards = [p.get("reward") for p in steps[-1]]

    # ---- timeline ----
    timeline = []
    my_actions = {}   # step -> list of [src,angle,ships]
    for si, step in enumerate(steps):
        obs = get_obs(step)
        if obs is None:
            continue
        planets = obs.get("planets", [])
        fleets = obs.get("fleets", [])
        myp = [p for p in planets if p[1] == me]
        enp = [p for p in planets if p[1] not in (me, -1)]
        nup = [p for p in planets if p[1] == -1]
        timeline.append({
            "step": si,
            "myP": len(myp), "enP": len(enp), "nuP": len(nup),
            "myShipsP": sum(p[5] for p in myp),
            "enShipsP": sum(p[5] for p in enp),
            "myShipsF": sum(f[6] for f in fleets if f[1] == me),
            "enShipsF": sum(f[6] for f in fleets if f[1] not in (me, -1)),
            "myProd": sum(p[6] for p in myp),
            "enProd": sum(p[6] for p in enp),
        })
        if me < len(step):
            a = step[me].get("action")
            if isinstance(a, list) and a:
                my_actions[si] = a

    # ---- fleet lifecycle ----
    fleet_info = {}
    prev_ids = set()
    prev_by_id = {}
    for si, step in enumerate(steps):
        obs = get_obs(step)
        if obs is None:
            continue
        planets = obs.get("planets", [])
        fleets = obs.get("fleets", [])
        cur = set(f[0] for f in fleets)
        for f in fleets:
            fid = f[0]
            if fid not in fleet_info:
                fleet_info[fid] = {"id": fid, "owner": f[1], "ships": f[6],
                                   "src": f[5], "born": si, "last": si,
                                   "lx": f[2], "ly": f[3], "fate": None,
                                   "target": None, "captured": None}
            else:
                fleet_info[fid]["last"] = si
                fleet_info[fid]["lx"] = f[2]; fleet_info[fid]["ly"] = f[3]
        for fid in (prev_ids - cur):
            fi = fleet_info.get(fid)
            if fi is None or fi["fate"] is not None:
                continue
            lx, ly = fi["lx"], fi["ly"]
            best, bd = None, 1e9
            for p in planets:
                d = math.hypot(p[2] - lx, p[3] - ly)
                if d < bd:
                    bd, best = d, p
            if best is not None and bd <= best[4] + 3:
                fi["fate"] = "HIT"; fi["target"] = best[0]
                pv = prev_by_id.get(best[0])
                if pv is not None and pv[1] != best[1] and best[1] == fi["owner"]:
                    fi["captured"] = True
                else:
                    fi["captured"] = False
            elif math.hypot(lx - SUN[0], ly - SUN[1]) < SUN_R + 3:
                fi["fate"] = "SUN"
            elif not (0 <= lx <= 100 and 0 <= ly <= 100):
                fi["fate"] = "OOB"
            else:
                fi["fate"] = "VANISH"
        prev_ids = cur
        prev_by_id = {p[0]: p for p in planets}
    for fi in fleet_info.values():
        if fi["fate"] is None:
            fi["fate"] = "IN_FLIGHT"

    my_fleets = sorted([f for f in fleet_info.values() if f["owner"] == me],
                       key=lambda f: f["born"])

    # ---- snowball crossover: first step my (planets+ships) drops below enemy and never recovers ----
    cross = None
    for h in timeline:
        my_power = h["myShipsP"] + h["myShipsF"]
        en_power = h["enShipsP"] + h["enShipsF"]
        if my_power < en_power and cross is None:
            cross = h["step"]
        if my_power >= en_power:
            cross = None  # reset until permanent
    # find permanent crossover
    perm_cross = None
    for h in timeline:
        my_power = h["myShipsP"] + h["myShipsF"]
        en_power = h["enShipsP"] + h["enShipsF"]
        if my_power < en_power:
            if perm_cross is None:
                perm_cross = h["step"]
        else:
            perm_cross = None
    # planet-count crossover
    pcross = None
    for h in timeline:
        if h["myP"] < h["enP"]:
            if pcross is None:
                pcross = h["step"]
        else:
            pcross = None

    # ---- idle/missed opportunity: steps with >=15 idle ships on a planet and reachable neutral ----
    missed = []
    for si, step in enumerate(steps):
        if si in my_actions:
            continue
        obs = get_obs(step)
        if obs is None:
            continue
        planets = obs.get("planets", [])
        myp = [p for p in planets if p[1] == me]
        neutrals = [p for p in planets if p[1] == -1]
        idle = sum(max(0, p[5] - 3) for p in myp)
        if idle < 15 or not neutrals:
            continue
        # cheapest reachable neutral from any source
        reach = None
        for s in myp:
            avail = s[5] - 3
            if avail < 1:
                continue
            for n in neutrals:
                cost = n[5] + 1
                if cost <= avail:
                    d = math.hypot(s[2] - n[2], s[3] - n[3])
                    if reach is None or d < reach[0]:
                        reach = (d, s[0], n[0], cost)
        if reach is not None:
            missed.append((si, idle, reach))

    return {
        "name": name, "teams": teams, "me": me, "rewards": rewards,
        "steps": len(steps), "timeline": timeline, "my_actions": my_actions,
        "my_fleets": my_fleets, "perm_cross": perm_cross, "pcross": pcross,
        "missed": missed,
    }

def fmt_target(fi):
    if fi["fate"] == "HIT":
        return f"P{fi['target']} {'CAPTURED' if fi['captured'] else 'BOUNCE'}"
    return fi["fate"]

def verdict(fi):
    if fi["fate"] == "HIT" and fi["captured"]:
        return "GOOD"
    if fi["fate"] == "HIT":
        return "WASTEFUL(bounce)"
    if fi["fate"] in ("VANISH", "OOB", "SUN"):
        return "WASTED"
    return "inflight"

for fn in ("log_29_3.json", "log_29_4.json"):
    r = analyze(os.path.join(LOG_DIR, fn))
    me = r["me"]
    opp = r["teams"][1 - me] if len(r["teams"]) == 2 else "?"
    print("=" * 90)
    print(f"{r['name']}  ME=slot{me} ({r['teams'][me]})  vs  {opp}   rewards={r['rewards']}")
    print("=" * 90)

    # power timeline (sampled)
    print("\nTIMELINE (step: myP/enP planets | myShips(plnt+flt) vs enShips | myProd vs enProd)")
    tl = r["timeline"]
    sample = [tl[i] for i in range(0, len(tl), max(1, len(tl)//22))]
    if tl[-1] not in sample:
        sample.append(tl[-1])
    for h in sample:
        mp = h["myShipsP"] + h["myShipsF"]
        ep = h["enShipsP"] + h["enShipsF"]
        bar = "<<ME" if mp > ep else "EN>>"
        print(f"  s{h['step']:>3}: P {h['myP']:>2}/{h['enP']:<2}  ships {mp:>4} vs {ep:<4} {bar}  prod {h['myProd']:>3} vs {h['enProd']:<3}")

    print(f"\n  Permanent ship-power crossover (enemy ahead, never recovers): step {r['perm_cross']}")
    print(f"  Permanent planet-count crossover: step {r['pcross']}")

    # per-fleet
    print(f"\nPER-FLEET ({len(r['my_fleets'])} launched):")
    print(f"  {'born':>4} {'src':>3} {'ships':>5}  {'fate/target':<22} {'verdict'}")
    caps = bounces = wasted = capships = wasteships = 0
    for fi in r["my_fleets"]:
        v = verdict(fi)
        print(f"  {fi['born']:>4} {fi['src']:>3} {fi['ships']:>5}  {fmt_target(fi):<22} {v}")
        if fi["fate"] == "HIT" and fi["captured"]:
            caps += 1; capships += fi["ships"]
        elif fi["fate"] == "HIT":
            bounces += 1; wasteships += fi["ships"]
        elif fi["fate"] in ("VANISH", "OOB", "SUN"):
            wasted += 1; wasteships += fi["ships"]
    total_launched = sum(f["ships"] for f in r["my_fleets"])
    print(f"\n  captures={caps} bounces={bounces} wasted(miss)={wasted}")
    print(f"  ships launched={total_launched}  productive(captured)={capships}  wasted={wasteships}  ({100*wasteships/max(1,total_launched):.0f}% waste)")

    # missed opportunities
    print(f"\nMISSED OPPORTUNITIES (idle>=15, reachable neutral exists, but launched nothing): {len(r['missed'])} steps")
    for si, idle, reach in r["missed"][:15]:
        d, sid, nid, cost = reach
        print(f"  s{si}: idle={idle}  nearest reachable neutral P{nid} from P{sid} dist={d:.1f} cost={cost}")
    if len(r["missed"]) > 15:
        print(f"  ... +{len(r['missed'])-15} more")
    print()
