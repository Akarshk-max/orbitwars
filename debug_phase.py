"""
Why is every planet stuck in expansion phase? Trace the decision literally.
"""
import json, math, sys, types
from collections import namedtuple, defaultdict

Planet = namedtuple("Planet", ["id", "owner", "x", "y", "radius", "ships", "production"])
for mod in ["kaggle_environments", "kaggle_environments.envs",
            "kaggle_environments.envs.orbit_wars",
            "kaggle_environments.envs.orbit_wars.orbit_wars"]:
    sys.modules[mod] = types.ModuleType(mod)
sys.modules["kaggle_environments.envs.orbit_wars.orbit_wars"].Planet = Planet

sys.path.insert(0, r"C:\Users\Amogh Shukla\Downloads\orbit_wars")
import iter_7

LOG = r"C:\Users\Amogh Shukla\Downloads\orbit_wars\agent_logs\log_29_2.json"
ME = 1

with open(LOG, "r") as f:
    data = json.load(f)

def get_obs(step):
    for slot in step:
        o = slot.get("observation", {})
        if "planets" in o:
            return o
    return None

# ---- Part 1: literal trace at step 120 ----
step = data["steps"][120]
obs = get_obs(step)
planets = [Planet(*p) for p in obs["planets"]]
comet_ids = set(obs.get("comet_planet_ids", []))

my = [p for p in planets if p.owner == ME]
print("=" * 70)
print(f"STEP 120 — phase decision per source")
print("=" * 70)
print(f"My planets: {[p.id for p in my]}")
print(f"Enemies:    {[p.id for p in planets if p.owner not in (ME, -1)]}")
print(f"Neutrals:   {[p.id for p in planets if p.owner == -1]}")
print()

OWN_TAG = {ME: "MINE", -1: "NEU"}
def tag(p):
    return OWN_TAG.get(p.owner, f"EN{p.owner}")

for src in my:
    non_comets = [p for p in planets if p.id not in comet_ids and p.id != src.id]
    nearest3 = sorted(non_comets, key=lambda p: iter_7.dist(src, p))[:3]
    orb_near = sorted(
        [p for p in non_comets if not iter_7.is_static(p) and iter_7.dist(src, p) <= 40],
        key=lambda p: iter_7.dist(src, p)
    )[:2]
    all3_own = len(nearest3) > 0 and all(p.owner == ME for p in nearest3)
    if len(orb_near) >= 2:
        phase = "attack" if (all3_own and all(p.owner == ME for p in orb_near)) else "expansion"
    else:
        phase = "attack" if all3_own else "expansion"
    n3 = [(p.id, tag(p), round(iter_7.dist(src, p), 1)) for p in nearest3]
    on = [(p.id, tag(p), round(iter_7.dist(src, p), 1)) for p in orb_near]
    print(f"  SRC {src.id} ({tag(src)}, ships={src.ships}):")
    print(f"     nearest3: {n3}    → all_mine={all3_own}")
    print(f"     orb_near<40: {on}")
    print(f"     PHASE = {phase}")

# ---- Part 2: aggregate phase decisions across the whole game ----
print()
print("=" * 70)
print("PHASE DECISIONS — every (step, owned_planet) across the whole game")
print("=" * 70)
counts = defaultdict(lambda: {"attack": 0, "expansion": 0})
total_attack = 0
total_expansion = 0
for step_idx, step in enumerate(data["steps"]):
    obs = get_obs(step)
    if obs is None:
        continue
    planets = [Planet(*p) for p in obs["planets"]]
    comet_ids = set(obs.get("comet_planet_ids", []))
    my = [p for p in planets if p.owner == ME]
    n_my = len(my)
    for src in my:
        non_comets = [p for p in planets if p.id not in comet_ids and p.id != src.id]
        nearest3 = sorted(non_comets, key=lambda p: iter_7.dist(src, p))[:3]
        orb_near = sorted(
            [p for p in non_comets if not iter_7.is_static(p) and iter_7.dist(src, p) <= 40],
            key=lambda p: iter_7.dist(src, p)
        )[:2]
        all3_own = len(nearest3) > 0 and all(p.owner == ME for p in nearest3)
        if len(orb_near) >= 2:
            phase = "attack" if (all3_own and all(p.owner == ME for p in orb_near)) else "expansion"
        else:
            phase = "attack" if all3_own else "expansion"
        counts[n_my][phase] += 1
        if phase == "attack":
            total_attack += 1
        else:
            total_expansion += 1

print(f"Total decisions across the game: {total_attack + total_expansion}")
print(f"  attack:    {total_attack:>5} ({100*total_attack/max(1,total_attack+total_expansion):.1f}%)")
print(f"  expansion: {total_expansion:>5} ({100*total_expansion/max(1,total_attack+total_expansion):.1f}%)")
print()
print("Broken down by # of my planets at that moment:")
print(f"  {'n_mine':>7} {'attack':>7} {'expansion':>10} {'%attack':>9}")
for n in sorted(counts):
    a = counts[n]["attack"]; e = counts[n]["expansion"]
    pct = 100 * a / max(1, a + e)
    print(f"  {n:>7} {a:>7} {e:>10} {pct:>8.1f}%")
