import json, math

with open("log_29_5.json","r") as f:
    data = json.load(f)

steps = data["steps"]
team_names = data["info"]["TeamNames"]
print("TeamNames:", team_names)
our_idx = 0
opp_idx = 1
print("Our player index:", our_idx, "=", team_names[our_idx])
print("Opponent:", opp_idx, "=", team_names[opp_idx])
print("Total steps:", len(steps))
final_rewards = [s["reward"] for s in steps[-1]]
print("Final rewards:", final_rewards)
print()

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

# Full planet ownership at every step (count only)
print("=== PLANET COUNT PER STEP (all steps) ===")
print("Step | Ours | Opp | Neutral | OurShips | OppShips")
for si in range(len(steps)):
    obs = steps[si][our_idx]["observation"]
    s_all = get_all_planet_stats(obs)
    step_num = obs.get("step", si)
    print(f"{step_num:>4} | {s_all[our_idx][0]:>4} | {s_all[opp_idx][0]:>3} | {s_all[-1][0]:>7} | {s_all[our_idx][1]:>8} | {s_all[opp_idx][1]:>8}")
