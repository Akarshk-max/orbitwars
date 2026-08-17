"""Behavioral analysis of Kaggle leaderboard replays: does the agent defend?

For every fleet we reconstruct its target (same first-sight impact scan the
feature extractor uses), then:
  - classify OUR launches: enemy planet / neutral / own planet (reinforcement)
  - find DANGER events: enemy fleets inbound to our planet with more ships
    than the projected garrison at arrival
  - for each danger event, check whether we reinforced that planet before
    arrival and whether the planet was lost

Usage: python replay_analysis.py [logs/agent1_380msteps]
"""
import glob
import json
import os
import sys

import numpy as np

from features_np import KaggleFeatureExtractor, MAX_P

COMET_SLOTS = (44, 45, 46, 47)


def analyze(path):
    d = json.load(open(path))
    names = d["info"]["TeamNames"]
    me = [i for i, n in enumerate(names) if "Akarsh" in n][0]
    steps = d["steps"]
    rw = [a.get("reward") for a in steps[-1]]
    res = ("WIN" if rw[me] == 1 and rw[1 - me] == -1
           else "TIE" if rw[me] == rw[1 - me] else "LOSS")

    obs0 = steps[0][0]["observation"]
    ext = KaggleFeatureExtractor(
        me, {p[0]: i for i, p in enumerate(obs0["initial_planets"])},
        obs0["angular_velocity"])

    launch_class = {"enemy": 0, "neutral": 0, "own": 0, "miss": 0}
    enemy_launch_class = {"enemy": 0, "neutral": 0, "own": 0, "miss": 0}
    seen_fleets = set()
    dangers = {}            # (slot, arrival) -> dict
    share_curve = []

    for t, st in enumerate(steps):
        obs = st[0]["observation"]
        planets, fleets = obs["planets"], obs["fleets"]
        # comet slot upkeep (same as agent)
        live = {ext.id2slot[p[0]] for p in planets if p[0] in ext.id2slot}
        free = [s for s in COMET_SLOTS if s not in live]
        for p in planets:
            if p[0] not in ext.id2slot:
                ext.id2slot[p[0]] = free.pop(0)

        P = ext._slot_arrays(planets)
        p_owner, p_x, p_y, p_r, p_ships, p_prod, p_active, p_rot = P
        ext._annotate(fleets, P, t)

        mine_total = sum(p[5] for p in planets if p[1] == me) + \
            sum(f[6] for f in fleets if f[1] == me)
        enemy_total = sum(p[5] for p in planets if p[1] not in (me, -1)) + \
            sum(f[6] for f in fleets if f[1] != me)
        share_curve.append(mine_total / max(mine_total + enemy_total, 1))

        for f in fleets:
            if f[0] in seen_fleets:
                continue
            seen_fleets.add(f[0])
            tgt, arr = ext.intents[f[0]]
            cls = ("miss" if tgt < 0 else
                   "own" if p_owner[tgt] == (me if f[1] == me else 1 - me)
                   else "neutral" if p_owner[tgt] == -1 else "enemy")
            (launch_class if f[1] == me else enemy_launch_class)[cls] += 1

            # danger bookkeeping: enemy fleet aimed at OUR planet
            if f[1] != me and tgt >= 0 and p_owner[tgt] == me:
                eta = arr - t
                proj = p_ships[tgt] + p_prod[tgt] * eta
                key = (tgt, arr)
                dgr = dangers.setdefault(key, dict(
                    slot=int(tgt), t0=t, arrival=int(arr), inbound=0.0,
                    proj=float(proj), reinforced=0.0, lost=None))
                dgr["inbound"] += f[6]
            # reinforcement bookkeeping: our fleet to our planet
            if f[1] == me and tgt >= 0 and p_owner[tgt] == me:
                for key, dgr in dangers.items():
                    if (dgr["slot"] == tgt and dgr["lost"] is None
                            and t <= dgr["arrival"] and arr <= dgr["arrival"]):
                        dgr["reinforced"] += f[6]

        # resolve danger outcomes
        for key, dgr in dangers.items():
            if dgr["lost"] is None and t >= dgr["arrival"]:
                dgr["lost"] = bool(p_owner[dgr["slot"]] != me
                                   if p_active[dgr["slot"]] else True)

    real = [d_ for d_ in dangers.values()
            if d_["inbound"] > d_["proj"]]            # actually threatening
    n_threat = len(real)
    n_reinf = sum(1 for d_ in real if d_["reinforced"] > 0)
    n_lost = sum(1 for d_ in real if d_["lost"])
    tot = max(sum(launch_class.values()), 1)
    own_pct = 100 * launch_class["own"] / tot

    print(f"{os.path.basename(path)}: seat {me} vs {names[1-me][:18]:18s} "
          f"{res:4s} {len(steps):3d} steps | our launches {tot:3d} "
          f"(enemy {launch_class['enemy']}, neutral {launch_class['neutral']}, "
          f"OWN {launch_class['own']} = {own_pct:.0f}%, miss {launch_class['miss']}) | "
          f"threats {n_threat}: reinforced {n_reinf}, lost {n_lost} | "
          f"final share {share_curve[-1]:.2f}")
    return dict(res=res, me=me, launch=launch_class, threats=n_threat,
                reinforced=n_reinf, lost=n_lost, share=share_curve)


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join("logs", "agent1_380msteps")
    out = [analyze(p) for p in sorted(glob.glob(os.path.join(folder, "*.json")))]
    n = len(out)
    print(f"\n{n} episodes: "
          f"{sum(1 for o in out if o['res'] == 'WIN')}W "
          f"{sum(1 for o in out if o['res'] == 'LOSS')}L | "
          f"threats {sum(o['threats'] for o in out)}, "
          f"reinforced {sum(o['reinforced'] for o in out)}, "
          f"planets lost {sum(o['lost'] for o in out)}")
