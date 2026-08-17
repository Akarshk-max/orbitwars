"""Build the 4-PLAYER training map bank — diverse playgrounds for 4v4 self-play.

Each row is a real engine map (engine's own generate_planets, exact RNG order)
with owners 0,1,2,3 on the chosen symmetric home group + its baked comet
schedule. Maps are seat-AGNOSTIC: the four homes are 90deg rotations of one
group, so a single map serves all four seats. SEAT DIVERSITY is a trainer-side
choice (rotate which owner the learner controls per env over this bank) — see
[[orbit-seat-asymmetry]]; we do NOT bake seat-rotated duplicates. PLAYGROUND
DIVERSITY comes from the seed range: distinct seeds give different planet
counts (16-36), layouts, spin rates and comet schedules.

Before baking the full bank we spot-check a few seeds against the REAL engine
(map repro), so a corrupted bank can't silently ship. Frame-exact DYNAMICS
parity is proven separately in jax_parity_test_4p.py.

Usage:
  python build_bank_4p.py                         # 2048 maps -> map_bank_4p.npz
  python build_bank_4p.py --n 4096 --seed0 300000 --out map_bank_4p.npz
"""
import argparse
import random
import numpy as np

from kaggle_environments import make
from map_bank import make_map, build_bank


def spot_check_vs_engine(seeds):
    """make_map(seed, 4) must reproduce the engine's step-0 4-player map."""
    for seed in seeds:
        env = make("orbit_wars",
                   configuration={"seed": seed, "episodeSteps": 60}, debug=True)
        env.reset(num_agents=4)
        obs0 = env.steps[-1][0]["observation"]
        eng_av = obs0["angular_velocity"]
        eng_p = {p[0]: tuple(p) for p in obs0["planets"]}

        av, planets = make_map(seed, num_agents=4)
        mine = {p[0]: tuple(p) for p in planets}
        if abs(av - eng_av) > 1e-9 or eng_p != mine:
            raise SystemExit(f"SPOT-CHECK FAILED seed {seed}: baked map != engine 4p map")
        homes = sorted(p[1] for p in planets if p[1] != -1)
        if homes != [0, 1, 2, 3]:
            raise SystemExit(f"SPOT-CHECK FAILED seed {seed}: homes {homes} != [0,1,2,3]")
        print(f"  seed {seed}: OK ({len(planets)} planets, 4 homes, ang_vel={av:.5f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2048, help="number of maps to bake")
    ap.add_argument("--seed0", type=int, default=300000, help="first episode seed")
    ap.add_argument("--out", default="map_bank_4p.npz", help="output npz path")
    ap.add_argument("--T", type=int, default=500, help="comet schedule length")
    args = ap.parse_args()

    print("Spot-checking baked 4p maps vs the real engine...")
    # sample across the range so we catch any seed-dependent breakage
    check_seeds = [args.seed0, args.seed0 + args.n // 2, args.seed0 + args.n - 1]
    spot_check_vs_engine(check_seeds)

    print(f"\nBaking {args.n} 4-player maps (seeds {args.seed0}..{args.seed0 + args.n - 1})...")
    path, st = build_bank(args.n, num_agents=4, seed0=args.seed0,
                          out_path=args.out, T=args.T)

    real = st["p_active"].sum(1) - 4  # minus the 4 reserved comet slots
    homes = (st["p_owner"] >= 0).sum(1)
    print(f"\nBuilt 4p bank -> {path}")
    print(f"  maps: {args.n}")
    print(f"  planets/map: min {int(real.min())} max {int(real.max())} "
          f"mean {real.mean():.1f}  (distinct: {sorted(set(real.tolist()))})")
    print(f"  homes/map: {sorted(set(homes.tolist()))} (must be [4])")
    print(f"  ang_vel: {st['ang_vel'].min():.4f} - {st['ang_vel'].max():.4f}")
    if not (homes == 4).all():
        raise SystemExit("ERROR: some maps do not have exactly 4 homes")
    print("\nDONE. Seat diversity: the trainer assigns the learner to owner "
          "0/1/2/3 per env; this bank is seat-agnostic.")


if __name__ == "__main__":
    main()
