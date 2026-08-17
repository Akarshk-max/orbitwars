"""Does a view transform rescue seat-1 play? RL(plain) as seat 0 vs
RL(transformed view) as seat 1, same seeds/sampling as seat_probe.py whose
baseline was seat0 17/20 (85%). If a transform fixes positional habits,
seat-0 wins should drop toward 50%."""
import numpy as np

from anchor_eval import RLAgent, load_params, play_game

params = load_params("ckpt_000880.pkl")
GAMES, SEED0 = 20, 30001

for tf in ("mirror", "rot90"):
    w0 = ties = 0
    lens = []
    for g in range(GAMES):
        seed = SEED0 + g
        agents = [RLAgent(params, sample_seed=seed),
                  RLAgent(params, sample_seed=seed + 7777, transform=tf)]
        rewards, steps = play_game(seed, agents)
        if rewards[0] == rewards[1]:
            ties += 1
        elif rewards[0] > rewards[1]:
            w0 += 1
        lens.append(steps)
        print(f"[{tf}] game {g+1}/{GAMES}: p0 r={rewards[0]} "
              f"p1 r={rewards[1]} in {steps} steps", flush=True)
    print(f"\n=== seat1={tf}: seat0 wins {w0}/{GAMES} (ties {ties}) | "
          f"baseline plain 17/20 | mean len {np.mean(lens):.0f}\n", flush=True)
