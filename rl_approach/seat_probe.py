"""Seat-asymmetry probe: trained checkpoint vs ITSELF in the real engine.

The engine places 2p homes 90 deg apart (Q1=player0, Q4=player1) and rotation
is always counterclockwise, so seats are structurally different. Training
metrics showed seat 0 winning 71% of mirror games even at update 0 (random
play). This measures the same thing in the real engine, plus random-vs-random
as a policy-free baseline.
"""
import sys

import numpy as np

from anchor_eval import RLAgent, load_params, play_game


def random_bot(obs, me, rng=np.random.default_rng(123)):
    moves = []
    for p in obs["planets"]:
        if p[1] == me and p[5] >= 1 and rng.random() < 0.5:
            n = max(1, int(p[5] * rng.uniform(0.1, 1.0)))
            moves.append([p[0], rng.uniform(0, 2 * np.pi), n])
    return moves


def run(label, mk0, mk1, games, seed0):
    w0 = ties = 0
    lens = []
    for g in range(games):
        seed = seed0 + g
        rewards, steps = play_game(seed, [mk0(seed), mk1(seed)])
        if rewards[0] == rewards[1]:
            ties += 1
        elif rewards[0] > rewards[1]:
            w0 += 1
        lens.append(steps)
        print(f"[{label}] game {g+1}/{games}: p0 r={rewards[0]} "
              f"p1 r={rewards[1]} in {steps} steps", flush=True)
    print(f"\n=== {label}: seat0 wins {w0}/{games} "
          f"(ties {ties}) | mean len {np.mean(lens):.0f}\n", flush=True)


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    params = load_params("ckpt_000880.pkl")
    run("RL vs RL", lambda s: RLAgent(params, sample_seed=s),
        lambda s: RLAgent(params, sample_seed=s + 7777), games, 30001)
    run("rand vs rand", lambda s: random_bot, lambda s: random_bot,
        games, 40001)
