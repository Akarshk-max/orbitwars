"""Zero-shot 4-player strength check: submission main.py in one seat
(rotating), iter_9 in the other three. Win = most ships at the end."""
import os

from test_submission import run_match, MAIN, ITER9

wins = 0
GAMES = 8
for g in range(GAMES):
    seat = g % 4
    agents = [ITER9] * 4
    agents[seat] = MAIN
    rewards, statuses, steps = run_match(agents, 70001 + g)
    won = rewards[seat] == 1
    wins += won
    print(f"4p game {g+1}/{GAMES} our seat {seat}: "
          f"{'WIN' if won else 'loss'} | rewards {rewards} | {steps} steps "
          f"| statuses {statuses}", flush=True)
print(f"\n=== 4p vs 3x iter_9: {wins}/{GAMES} wins "
      f"(random baseline would be ~{GAMES/4:.0f})")
