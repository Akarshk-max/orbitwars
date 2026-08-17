"""Gate eval: our submission vs the public ProducerLite ('buddy', ~1300 rated,
lite fork of the top-1 'Producer' agent). Both run as FILE agents through the
real engine — exactly the leaderboard condition. Alternating seats."""
import os
import sys

from kaggle_environments import make

HERE = os.path.dirname(os.path.abspath(__file__))
OURS = os.path.join(HERE, "submission", "main.py")
BUDDY = os.path.join(HERE, "public_notebooks",
                     "buddy-other-orbit-wars-v5", "submission", "main.py")

games = int(sys.argv[1]) if len(sys.argv) > 1 else 10
res = {0: [0, 0, 0], 1: [0, 0, 0]}
for g in range(games):
    seat = g % 2
    agents = [OURS, BUDDY] if seat == 0 else [BUDDY, OURS]
    env = make("orbit_wars", configuration={"seed": 80001 + g}, debug=True)
    env.run(agents)
    rw = [s["reward"] for s in env.state]
    statuses = [s["status"] for s in env.state]
    steps = env.steps[-1][0]["observation"]["step"]
    out = ("tie" if rw[seat] == rw[1 - seat]
           else "win" if rw[seat] > rw[1 - seat] else "loss")
    res[seat][("win", "loss", "tie").index(out)] += 1
    print(f"game {g+1}/{games} our seat {seat}: {out.upper():4s} "
          f"in {steps} steps (statuses {statuses})", flush=True)

w = res[0][0] + res[1][0]
l = res[0][1] + res[1][1]
t = res[0][2] + res[1][2]
print(f"\n=== vs ProducerLite(buddy): {w}W {l}L {t}T "
      f"(seat0 {res[0]}, seat1 {res[1]})")
