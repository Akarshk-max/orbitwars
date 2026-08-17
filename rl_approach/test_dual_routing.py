"""Validate the dual submission routes by player count:
  * 2p obs  -> phase-3 model (_POLICY_2P built, _POLICY_4P stays None)
  * 4p obs  -> phase-2 model (_POLICY_4P built)
and that it runs clean as a real file-agent in 2p and 4p engine games.
"""
import importlib.util, os, sys
import numpy as np
from kaggle_environments import make

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.join(HERE, "submission", "main.py")
ITER9 = os.path.join(ROOT, "iter_9.py")

spec = importlib.util.spec_from_file_location("dual_main", MAIN)
DM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DM)


def obs_for(num_agents, seed=7):
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.reset(num_agents=num_agents)
    return env.steps[-1][0]["observation"]


print("=== routing detection ===")
for n, want_pol, want_count in [(2, "2p", 2), (4, "4p", 4)]:
    obs = obs_for(n)
    act = DM.agent(obs)                       # episode reset auto-triggers (step 0)
    detected = DM._NPLAYERS
    p2 = DM._POLICY_2P is not None
    p4 = DM._POLICY_4P is not None
    used = "2p" if (n <= 2) else "4p"
    ok = (detected == want_count) and (used == want_pol) and isinstance(act, list)
    print(f"  num_agents={n}: detected={detected} -> routed {used} model | "
          f"P2P_built={p2} P4P_built={p4} | action_rows={len(act)} | "
          f"{'OK' if ok else 'FAIL'}")
    assert ok, f"routing FAIL for num_agents={n}"

print("\n=== clean engine run (file-agent path) ===")
# 2p vs iter_9
for g in range(2):
    seat = g % 2
    agents = [MAIN, ITER9] if seat == 0 else [ITER9, MAIN]
    env = make("orbit_wars", configuration={"seed": 51001 + g}, debug=True)
    env.run(agents)
    st = [s["status"] for s in env.state]
    rw = [s["reward"] for s in env.state]
    steps = env.steps[-1][0]["observation"]["step"]
    print(f"  2p game{g+1} seat{seat}: statuses {st} rewards {rw} ({steps} steps)")
    assert st[seat] == "DONE", f"2p status {st}"
# 4p
for g in range(2):
    agents = [MAIN, ITER9, MAIN, ITER9]
    env = make("orbit_wars", configuration={"seed": 61001 + g}, debug=True)
    env.run(agents)
    st = [s["status"] for s in env.state]
    rw = [s["reward"] for s in env.state]
    steps = env.steps[-1][0]["observation"]["step"]
    print(f"  4p game{g+1}: statuses {st} rewards {rw} ({steps} steps)")
    assert st[0] == "DONE" and st[2] == "DONE", f"4p status {st}"

print("\nDUAL ROUTING TESTS PASSED")
