"""Phase-2 exit gates 2 & 3: head-to-head vs run-2 + both ckpts vs 8 predators.
Reuses anchor_eval's exact inference path (RLAgent) and engine driver."""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import anchor_eval as AE
import predator_agents as PA

OUT = os.path.join(HERE, "run_2_outputs", "run2_phase_2_outputs")
PHASE2 = os.path.join(OUT, "ckpt_phase2.pkl")
RUN2 = os.path.join(OUT, "ckpt_000890.pkl")
PRED = ["rush", "turtle", "floor", "sniper", "vulture", "hoarder", "comet", "expander"]


def pred_agent(name):
    # factory(seed) -> stateless agent(obs, me)
    return lambda seed: (lambda obs, me: PA.predator_agent(obs, name))


def run_match(name, mk_a, mk_b, games, seed0=20001):
    """mk_a/mk_b: callables(seed)->agent. 'a' is the subject. Returns by-seat W/L/T."""
    res = {0: [0, 0, 0], 1: [0, 0, 0]}
    for g in range(games):
        seat = g % 2
        seed = seed0 + g
        a, b = mk_a(seed), mk_b(seed)
        agents = [a, b] if seat == 0 else [b, a]
        rewards, _ = AE.play_game(seed, agents)
        r_a, r_b = rewards[seat], rewards[1 - seat]
        outcome = "tie" if r_a == r_b else "win" if r_a > r_b else "loss"
        res[seat][("win", "loss", "tie").index(outcome)] += 1
    w = res[0][0] + res[1][0]; l = res[0][1] + res[1][1]; t = res[0][2] + res[1][2]
    print(f"  {name:<26} {w:>2}W {l:>2}L {t:>2}T  seat0 {res[0]} seat1 {res[1]}", flush=True)
    return dict(name=name, W=w, L=l, T=t, seat0=res[0], seat1=res[1])


def main():
    p2 = AE.load_params(PHASE2)
    r2 = AE.load_params(RUN2)
    mk_p2 = lambda s: AE.RLAgent(p2, sample_seed=s)
    mk_r2 = lambda s: AE.RLAgent(r2, sample_seed=s)
    results = {}

    print("\n=== GATE 3: phase2 vs 8 predators ===")
    results["p2_pred"] = {}
    for nm in PRED:
        results["p2_pred"][nm] = run_match(f"phase2 vs {nm}", mk_p2, pred_agent(nm), 12)

    print("\n=== baseline: run2 vs 8 predators (for delta) ===")
    results["r2_pred"] = {}
    for nm in PRED:
        results["r2_pred"][nm] = run_match(f"run2   vs {nm}", mk_r2, pred_agent(nm), 12)

    with open(os.path.join(HERE, "phase2_gate_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote phase2_gate_results.json")


if __name__ == "__main__":
    main()
