"""Phase-3 exit gates: head-to-head vs Phase-2 + both ckpts vs 8 predators."""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import anchor_eval as AE
import predator_agents as PA

OUT3 = os.path.join(HERE, "run_2_outputs", "run2_phase_3_outputs")
OUT2 = os.path.join(HERE, "run_2_outputs", "run2_phase_2_outputs")
PHASE3 = os.path.join(OUT3, "ckpt_phase3_004607.pkl")
PHASE2 = os.path.join(OUT2, "ckpt_phase2.pkl")
PRED = ["rush", "turtle", "floor", "sniper", "vulture", "hoarder", "comet", "expander"]


def pred_agent(name):
    return lambda seed: (lambda obs, me: PA.predator_agent(obs, name))


def run_match(name, mk_a, mk_b, games, seed0=30001):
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
    if not os.path.exists(PHASE3):
        raise SystemExit(f"missing {PHASE3} — run Phase-3 on Kaggle first")
    p3 = AE.load_params(PHASE3)
    p2 = AE.load_params(PHASE2)
    mk_p3 = lambda s: AE.RLAgent(p3, sample_seed=s)
    mk_p2 = lambda s: AE.RLAgent(p2, sample_seed=s)
    results = {}

    print("\n=== GATE: phase3 vs phase2 (head-to-head) ===")
    results["p3_vs_p2"] = run_match("phase3 vs phase2", mk_p3, mk_p2, 24)

    print("\n=== GATE: phase3 vs 8 predators ===")
    results["p3_pred"] = {}
    for nm in PRED:
        results["p3_pred"][nm] = run_match(f"phase3 vs {nm}", mk_p3, pred_agent(nm), 12)

    print("\n=== baseline: phase2 vs 8 predators (for delta) ===")
    results["p2_pred"] = {}
    for nm in PRED:
        results["p2_pred"][nm] = run_match(f"phase2 vs {nm}", mk_p2, pred_agent(nm), 12)

    out = os.path.join(HERE, "phase3_gate_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
