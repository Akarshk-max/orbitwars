"""Match Phase-3 (and Phase-2 baseline) vs the ProducerLite clone.
Reuses anchor_eval's RLAgent + manual engine driver; wraps ProducerLite's
file-agent as a callable, resetting its stateful runtime each game.

Run:  python plite_match_phase3.py [games]
"""
import importlib.util, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anchor_eval as AE

PLITE_DIR = os.path.join(HERE, "eval_pool", "producerlite_exp48")
sys.path.insert(0, PLITE_DIR)                       # so `import orbit_lite` works
_spec = importlib.util.spec_from_file_location("plite_main",
                                               os.path.join(PLITE_DIR, "main.py"))
PL = importlib.util.module_from_spec(_spec)
sys.modules["plite_main"] = PL                       # needed for frozen dataclasses
_spec.loader.exec_module(PL)


def plite_factory(seed):
    PL._RUNTIME.reset()                              # fresh memory per game
    def play(obs, me):
        d = dict(obs); d["player"] = me
        return PL.agent(d)
    return play


OUT3 = os.path.join(HERE, "run_2_outputs", "run2_phase_3_outputs")
OUT2 = os.path.join(HERE, "run_2_outputs", "run2_phase_2_outputs")
ckpts = {
    "phase3": AE.load_params(os.path.join(OUT3, "ckpt_phase3_004607.pkl")),
    "phase2": AE.load_params(os.path.join(OUT2, "ckpt_phase2.pkl")),
}


def match(label, params, games=20, seed0=40001):
    res = {0: [0, 0, 0], 1: [0, 0, 0]}
    t0 = time.time()
    for g in range(games):
        seat = g % 2
        seed = seed0 + g
        rl = AE.RLAgent(params, sample_seed=seed)
        opp = plite_factory(seed)
        agents = [rl, opp] if seat == 0 else [opp, rl]
        rewards, steps = AE.play_game(seed, agents)
        r_rl, r_op = rewards[seat], rewards[1 - seat]
        outcome = "tie" if r_rl == r_op else "win" if r_rl > r_op else "loss"
        res[seat][("win", "loss", "tie").index(outcome)] += 1
        print(f"  [{label}] g{g+1:>2} seat{seat} seed{seed}: "
              f"{outcome.upper():4s} ({steps} steps) {time.time()-t0:.0f}s", flush=True)
    w = res[0][0]+res[1][0]; l = res[0][1]+res[1][1]; t = res[0][2]+res[1][2]
    print(f"=== {label} vs ProducerLite: {w}W {l}L {t}T  "
          f"(seat0 {res[0]}, seat1 {res[1]}) ===\n", flush=True)
    return dict(W=w, L=l, T=t, seat0=res[0], seat1=res[1])


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    summary = {}
    for name in ("phase3", "phase2"):
        summary[name] = match(name, ckpts[name], games=games)
    print("=== SUMMARY vs ProducerLite ===")
    for name in ("phase3", "phase2"):
        s = summary[name]
        print(f"  {name:<7} {s['W']:>2}W {s['L']:>2}L {s['T']:>2}T  "
              f"seat0 {s['seat0']} seat1 {s['seat1']}")
