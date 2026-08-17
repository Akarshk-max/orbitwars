"""A/B inference temperature for phase-2: does lower temp (more committal,
fewer fleets) play at least as strong as the shipped T=1.0 sampling?
Tested vs ProducerLite (non-saturating teacher) and head-to-head vs run-2."""
import importlib.util, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anchor_eval as AE

# --- ProducerLite as a callable (stateful runtime, reset per game) ---
PLITE_DIR = os.path.join(HERE, "eval_pool", "producerlite_exp48")
sys.path.insert(0, PLITE_DIR)
_spec = importlib.util.spec_from_file_location("plite_main",
                                               os.path.join(PLITE_DIR, "main.py"))
PL = importlib.util.module_from_spec(_spec)
sys.modules["plite_main"] = PL
_spec.loader.exec_module(PL)


def plite_factory(seed):
    PL._RUNTIME.reset()
    return lambda obs, me: PL.agent({**dict(obs), "player": me})


class TempAgent(AE.RLAgent):
    """RLAgent with softmax temperature: logits/T then gumbel-max. T=0 -> greedy."""
    def __init__(self, params, temp=1.0, **kw):
        super().__init__(params, **kw)
        self.temp = temp

    def _sample(self, logits):
        if self.temp <= 1e-6:
            return logits.argmax(-1)
        g = self.rng.gumbel(size=logits.shape)
        return (logits / self.temp + g).argmax(-1)


OUT = os.path.join(HERE, "run_2_outputs", "run2_phase_2_outputs")
P2 = AE.load_params(os.path.join(OUT, "ckpt_phase2.pkl"))
R2 = AE.load_params(os.path.join(OUT, "ckpt_000890.pkl"))
TEMPS = [1.0, 0.5, 0.0]
GAMES = 20


def run(label, mk_subject, mk_opp, seed0):
    res = {0: [0, 0, 0], 1: [0, 0, 0]}
    fleets = []
    for g in range(GAMES):
        seat = g % 2
        seed = seed0 + g
        sub = mk_subject(seed)
        opp = mk_opp(seed)
        agents = [sub, opp] if seat == 0 else [opp, sub]
        rewards, _ = AE.play_game(seed, agents)
        r_s, r_o = rewards[seat], rewards[1 - seat]
        outcome = "tie" if r_s == r_o else "win" if r_s > r_o else "loss"
        res[seat][("win", "loss", "tie").index(outcome)] += 1
        fleets.append(sum(n for _, n, _ in sub.turn_log))     # total launches
    w = res[0][0]+res[1][0]; l = res[0][1]+res[1][1]; t = res[0][2]+res[1][2]
    print(f"  {label:<22} {w:>2}W {l:>2}L {t:>2}T  seat0 {res[0]} seat1 {res[1]}  "
          f"| mean launches/game {np.mean(fleets):.0f}", flush=True)
    return dict(W=w, L=l, seat0=res[0], seat1=res[1], launches=float(np.mean(fleets)))


print("\n=== phase2 vs ProducerLite, by temperature ===")
t0 = time.time()
for T in TEMPS:
    run(f"T={T}", lambda s, T=T: TempAgent(P2, temp=T, sample_seed=s),
        plite_factory, 40001)
print(f"  ({time.time()-t0:.0f}s)")

print("\n=== phase2 vs run-2 (head-to-head), by temperature ===")
for T in TEMPS:
    run(f"T={T}", lambda s, T=T: TempAgent(P2, temp=T, sample_seed=s),
        lambda s: AE.RLAgent(R2, sample_seed=s), 30001)
print("\ndone")
