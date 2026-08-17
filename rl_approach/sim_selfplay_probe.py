"""Measure self-play episode length + seat-0 win rate IN THE FAST SIM using
train.py's own rollout path (policy_logits/sample/merge/step/outcome) with the
trained checkpoint. Resolves the discrepancy: metrics.jsonl implies ~24-step
self-play episodes, but the same checkpoint vs itself in the REAL engine runs
~155 steps."""
import pickle
import sys

import numpy as np
import jax
import jax.numpy as jnp

import train as T
import sim_jax as SJ
import actions as A

B = int(sys.argv[1]) if len(sys.argv) > 1 else 32
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 500

bank = T.load_bank("map_bank.npz")
midx = jnp.arange(B) % bank["p_active"].shape[0]
S0 = T.reset_states(bank, midx)
cs = T.reset_sched(bank, midx)

with open("ckpt_000880.pkl", "rb") as fh:
    params = jax.tree_util.tree_map(jnp.asarray, pickle.load(fh)["params"])


@jax.jit
def tick(state, rng):
    rng, k0, k1 = jax.random.split(rng, 3)
    tl0, fl0, _, _ = T.policy_logits(params, state, 0)
    t0, f0 = T.sample(k0, tl0, fl0)
    tl1, fl1, _, _ = T.policy_logits(params, state, 1)
    t1, f1 = T.sample(k1, tl1, fl1)
    ang, shp = jax.vmap(A.merge)(state, t0, f0, t1, f1)
    nxt = jax.vmap(SJ.step)(state, ang, shp, cs)
    done, _, winner = jax.vmap(SJ.outcome)(nxt)
    return T.tree_where(done, S0, nxt), rng, done, winner


state, rng = S0, jax.random.PRNGKey(42)
ep_len = np.zeros(B, int)
lens, winners = [], []
for t in range(STEPS):
    state, rng, done, winner = tick(state, rng)
    done, winner = np.asarray(done), np.asarray(winner)
    ep_len += 1
    for i in np.where(done)[0]:
        lens.append(int(ep_len[i]))
        winners.append(int(winner[i]))
        ep_len[i] = 0

lens, winners = np.array(lens), np.array(winners)
print(f"{len(lens)} episodes in {STEPS} sim steps x {B} envs")
if len(lens):
    print(f"ep_len: mean {lens.mean():.0f} median {np.median(lens):.0f} "
          f"min {lens.min()} max {lens.max()}")
    print(f"winner: seat0 {(winners == 0).mean():.2f} "
          f"seat1 {(winners == 1).mean():.2f} tie {(winners == -1).mean():.2f}")
