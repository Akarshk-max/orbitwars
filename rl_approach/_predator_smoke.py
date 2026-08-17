"""Smoke test for the 5 new exploiters.

(A) JAX path: step a batch of real maps to midgame under floor-vs-floor, then
    run each new policy via scripted_actions (the exact training path, vmapped)
    and confirm it traces, has the right shapes/dtypes, and actually fires.
(B) Engine path: play each numpy twin vs `rush` in the real orbit_wars engine
    (2 games, seat-swapped) to confirm legal moves + basic competence.
"""
import numpy as np
import jax
import jax.numpy as jnp

import sim_jax as SJ
import actions as A
import model as M
import train as T

NEW = [(4, "sniper"), (5, "vulture"), (6, "hoarder"),
       (7, "comet"), (8, "expander")]


def jax_smoke(steps=60, B=4):
    bank = T.load_bank("map_bank_eval.npz")
    midx = jnp.arange(B)
    st = T.reset_states(bank, midx)
    cs = T.reset_sched(bank, midx)
    me0 = jnp.zeros(B, jnp.int32)
    me1 = jnp.ones(B, jnp.int32)
    step = jax.jit(lambda s: s)  # noop to force device
    for _ in range(steps):
        t0, f0 = T.scripted_actions(3, st, me0)
        t1, f1 = T.scripted_actions(3, st, me1)
        ang, shp = jax.vmap(A.merge)(st, t0, f0, t1, f1)
        st = jax.vmap(SJ.step)(st, ang, shp, cs)
    owned = int((st.p_active & (st.p_owner >= 0)).sum())
    print(f"[JAX] midgame after {steps} steps: {owned} owned-planet slots "
          f"across {B} maps, step={int(st.step[0])}")
    for kind, name in NEW:
        t, f = T.scripted_actions(kind, st, me0)
        assert t.shape == (B, SJ.MAX_P), f"{name} target shape {t.shape}"
        assert f.shape == (B, SJ.MAX_P), f"{name} frac shape {f.shape}"
        fires = int((t != M.HOLD).sum())
        print(f"  [JAX] {name:9s} fires={fires:3d}  frac_bins="
              f"{sorted(set(np.asarray(f[t != M.HOLD]).tolist()))}")
    print("[JAX] all 5 policies trace + run under vmap OK\n")


def engine_smoke(games=2):
    from kaggle_environments import make
    from predator_agents import predator_agent

    def mk(name):
        return lambda obs: predator_agent(obs, name)

    rush = mk("rush")
    for _, name in NEW:
        bot = mk(name)
        rec = []
        for g in range(games):
            seat = g % 2
            agents = [bot, rush] if seat == 0 else [rush, bot]
            env = make("orbit_wars", configuration={"seed": 80001 + g},
                       debug=False)
            env.run(agents)
            rewards = [s["reward"] for s in env.state]
            statuses = [s["status"] for s in env.state]
            steps = env.steps[-1][0]["observation"]["step"]
            r = rewards[seat]
            out = "W" if r > rewards[1 - seat] else \
                  "L" if r < rewards[1 - seat] else "T"
            rec.append(out)
            assert statuses[seat] == "DONE", f"{name} status {statuses}"
        print(f"  [engine] {name:9s} vs rush: {''.join(rec)} "
              f"(last {steps} steps, status {statuses})")
    print("[engine] all 5 numpy twins run clean in the real engine\n")


if __name__ == "__main__":
    jax_smoke()
    engine_smoke(games=4)
    print("PREDATOR SMOKE PASSED")
