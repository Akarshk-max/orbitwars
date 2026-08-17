"""Speed benchmark: float32, B parallel games, T steps, fully jit+scanned.

Reports SPS = (B * T) / wall_seconds — environment ticks per second, the metric
the forum quotes (~10k SPS on GPU was their bar; that included the policy, we're
timing the env alone here). On CPU locally this is a sanity/relative number;
the real figure comes from running this on the Kaggle GPU.
"""
import time
import argparse
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

import sim_jax as SJ


def make_batch(bank, idx, max_speed=6.0):
    B = len(idx)
    g = lambda k, dt: jnp.asarray(bank[k][idx], dt)
    zf = jnp.zeros((B, SJ.MAX_F), jnp.float32)
    state = SJ.EnvState(
        p_id=g("p_id", jnp.int32), p_owner=g("p_owner", jnp.int32),
        p_x=g("p_x", jnp.float32), p_y=g("p_y", jnp.float32), p_r=g("p_r", jnp.float32),
        p_ships=g("p_ships", jnp.float32), p_prod=g("p_prod", jnp.float32),
        p_active=g("p_active", bool), p_orb_r=g("p_orb_r", jnp.float32),
        p_init_a=g("p_init_a", jnp.float32), p_rot=g("p_rot", bool),
        f_owner=jnp.full((B, SJ.MAX_F), -1, jnp.int32),
        f_x=zf, f_y=zf, f_angle=zf, f_from=jnp.full((B, SJ.MAX_F), -1, jnp.int32),
        f_ships=zf, f_active=jnp.zeros((B, SJ.MAX_F), bool),
        step=jnp.zeros(B, jnp.int32),
        ang_vel=g("ang_vel", jnp.float32), max_speed=jnp.full(B, max_speed, jnp.float32),
    )
    cs = SJ.CometSched(
        spawn=g("cs_spawn", bool), birth=g("cs_birth", jnp.float32),
        move=g("cs_move", bool), sx=g("cs_sx", jnp.float32), sy=g("cs_sy", jnp.float32),
        check=g("cs_check", bool), expire=g("cs_expire", bool),
    )
    return state, cs


def build_rollout(B, T):
    vstep = jax.vmap(SJ.step, in_axes=(0, 0, 0, 0))

    def rollout(state, cs, key):
        def body(carry, _):
            st, k = carry
            k, k1 = jax.random.split(k)
            angle = jax.random.uniform(k1, (B, SJ.MAX_P)) * (2 * np.pi)
            owned = st.p_active & (st.p_owner != -1) & (st.p_ships > 4)
            ships = jnp.where(owned, jnp.floor(st.p_ships * 0.5), 0.0).astype(jnp.float32)
            st = vstep(st, angle, ships, cs)
            return (st, k), None
        (state, _), _ = lax.scan(body, (state, key), None, length=T)
        return state

    return jax.jit(rollout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2048, help="parallel games")
    ap.add_argument("--T", type=int, default=256, help="steps per game")
    args = ap.parse_args()

    bank = dict(np.load("map_bank.npz"))
    N = bank["ang_vel"].shape[0]
    idx = np.arange(args.B) % N  # reuse maps if B > bank size

    print(f"backend: {jax.default_backend()} | devices: {jax.devices()}")
    print(f"B={args.B} parallel games, T={args.T} steps, MAX_P={SJ.MAX_P}, MAX_F={SJ.MAX_F}")

    state, cs = make_batch(bank, idx)
    rollout = build_rollout(args.B, args.T)
    key = jax.random.PRNGKey(0)

    t0 = time.time()
    out = rollout(state, cs, key)
    jax.block_until_ready(out)
    compile_t = time.time() - t0
    print(f"compile + first run: {compile_t:.2f}s")

    # timed runs (compiled)
    times = []
    for r in range(3):
        key, k = jax.random.split(key)
        t0 = time.time()
        out = rollout(state, cs, k)
        jax.block_until_ready(out)
        times.append(time.time() - t0)
    best = min(times)
    sps = args.B * args.T / best
    print(f"steady-state: {best*1000:.1f} ms/rollout  ->  {sps:,.0f} env-steps/sec")
    own = jax.device_get(out.p_owner)
    print(f"sanity: mean planets owned by p0 at end = "
          f"{float((own == 0).sum(1).mean()):.1f}")


if __name__ == "__main__":
    main()
