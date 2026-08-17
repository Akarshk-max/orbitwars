"""Measure peak (temp) memory of grad(batched_apply) to verify remat bites.
Compile-only (no execution) via memory_analysis()."""
import jax
import jax.numpy as jnp

import sim_jax as SJ
SJ.NUM_AGENTS = 4
import features_4p as F
import model_4p as M

mb, P, K = 32, SJ.MAX_P, 128
params = M.init_params(jax.random.PRNGKey(0))
pf = jnp.zeros((mb, P, F.PLANET_FEAT_DIM)); pm = jnp.ones((mb, P), bool)
ff = jnp.zeros((mb, K, F.FLEET_FEAT_DIM)); fm = jnp.ones((mb, K), bool)
nav = jnp.zeros((mb, P, P, F.N_NAV_EDGE)); bat = jnp.zeros((mb, P, P, F.N_BATTLE_EDGE))
fd = jnp.zeros((mb, K), jnp.int32); fdb = jnp.zeros((mb, K, F.N_FLEET_BIAS))


def loss(p):
    tl, beta, vq = M.batched_apply(p, pf, pm, ff, fm, nav, bat, fd, fdb)
    return (vq ** 2).sum() + tl.sum() + beta.sum()


c = jax.jit(jax.grad(loss)).lower(params).compile()
ma = c.memory_analysis()
print(f"mb={mb}  ONE seat  grad(batched_apply)")
print(f"  temp   : {ma.temp_size_in_bytes/1e9:.3f} GB")
print(f"  args   : {ma.argument_size_in_bytes/1e9:.3f} GB")
print(f"  output : {ma.output_size_in_bytes/1e9:.3f} GB")
print(f"  => per game-per-seat temp: {ma.temp_size_in_bytes/mb/1e6:.1f} MB")
print(f"  => x4 seats (loss_fn) ~   : {4*ma.temp_size_in_bytes/1e9:.2f} GB")
