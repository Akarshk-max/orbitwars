"""Forward + grad smoke for the two-stream edge-conditioned model_4p (FINAL spec).

Checks: output shapes, finiteness, target masking (self+inactive=NEG, HOLD valid),
Beta params >=1, value finite, gradients flow, batched_apply matches.
Run: python model_4p_smoke.py   (CPU fine)
"""
import numpy as np
import jax
import jax.numpy as jnp

import sim_jax as SJ
SJ.NUM_AGENTS = 4

import features_4p as F
import model_4p as M
from features import garrison_projection
from features_4p_smoke import build_state

K = 8                       # smoke fleet budget (trainer uses K_FLEET=128)


def main():
    planets = [
        (0, 0, 30.0, 50.0, 20.0, 2.0, False),
        (1, 1, 70.0, 50.0, 15.0, 1.0, False),
        (2, 2, 50.0, 80.0, 12.0, 1.0, True),
        (3, -1, 50.0, 20.0, 5.0, 1.0, False),
        (4, 0, 80.0, 75.0, 8.0, 2.0, True),
    ]
    fleets = [(1, 1, 0, 10.0, 6), (0, 0, 1, 7.0, 4), (1, 1, 0, 4.0, 8)]
    s = build_state(planets, fleets)
    o_traj, s_traj = garrison_projection(s)
    me = jnp.asarray(0, jnp.int32)
    pf, pm, ff, fm, nav, battle, fdest, fdbias = F._extract_one(s, me, o_traj, s_traj)
    ffk, fmk, fdk, fdbk = ff[:K], fm[:K], fdest[:K], fdbias[:K]

    params = M.init_params(jax.random.PRNGKey(0))
    n_params = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(params))

    tl, beta, vq = M.apply(params, pf, pm, ffk, fmk, nav, battle, fdk, fdbk)
    tl, beta, vq = np.array(tl), np.array(beta), np.array(vq)

    fails = []

    def chk(c, m):
        if not c:
            fails.append(m)

    P = SJ.MAX_P
    chk(tl.shape == (P, M.N_TARGET), f"target_logits shape {tl.shape}")
    chk(beta.shape == (P, 2), f"beta shape {beta.shape}")
    chk(vq.shape == (M.N_QUANT,), f"value shape {vq.shape}")
    chk(np.isfinite(beta).all() and np.isfinite(vq).all(), "beta/value non-finite")
    chk((beta >= 1.0 - 1e-5).all(), "beta params < 1 (softplus+1 broken)")

    # HOLD column finite for every source row; self & inactive targets = NEG
    chk(np.isfinite(tl[:, M.HOLD]).all(), "HOLD column has NEG")
    chk((np.diag(tl[:, :P]) <= M.NEG / 2).all(), "self-target not masked")
    inactive = ~np.array(pm)
    chk((tl[:, :P][:, inactive] <= M.NEG / 2).all(), "inactive targets not masked")
    # active non-self target is finite (e.g. source 0 -> target 1)
    chk(np.isfinite(tl[0, 1]), "active target (0->1) wrongly masked")

    # gradient flow
    def loss(p):
        a, b, v = M.apply(p, pf, pm, ffk, fmk, nav, battle, fdk, fdbk)
        return jax.nn.log_softmax(a, -1).sum() + b.sum() + (v ** 2).sum()

    g = jax.grad(loss)(params)
    leaves = jax.tree_util.tree_leaves(g)
    gnorm = float(jnp.sqrt(sum(jnp.sum(x * x) for x in leaves)))
    all_finite = all(bool(jnp.isfinite(x).all()) for x in leaves)
    chk(all_finite, "gradient has non-finite entries")
    chk(gnorm > 0, "gradient is exactly zero (no flow)")

    # batched_apply matches single
    pf2 = jnp.stack([pf, pf]); pm2 = jnp.stack([pm, pm])
    ff2 = jnp.stack([ffk, ffk]); fm2 = jnp.stack([fmk, fmk])
    nav2 = jnp.stack([nav, nav]); bat2 = jnp.stack([battle, battle])
    fd2 = jnp.stack([fdk, fdk]); fdb2 = jnp.stack([fdbk, fdbk])
    tlb, _, vqb = M.batched_apply(params, pf2, pm2, ff2, fm2, nav2, bat2, fd2, fdb2)
    chk(np.allclose(np.array(tlb[0]), tl, atol=1e-4), "batched != single (target)")
    chk(np.allclose(np.array(vqb[0]), vq, atol=1e-4), "batched != single (value)")

    print("MODEL_4P SMOKE (two-stream edge-conditioned, NUM_AGENTS=4)")
    if fails:
        for f in fails:
            print("  FAIL", f)
        print("\nRESULT: FAIL")
    else:
        print(f"  params {n_params/1e6:.2f}M | value q[min,max]=[{vq.min():.2f},{vq.max():.2f}]"
              f" | beta[min]={beta.min():.2f} | grad_norm {gnorm:.3f}")
        print("  shapes / finite / target masking / Beta>=1            OK")
        print("  gradient flow + batched==single                       OK")
        print("\nRESULT: PASS")


if __name__ == "__main__":
    main()
