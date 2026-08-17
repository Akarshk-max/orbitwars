"""Entity-transformer policy/value network in raw JAX (no Flax — every matmul
visible). Single-game `apply`; vmap it over the batch (or use `batched_apply`).

Architecture (v2 — deeper trunk + pointer target head):

  planet feats ─Linear→ D ┐
  fleet  feats ─Linear→ D ┤→ concat tokens (N=MAX_P+MAX_F, D)
                          │  + active mask → L=3 pre-LN transformer blocks
                          ▼     (masked attention, 4*D FFN)
                    final LayerNorm
                     /            \
  planet tokens → POINTER TARGET head:
                    logit(i→j) = q_i·k_j/√D + w_e·E[i,j]    (49th col = HOLD)
                → FRACTION head (10 logits: 10/20/.../100% of available ships)
  masked mean-pool → VALUE head (MLP D→D→1)

The pointer head scores target j by CONTENT (its token), not by slot index,
so the same weights generalize across maps. `edge` is the precomputed pair
physics tensor (MAX_P, MAX_P, N_EDGE) — travel turns, capture cost,
affordable, sun-blocked — injected directly into the i→j logit. Pass
edge=None to run without it until features.py provides it (w_edge is
zero-init, so edge starts neutral and its influence is learned).

Masking: attention ignores inactive tokens; target logits are masked to
active planets + HOLD, and the diagonal (self-target) is always masked —
targeting OTHER own planets stays legal (reinforcement). SOURCE masking
(only my planets act) is applied by the PPO loop, and the fraction head's
log-prob/entropy must be excluded by the loop whenever the sampled target
is HOLD.

Init follows PPO practice (37-details): orthogonal everywhere, gain √2 on
ReLU layers, policy outputs scaled 0.01 (near-uniform initial policy),
value output gain 1.0.
"""
import jax
import jax.numpy as jnp

import sim_jax as SJ
import features as F

D = 64           # embedding dim
H = 4            # attention heads
HD = D // H
L = 3            # transformer layers (run 2 reverted 5 -> 3: capacity was
                 # never the measured bottleneck and the SPS cost is constant)
N_EDGE = 4       # pair-physics features per (src, tgt) edge
HOLD = SJ.MAX_P  # target index meaning "do nothing"
N_TARGET = SJ.MAX_P + 1
N_FRACTION = 10  # bins: 10%, 20%, ..., 100% — fraction = (bin_index + 1) / 10
NEG = -1e9
SQRT2 = 1.4142135623730951


# ---------------------------------------------------------------- init
def _lin(key, fan_in, fan_out, gain=1.0):
    w = jax.nn.initializers.orthogonal(gain)(key, (fan_in, fan_out))
    return {"w": w, "b": jnp.zeros((fan_out,))}


def _ln():
    return {"s": jnp.ones((D,)), "b": jnp.zeros((D,))}


def init_params(key):
    keys = jax.random.split(key, 10 + L)
    p = {
        # token embeddings
        "proj_p": _lin(keys[0], F.PLANET_FEAT_DIM, D),
        "proj_f": _lin(keys[1], F.FLEET_FEAT_DIM, D),
        # trunk
        "layers": [],
        "ln_final": _ln(),
        # pointer target head: q from source token, k from target token
        "ptr_q": _lin(keys[2], D, D, gain=0.01),
        "ptr_k": _lin(keys[3], D, D),
        "w_edge": {"w": jnp.zeros((N_EDGE, 1)), "b": jnp.zeros((1,))},
        "head_hold": _lin(keys[4], D, 1, gain=0.01),
        # fraction head
        "head_fraction": _lin(keys[5], D, N_FRACTION, gain=0.01),
        # value head (small MLP)
        "value_h": _lin(keys[6], D, D, gain=SQRT2),
        "value_o": _lin(keys[7], D, 1),
    }
    for i in range(L):
        lk = jax.random.split(keys[10 + i], 6)
        p["layers"].append({
            "wq": _lin(lk[0], D, D), "wk": _lin(lk[1], D, D),
            "wv": _lin(lk[2], D, D), "wo": _lin(lk[3], D, D),
            "w1": _lin(lk[4], D, 4 * D, gain=SQRT2), "w2": _lin(lk[5], 4 * D, D),
            "ln1": _ln(), "ln2": _ln(),
        })
    return p


# ---------------------------------------------------------------- trunk
def _affine(p, x):
    return x @ p["w"] + p["b"]


def _layernorm(x, p, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * p["s"] + p["b"]


def _attn(lp, x, key_mask):
    """x:(N,D) self-attention, masking out inactive KEYS. Returns (N,D)."""
    N = x.shape[0]
    q = _affine(lp["wq"], x).reshape(N, H, HD)
    k = _affine(lp["wk"], x).reshape(N, H, HD)
    v = _affine(lp["wv"], x).reshape(N, H, HD)
    scores = jnp.einsum("qhd,khd->hqk", q, k) / jnp.sqrt(HD)
    scores = scores + jnp.where(key_mask[None, None, :], 0.0, NEG)
    attn = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("hqk,khd->qhd", attn, v).reshape(N, D)
    return _affine(lp["wo"], out)


def _block(lp, x, mask):
    x = x + _attn(lp, _layernorm(x, lp["ln1"]), mask)
    h = _layernorm(x, lp["ln2"])
    h = jax.nn.relu(_affine(lp["w1"], h)) @ lp["w2"]["w"] + lp["w2"]["b"]
    return x + h


# ---------------------------------------------------------------- heads
def _target_head(params, planet_tok, pm, edge):
    """Pointer scores: logit(i→j) = q_i·k_j/√D + w_e·E[i,j]; col 48 = HOLD.
    Returns (MAX_P, N_TARGET)."""
    q = _affine(params["ptr_q"], planet_tok)          # (MAX_P, D)
    k = _affine(params["ptr_k"], planet_tok)          # (MAX_P, D)
    tgt = q @ k.T / jnp.sqrt(D * 1.0)                 # (MAX_P, MAX_P)
    if edge is not None:
        tgt = tgt + (edge @ params["w_edge"]["w"])[..., 0] + params["w_edge"]["b"]
    hold = _affine(params["head_hold"], planet_tok)   # (MAX_P, 1)
    logits = jnp.concatenate([tgt, hold], axis=1)     # (MAX_P, N_TARGET)

    # valid targets: active planets, never self; HOLD always valid
    valid = jnp.broadcast_to(pm[None, :], (SJ.MAX_P, SJ.MAX_P))
    valid = valid & ~jnp.eye(SJ.MAX_P, dtype=bool)
    valid = jnp.concatenate([valid, jnp.ones((SJ.MAX_P, 1), bool)], axis=1)
    return jnp.where(valid, logits, NEG)


def apply(params, pf, pm, ff, fm, edge=None):
    """Single game. pf:(MAX_P,Fp) pm:(MAX_P,) ff:(MAX_F,Ff) fm:(MAX_F,)
    edge:(MAX_P,MAX_P,N_EDGE) or None.
    Returns target_logits (MAX_P, N_TARGET), fraction_logits (MAX_P, 4), value ()."""
    pt = _affine(params["proj_p"], pf)            # (MAX_P, D)
    ftk = _affine(params["proj_f"], ff)           # (MAX_F, D)
    tokens = jnp.concatenate([pt, ftk], axis=0)   # (N, D)
    mask = jnp.concatenate([pm, fm], axis=0)      # (N,)

    for lp in params["layers"]:
        tokens = _block(lp, tokens, mask)
    tokens = _layernorm(tokens, params["ln_final"])

    planet_tok = tokens[:SJ.MAX_P]                # (MAX_P, D)

    target_logits = _target_head(params, planet_tok, pm, edge)
    fraction_logits = _affine(params["head_fraction"], planet_tok)  # (MAX_P, 4)

    # value: mean-pool over ACTIVE tokens, small MLP
    msum = jnp.maximum(mask.sum(), 1.0)
    pooled = (tokens * mask[:, None]).sum(0) / msum
    value = _affine(params["value_o"], jax.nn.relu(_affine(params["value_h"], pooled)))[0]
    return target_logits, fraction_logits, value


def batched_apply(params, pf, pm, ff, fm, edge=None):
    """vmap apply over a batch (leading dim B)."""
    if edge is None:
        return jax.vmap(lambda a, b, c, d: apply(params, a, b, c, d))(pf, pm, ff, fm)
    return jax.vmap(lambda a, b, c, d, e: apply(params, a, b, c, d, e))(pf, pm, ff, fm, edge)
