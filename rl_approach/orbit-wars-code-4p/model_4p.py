"""4-player entity-transformer policy/value network (raw JAX, no Flax).

Implements the judgement layer of DESIGN_4p_v2.md. Two factual operators feed it
(features_4p.py); the network owns ALL judgement.

Architecture:
  planet (41) ─Linear→ D ┐                      type emb (planet/comet/fleet)
  fleet  (19) ─Linear→ D ┤→ concat tokens (N = MAX_P + K_FLEET) ──┐
                          │  + active mask                          │
  RELATIONAL 48×48×6 ─MLP→ 48×48×H  (per-head EDGE BIAS) ───────────┤
                          ▼  L=5 pre-LN blocks, edge bias added to the
                             planet↔planet attention logits at EVERY layer
                             (Graphormer-style: attn[i,j] += b_h(R_ij))
                    final LayerNorm
                     /            \
   POINTER TARGET head: logit(i→j) = q_i·k_j/√D + w_a·R[i,j]   (col 48 = HOLD)
   FRACTION head (10 bins)                          (independent per-planet head —
                                                     can already co-fire; the
                                                     autoregressive joint head is
                                                     the gated v1.1 escalation)
   masked mean-pool → DISTRIBUTIONAL VALUE head (N_QUANT quantiles of placement
                                                 return)

v1 notes:
  - The relational tensor R drives BOTH the trunk edge bias (learned MLP→per-head)
    and the action target logit (linear w_a). Its mine-rows ARE the action menu.
  - Targets are masked to active NON-COMET planets (comets observable but not
    targetable in v1); the diagonal (self) is always masked; HOLD always valid.
  - The fleet→target explicit edge bias (DESIGN §5.2) is DEFERRED: in-flight fleet
    threat is already routed into each planet's committed-state trajectory, so the
    planet token carries it without extra plumbing.
  - Source masking (only my non-comet planets fire) is applied by the PPO loop.
"""
import jax
import jax.numpy as jnp

import sim_jax as SJ
import features_4p as F

D = 256          # embedding dim
H = 8            # attention heads
HD = D // H
L = 5            # transformer layers (multi-front geometry is a 2-3 hop pattern)
RD = 32          # relational MLP hidden width
N_EDGE = F.N_EDGE        # 6
N_QUANT = 32     # distributional value: number of quantiles
HOLD = SJ.MAX_P
N_TARGET = SJ.MAX_P + 1
N_FRACTION = 10
N_TYPE = 2       # 0 planet, 1 fleet  (comets are not tokens in v1)
NEG = -1e9
SQRT2 = 1.4142135623730951

# all planet tokens share type 0 (comets are masked out, never tokens in v1)
_PLANET_TYPE = jnp.zeros(SJ.MAX_P, jnp.int32)                   # (MAX_P,)
# midpoint quantile targets tau_i = (i+0.5)/N_QUANT  (used by the train loss)
QUANTILE_TAUS = (jnp.arange(N_QUANT) + 0.5) / N_QUANT


# ---------------------------------------------------------------- init
def _lin(key, fan_in, fan_out, gain=1.0):
    w = jax.nn.initializers.orthogonal(gain)(key, (fan_in, fan_out))
    return {"w": w, "b": jnp.zeros((fan_out,))}


def _ln():
    return {"s": jnp.ones((D,)), "b": jnp.zeros((D,))}


def init_params(key):
    keys = jax.random.split(key, 12 + L)
    p = {
        "proj_p": _lin(keys[0], F.PLANET_FEAT_DIM, D),
        "proj_f": _lin(keys[1], F.FLEET_FEAT_DIM, D),
        "type_emb": 0.02 * jax.random.normal(keys[8], (N_TYPE, D)),
        # relational edge-bias MLP: 6 -> RD -> H (one structural bias per head)
        "rel_w1": _lin(keys[9], N_EDGE, RD, gain=SQRT2),
        "rel_w2": _lin(keys[11], RD, H),
        "layers": [],
        "ln_final": _ln(),
        # pointer target head
        "ptr_q": _lin(keys[2], D, D, gain=0.01),
        "ptr_k": _lin(keys[3], D, D),
        "w_action": {"w": jnp.zeros((N_EDGE, 1)), "b": jnp.zeros((1,))},
        "head_hold": _lin(keys[4], D, 1, gain=0.01),
        "head_fraction": _lin(keys[5], D, N_FRACTION, gain=0.01),
        # distributional value head
        "value_h": _lin(keys[6], D, D, gain=SQRT2),
        "value_o": _lin(keys[7], D, N_QUANT),
    }
    for i in range(L):
        lk = jax.random.split(keys[12 + i], 6)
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


def _attn(lp, x, key_mask, bias):
    """x:(N,D) self-attention. bias:(H,N,N) additive structural bias. Masks
    out inactive KEYS."""
    N = x.shape[0]
    q = _affine(lp["wq"], x).reshape(N, H, HD)
    k = _affine(lp["wk"], x).reshape(N, H, HD)
    v = _affine(lp["wv"], x).reshape(N, H, HD)
    scores = jnp.einsum("qhd,khd->hqk", q, k) / jnp.sqrt(HD) + bias
    scores = scores + jnp.where(key_mask[None, None, :], 0.0, NEG)
    attn = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("hqk,khd->qhd", attn, v).reshape(N, D)
    return _affine(lp["wo"], out)


def _block(lp, x, mask, bias):
    x = x + _attn(lp, _layernorm(x, lp["ln1"]), mask, bias)
    h = _layernorm(x, lp["ln2"])
    h = jax.nn.relu(_affine(lp["w1"], h)) @ lp["w2"]["w"] + lp["w2"]["b"]
    return x + h


def _edge_bias(params, edge, N):
    """Relational tensor (MAX_P,MAX_P,6) -> per-head bias placed into the
    planet↔planet sub-block of an (H,N,N) additive attention bias."""
    pp = jax.nn.relu(_affine(params["rel_w1"], edge))      # (MAX_P,MAX_P,RD)
    pp = _affine(params["rel_w2"], pp)                     # (MAX_P,MAX_P,H)
    pp = jnp.transpose(pp, (2, 0, 1))                      # (H,MAX_P,MAX_P)
    bias = jnp.zeros((H, N, N), pp.dtype)
    return bias.at[:, :SJ.MAX_P, :SJ.MAX_P].set(pp)


# ---------------------------------------------------------------- heads
def _target_head(params, planet_tok, pm, edge):
    """logit(i→j) = q_i·k_j/√D + w_a·R[i,j]; col MAX_P = HOLD. Targets masked to
    active NON-COMET planets; self always masked; HOLD always valid."""
    q = _affine(params["ptr_q"], planet_tok)
    k = _affine(params["ptr_k"], planet_tok)
    tgt = q @ k.T / jnp.sqrt(D * 1.0)
    tgt = tgt + (edge @ params["w_action"]["w"])[..., 0] + params["w_action"]["b"]
    hold = _affine(params["head_hold"], planet_tok)
    logits = jnp.concatenate([tgt, hold], axis=1)          # (MAX_P, N_TARGET)

    am = pm & F.NON_COMET                                  # targetable planets
    valid = jnp.broadcast_to(am[None, :], (SJ.MAX_P, SJ.MAX_P))
    valid = valid & ~jnp.eye(SJ.MAX_P, dtype=bool)
    valid = jnp.concatenate([valid, jnp.ones((SJ.MAX_P, 1), bool)], axis=1)
    return jnp.where(valid, logits, NEG)


def apply(params, pf, pm, ff, fm, edge):
    """Single game. pf:(MAX_P,41) pm:(MAX_P,) ff:(K,19) fm:(K,) edge:(MAX_P,MAX_P,6).
    Returns target_logits (MAX_P,N_TARGET), fraction_logits (MAX_P,N_FRACTION),
    value_quantiles (N_QUANT,)."""
    K = ff.shape[0]
    N = SJ.MAX_P + K
    pt = _affine(params["proj_p"], pf)
    ftk = _affine(params["proj_f"], ff)
    tokens = jnp.concatenate([pt, ftk], axis=0)            # (N, D)
    mask = jnp.concatenate([pm, fm], axis=0)

    # type embedding (planet / comet / fleet)
    type_ids = jnp.concatenate([_PLANET_TYPE, jnp.full((K,), 1, jnp.int32)])
    tokens = tokens + params["type_emb"][type_ids]

    bias = _edge_bias(params, edge, N)                     # Graphormer, every layer
    for lp in params["layers"]:
        tokens = _block(lp, tokens, mask, bias)
    tokens = _layernorm(tokens, params["ln_final"])

    planet_tok = tokens[:SJ.MAX_P]
    target_logits = _target_head(params, planet_tok, pm, edge)
    fraction_logits = _affine(params["head_fraction"], planet_tok)

    msum = jnp.maximum(mask.sum(), 1.0)
    pooled = (tokens * mask[:, None]).sum(0) / msum
    value_q = _affine(params["value_o"], jax.nn.relu(_affine(params["value_h"], pooled)))
    return target_logits, fraction_logits, value_q        # value_q: (N_QUANT,)


def batched_apply(params, pf, pm, ff, fm, edge):
    return jax.vmap(lambda a, b, c, d, e: apply(params, a, b, c, d, e))(
        pf, pm, ff, fm, edge)
