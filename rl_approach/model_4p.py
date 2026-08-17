"""4-player TWO-STREAM EDGE-CONDITIONED transformer (raw JAX) — FINAL spec.

A navigation (source-centric, dense) and a battle (destination-centric, sparse)
planet<->planet stream, each EDGE-CONDITIONED (the edge modulates the KEY and the
VALUE, not just an additive bias), fused PER-PLANET by a learned gate, then a
full-token mixing block (fleets attend planets via a cheap fleet->dest bias) and
an FFN. L pre-norm layers; CLS-pooled distributional value; per-planet pointer
action head over the nav mine-rows + Beta fraction sizing.

  planet(44) -lin-> D ┐                    fleet(14) -lin-> D ┐   cls(learned) ┐
                      │ per layer:                            │                │
   ┌──────────────────┴───────────────────────────────────────────────────────┘
   1. dual-stream edge-cond attention over the 48 PLANET tokens:
        K'_ij = K_j + W_e·E[i,j] ; V'_ij = V_j + W_v·E[i,j]
        logit_ij = Q_i·K'_ij/√d + b_head(E[i,j]) ; out_i = Σ_j softmax_j · V'_ij
      nav uses nav_edge (i=source); battle uses battle_edge (i=destination).
      gate α_i = σ(W_f·[out^bat_i ; out^nav_i]) ; planet += α⊙bat + (1−α)⊙nav
   2. full-token standard attention [planets|fleets|cls] + fleet->dest bias
   3. FFN (GELU, 4×), pre-norm residual throughout
   -> action: pointer(my planets' nav-rows) + Beta(α,β) ; value: CLS -> 32 quantiles

MEMORY DISCIPLINE (non-negotiable, §6): edge-conditioning (W_e/W_v·E producing
(P,P,·) tensors) runs over the 48-PLANET block ONLY. Fleets get the cheap scalar
fleet->dest bias, never edge-conditioned Q/K/V. NOTE: the (P,P,H,HD) edge tensors
are O(48²·d) PER GAME; under a batch B they scale ×B — keep the training batch
modest (or bf16) so they fit. Source masking is applied by the PPO loop.

REQUIRES SJ.NUM_AGENTS == 4 (set before import, like features_4p).
"""
import jax
import jax.numpy as jnp

import sim_jax as SJ
import features_4p as F

D = 128                       # was 256 (smaller/faster; A/B-able via --model-d)
H = 8
HD = D // H
L = 3                         # was 5 (--model-l to override)
FF = 2 * D                    # FFN expansion (was 4*D; 2x is plenty for a 48-planet board)
N_NAV = F.N_NAV_EDGE          # 7
N_BAT = F.N_BATTLE_EDGE       # 7
N_FBIAS = F.N_FLEET_BIAS      # 3
N_QUANT = 32
HOLD = SJ.MAX_P
N_TARGET = SJ.MAX_P + 1
NEG = -1e9
SQRT2 = 1.4142135623730951

QUANTILE_TAUS = (jnp.arange(N_QUANT) + 0.5) / N_QUANT
_gelu = jax.nn.gelu
_F32 = jnp.float32

# Compute dtype for the TRUNK matmuls only. Mixed precision = bf16 trunk +
# fp32 master weights + fp32 LayerNorm/softmax/heads/loss (set via configure).
# Default fp32 -> bit-identical to the original (parity/numpy port unaffected).
CDT = jnp.float32


def configure(d=None, h=None, l=None, ff_mult=None, bf16=None):
    """Override architecture dims / compute dtype BEFORE init_params/apply (like
    SJ.NUM_AGENTS). All functions read these module globals at call time, so a
    one-time set here reshapes the whole model. The numpy port reads FF from the
    weights (FF changes need no port edit); D/H/L changes do. bf16 only changes
    the TRUNK compute dtype — params stay fp32, so saved weights/inference are
    fp32 regardless."""
    global D, H, HD, L, FF, CDT
    if d is not None: D = d
    if h is not None: H = h
    if l is not None: L = l
    HD = D // H
    FF = int((ff_mult if ff_mult is not None else FF / D) * D)
    if bf16 is not None: CDT = jnp.bfloat16 if bf16 else jnp.float32
    assert D % H == 0, f"D={D} not divisible by H={H}"


# ---------------------------------------------------------------- init
def _lin(key, fi, fo, gain=1.0, bias=True):
    w = jax.nn.initializers.orthogonal(gain)(key, (fi, fo))
    return {"w": w, "b": jnp.zeros((fo,))} if bias else {"w": w}


def _ln():
    return {"s": jnp.ones((D,)), "b": jnp.zeros((D,))}


def _edge_params(key, C):
    ks = jax.random.split(key, 7)
    return {
        "wq": _lin(ks[0], D, D), "wk": _lin(ks[1], D, D),
        "wv": _lin(ks[2], D, D), "wo": _lin(ks[3], D, D),
        "we": {"w": 0.1 * jax.random.normal(ks[4], (C, D))},       # edge->key mod
        "wve": {"w": 0.1 * jax.random.normal(ks[5], (C, D))},      # edge->value mod
        "wb": {"w": jnp.zeros((C, H))},                            # edge->per-head bias
    }


def _layer_params(key):
    ks = jax.random.split(key, 9)
    return {
        "nav": _edge_params(ks[0], N_NAV),
        "bat": _edge_params(ks[1], N_BAT),
        "gate": _lin(ks[2], 2 * D, D),
        "ln_p": _ln(),
        # full-token cross attention
        "cq": _lin(ks[3], D, D), "ck": _lin(ks[4], D, D),
        "cv": _lin(ks[5], D, D), "co": _lin(ks[6], D, D),
        "wfb": {"w": jnp.zeros((N_FBIAS, H))},                     # fleet->dest bias
        "ln_x": _ln(),
        # FFN
        "w1": _lin(ks[7], D, FF, gain=SQRT2), "w2": _lin(ks[8], FF, D),
        "ln_ff": _ln(),
    }


def init_params(key):
    ks = jax.random.split(key, 10 + L)
    p = {
        "proj_p": _lin(ks[0], F.PLANET_FEAT_DIM, D),
        "proj_f": _lin(ks[1], F.FLEET_FEAT_DIM, D),
        "type_emb": 0.02 * jax.random.normal(ks[2], (2, D)),       # planet, fleet
        "cls": 0.02 * jax.random.normal(ks[3], (D,)),
        "ln_final": _ln(),
        # layers stacked (leading dim L) so the trunk is a remat'd lax.scan
        "layers": jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs), *[_layer_params(ks[10 + i]) for i in range(L)]),
        # action heads
        "ptr_q": _lin(ks[4], D, D, gain=0.01), "ptr_k": _lin(ks[5], D, D),
        "w_nav": {"w": jnp.zeros((N_NAV, 1)), "b": jnp.zeros((1,))},
        "head_hold": _lin(ks[6], D, 1, gain=0.01),
        "head_beta": _lin(ks[7], D, 2, gain=0.01),                 # -> softplus+1 (alpha,beta)
        # value head
        "value_h": _lin(ks[8], D, D, gain=SQRT2),
        "value_o": _lin(ks[9], D, N_QUANT),
    }
    return p


# ---------------------------------------------------------------- ops
def _aff(p, x):
    """TRUNK affine in compute dtype CDT (bf16 under mixed precision).
    Weights are fp32 masters cast to CDT at compute time."""
    return x.astype(CDT) @ p["w"].astype(CDT) + p["b"].astype(CDT)


def _aff32(p, x):
    """fp32 affine for the action/value HEADS (kept full precision)."""
    return x.astype(_F32) @ p["w"].astype(_F32) + p["b"].astype(_F32)


def _ln_apply(x, p, eps=1e-5):
    """LayerNorm computed in fp32 (statistics are precision-sensitive), result
    cast back to x's dtype."""
    xf = x.astype(_F32)
    mu = xf.mean(-1, keepdims=True)
    var = xf.var(-1, keepdims=True)
    out = (xf - mu) / jnp.sqrt(var + eps) * p["s"].astype(_F32) + p["b"].astype(_F32)
    return out.astype(x.dtype)


def _softmax32(scores, axis):
    """Softmax in fp32 (stable, precision-sensitive), back to scores' dtype."""
    return jax.nn.softmax(scores.astype(_F32), axis=axis).astype(scores.dtype)


def _edge_attn(lp, x, edge, kmask):
    """Edge-conditioned self-attention over the PLANET block. x (P,D),
    edge (P,P,C), kmask (P,). K'_ij=K_j+W_e·E_ij, V'_ij=V_j+W_v·E_ij."""
    P = x.shape[0]
    edge = edge.astype(CDT)
    q = _aff(lp["wq"], x).reshape(P, H, HD)
    k = _aff(lp["wk"], x).reshape(P, H, HD)
    v = _aff(lp["wv"], x).reshape(P, H, HD)
    ke = (edge @ lp["we"]["w"].astype(CDT)).reshape(P, P, H, HD)
    ve = (edge @ lp["wve"]["w"].astype(CDT)).reshape(P, P, H, HD)
    bb = edge @ lp["wb"]["w"].astype(CDT)                          # (P,P,H)
    qk = jnp.einsum("ihd,jhd->ijh", q, k)
    qke = jnp.einsum("ihd,ijhd->ijh", q, ke)
    scores = (qk + qke) / jnp.sqrt(HD) + bb
    scores = (scores.astype(_F32) + jnp.where(kmask[None, :, None], 0.0, NEG))
    attn = jax.nn.softmax(scores, axis=1).astype(CDT)             # over keys j (fp32)
    ov = jnp.einsum("ijh,jhd->ihd", attn, v) + jnp.einsum("ijh,ijhd->ihd", attn, ve)
    return _aff(lp["wo"], ov.reshape(P, D))


def _std_attn(lp, x, kmask, bias):
    """Plain MHA over all tokens. bias (H,N,N) additive (fleet->dest)."""
    N = x.shape[0]
    q = _aff(lp["cq"], x).reshape(N, H, HD)
    k = _aff(lp["ck"], x).reshape(N, H, HD)
    v = _aff(lp["cv"], x).reshape(N, H, HD)
    scores = jnp.einsum("ihd,jhd->hij", q, k) / jnp.sqrt(HD) + bias.astype(CDT)
    scores = (scores.astype(_F32) + jnp.where(kmask[None, None, :], 0.0, NEG))
    attn = jax.nn.softmax(scores, axis=-1).astype(CDT)
    out = jnp.einsum("hij,jhd->ihd", attn, v).reshape(N, D)
    return _aff(lp["co"], out)


def _fleet_bias(lp, fdest, fdbias, fm, N, K):
    """(H,N,N) additive bias: per fleet f, a per-head scalar from fdbias on the
    (dest planet, fleet) edge BOTH directions. Token order [planets|fleets|cls]."""
    val = (fdbias.astype(CDT) @ lp["wfb"]["w"].astype(CDT)) * fm[:, None]   # (K,H)
    fidx = SJ.MAX_P + jnp.arange(K)
    didx = jnp.clip(fdest, 0, SJ.MAX_P - 1)
    bias = jnp.zeros((H, N, N), val.dtype)
    bias = bias.at[:, didx, fidx].add(val.T)                     # planet q -> fleet k
    bias = bias.at[:, fidx, didx].add(val.T)                     # fleet q -> planet k
    return bias


def _layer_impl(lp, planet_h, fleet_h, cls_h, full_mask, pm, fm,
                nav_edge, battle_edge, fdest, fdbias):
    P, K = planet_h.shape[0], fleet_h.shape[0]
    N = P + K + 1
    # 1. dual-stream edge-conditioned planet update + gated fusion
    pn = _ln_apply(planet_h, lp["ln_p"])
    nav_out = _edge_attn(lp["nav"], pn, nav_edge, pm)
    bat_out = _edge_attn(lp["bat"], pn, battle_edge, pm)
    alpha = jax.nn.sigmoid(_aff(lp["gate"], jnp.concatenate([bat_out, nav_out], -1)))
    planet_h = planet_h + alpha * bat_out + (1.0 - alpha) * nav_out
    # 2. full-token mixing with per-layer fleet->dest bias
    fbias = _fleet_bias(lp, fdest, fdbias, fm, N, K)
    tok = jnp.concatenate([planet_h, fleet_h, cls_h], axis=0)
    tok = tok + _std_attn(lp, _ln_apply(tok, lp["ln_x"]), full_mask, fbias)
    # 3. FFN
    h = _ln_apply(tok, lp["ln_ff"])
    tok = tok + _aff(lp["w2"], _gelu(_aff(lp["w1"], h)))
    return tok[:P], tok[P:P + K], tok[P + K:]


# remat: recompute the (mb,8,177,177) attention + (P,P,H,HD) edge tensors in the
# backward pass instead of storing them across all L layers (memory, not compute).
_layer = jax.checkpoint(_layer_impl)


# ---------------------------------------------------------------- forward
def apply(params, pf, pm, ff, fm, nav_edge, battle_edge, fdest, fdbias):
    """Single game. Returns target_logits (P,N_TARGET), beta_ab (P,2 = softplus+1
    alpha,beta), value_q (N_QUANT,)."""
    P = SJ.MAX_P
    K = ff.shape[0]
    N = P + K + 1
    planet_h = _aff(params["proj_p"], pf) + params["type_emb"][0].astype(CDT)
    fleet_h = _aff(params["proj_f"], ff) + params["type_emb"][1].astype(CDT)
    cls_h = params["cls"][None, :].astype(CDT)
    full_mask = jnp.concatenate([pm, fm, jnp.ones((1,), bool)], axis=0)

    # remat'd lax.scan over the leading-L stacked layer params (see init_params).
    def _scan_layer(carry, lp):
        ph, fh, ch = carry
        ph, fh, ch = _layer(lp, ph, fh, ch, full_mask, pm, fm,
                            nav_edge, battle_edge, fdest, fdbias)
        return (ph, fh, ch), None

    (planet_h, fleet_h, cls_h), _ = jax.lax.scan(
        _scan_layer, (planet_h, fleet_h, cls_h), params["layers"])

    # HEADS in fp32 (action distribution + critic kept full precision).
    planet_h = _ln_apply(planet_h, params["ln_final"]).astype(_F32)
    cls_out = _ln_apply(cls_h, params["ln_final"]).astype(_F32)

    # action: pointer over planet tokens + nav-row action menu; HOLD col
    q = _aff32(params["ptr_q"], planet_h)
    k = _aff32(params["ptr_k"], planet_h)
    tgt = q @ k.T / jnp.sqrt(D * 1.0)
    tgt = tgt + (nav_edge.astype(_F32) @ params["w_nav"]["w"].astype(_F32))[..., 0] \
        + params["w_nav"]["b"].astype(_F32)
    hold = _aff32(params["head_hold"], planet_h)
    logits = jnp.concatenate([tgt, hold], axis=1)
    am = pm & F.NON_COMET
    valid = jnp.broadcast_to(am[None, :], (P, P)) & ~jnp.eye(P, dtype=bool)
    valid = jnp.concatenate([valid, jnp.ones((P, 1), bool)], axis=1)
    target_logits = jnp.where(valid, logits, NEG)

    beta_ab = jax.nn.softplus(_aff32(params["head_beta"], planet_h)) + 1.0   # (P,2)

    value_q = _aff32(params["value_o"], _gelu(_aff32(params["value_h"], cls_out[0])))
    return target_logits, beta_ab, value_q


def batched_apply(params, pf, pm, ff, fm, nav_edge, battle_edge, fdest, fdbias):
    return jax.vmap(lambda *a: apply(params, *a))(
        pf, pm, ff, fm, nav_edge, battle_edge, fdest, fdbias)
