"""Pure-numpy twin of model_4p.apply — two-stream edge-conditioned forward.

Frame-exact port of model_4p.{_edge_attn,_std_attn,_fleet_bias,_layer_impl,apply}
(policy heads + value). The JAX trunk is a remat'd lax.scan over leading-L stacked
layer params; here we index layer l out of each stacked leaf and Python-loop.

Params: the nested dict-of-ndarrays pytree saved by train_4p (ckpt["params"], after
jax.device_get -> numpy). load_params() pickle-loads + casts to float32. Validated
by parity_4p_np.py against model_4p.apply with identical params.

Numerics matched to JAX: gelu = tanh approximation (jax.nn.gelu default approximate=True),
softplus = logaddexp(0, x), all float32.
"""
import pickle
import numpy as np

import features_4p_np as F

D = 128                       # must match model_4p defaults (D/L are baked in the port)
H = 8
HD = D // H
L = 3
N_NAV = F.N_NAV_EDGE
N_BAT = F.N_BATTLE_EDGE
N_QUANT = 32
HOLD = F.MAX_P
N_TARGET = F.MAX_P + 1
NEG = np.float32(-1e9)
_F32 = np.float32
_SQRT_HD = np.float32(np.sqrt(HD))
_SQRT_D = np.float32(np.sqrt(D))
_GELU_C = np.float32(np.sqrt(2.0 / np.pi))


# ---- loading -----------------------------------------------------------------
def _to_f32(t):
    if isinstance(t, dict):
        return {k: _to_f32(v) for k, v in t.items()}
    if isinstance(t, (list, tuple)):
        return type(t)(_to_f32(v) for v in t)
    a = np.asarray(t)
    return a.astype(np.float32) if a.dtype.kind == "f" else a


def load_params(path):
    with open(path, "rb") as fh:
        ck = pickle.load(fh)
    return _to_f32(ck["params"] if isinstance(ck, dict) and "params" in ck else ck)


# ---- ops ---------------------------------------------------------------------
def _aff(p, x):
    return x @ p["w"] + p["b"]


def _ln(x, p, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps) * p["s"] + p["b"]).astype(_F32)


def _softmax(x, axis):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(axis=axis, keepdims=True)).astype(_F32)


def _sigmoid(x):
    return (1.0 / (1.0 + np.exp(-x))).astype(_F32)


def _softplus(x):
    return np.logaddexp(np.float32(0.0), x).astype(_F32)


def _gelu(x):
    return (0.5 * x * (1.0 + np.tanh(_GELU_C * (x + 0.044715 * x ** 3)))).astype(_F32)


def _layer_at(layers, l):
    """Index layer l out of each leading-L stacked leaf (recursive)."""
    if isinstance(layers, dict):
        return {k: _layer_at(v, l) for k, v in layers.items()}
    return np.asarray(layers)[l]


# ---- attention blocks --------------------------------------------------------
def _edge_attn(lp, x, edge, kmask):
    """Edge-conditioned self-attn over PLANET block. K'=K+We*E, V'=V+Wve*E."""
    P = x.shape[0]
    q = _aff(lp["wq"], x).reshape(P, H, HD)
    k = _aff(lp["wk"], x).reshape(P, H, HD)
    v = _aff(lp["wv"], x).reshape(P, H, HD)
    ke = (edge @ lp["we"]["w"]).reshape(P, P, H, HD)
    ve = (edge @ lp["wve"]["w"]).reshape(P, P, H, HD)
    bb = edge @ lp["wb"]["w"]                                   # (P,P,H)
    qk = np.einsum("ihd,jhd->ijh", q, k)
    qke = np.einsum("ihd,ijhd->ijh", q, ke)
    scores = (qk + qke) / _SQRT_HD + bb
    scores = scores + np.where(kmask[None, :, None], 0.0, NEG)
    attn = _softmax(scores, axis=1)                            # over keys j
    ov = np.einsum("ijh,jhd->ihd", attn, v) + np.einsum("ijh,ijhd->ihd", attn, ve)
    return _aff(lp["wo"], ov.reshape(P, D))


def _std_attn(lp, x, kmask, bias):
    """Plain MHA over all tokens. bias (H,N,N) additive (fleet->dest)."""
    N = x.shape[0]
    q = _aff(lp["cq"], x).reshape(N, H, HD)
    k = _aff(lp["ck"], x).reshape(N, H, HD)
    v = _aff(lp["cv"], x).reshape(N, H, HD)
    scores = np.einsum("ihd,jhd->hij", q, k) / _SQRT_HD + bias
    scores = scores + np.where(kmask[None, None, :], 0.0, NEG)
    attn = _softmax(scores, axis=-1)
    out = np.einsum("hij,jhd->ihd", attn, v).reshape(N, D)
    return _aff(lp["co"], out)


def _fleet_bias(lp, fdest, fdbias, fm, N, K):
    val = (fdbias @ lp["wfb"]["w"]) * fm[:, None]              # (K,H)
    fidx = F.MAX_P + np.arange(K)
    didx = np.clip(fdest, 0, F.MAX_P - 1)
    bias = np.zeros((H, N, N), _F32)
    hh = np.arange(H)[:, None]
    np.add.at(bias, (hh, didx[None, :], fidx[None, :]), val.T)  # planet q -> fleet k
    np.add.at(bias, (hh, fidx[None, :], didx[None, :]), val.T)  # fleet q -> planet k
    return bias


def _layer(lp, planet_h, fleet_h, cls_h, full_mask, pm, fm,
           nav_edge, battle_edge, fdest, fdbias):
    P, K = planet_h.shape[0], fleet_h.shape[0]
    N = P + K + 1
    pn = _ln(planet_h, lp["ln_p"])
    nav_out = _edge_attn(lp["nav"], pn, nav_edge, pm)
    bat_out = _edge_attn(lp["bat"], pn, battle_edge, pm)
    alpha = _sigmoid(np.concatenate([bat_out, nav_out], -1) @ lp["gate"]["w"]
                     + lp["gate"]["b"])
    planet_h = planet_h + alpha * bat_out + (1.0 - alpha) * nav_out
    fbias = _fleet_bias(lp, fdest, fdbias, fm, N, K)
    tok = np.concatenate([planet_h, fleet_h, cls_h], axis=0)
    tok = tok + _std_attn(lp, _ln(tok, lp["ln_x"]), full_mask, fbias)
    h = _ln(tok, lp["ln_ff"])
    tok = tok + (_gelu(_aff(lp["w1"], h)) @ lp["w2"]["w"] + lp["w2"]["b"])
    return tok[:P], tok[P:P + K], tok[P + K:]


# ---- forward -----------------------------------------------------------------
def apply(params, pf, pm, ff, fm, nav_edge, battle_edge, fdest, fdbias):
    """Single game. Returns target_logits (P,N_TARGET), beta_ab (P,2), value_q (N_QUANT,)."""
    P = F.MAX_P
    K = ff.shape[0]
    planet_h = _aff(params["proj_p"], pf) + params["type_emb"][0]
    fleet_h = _aff(params["proj_f"], ff) + params["type_emb"][1]
    cls_h = params["cls"][None, :]
    full_mask = np.concatenate([pm, fm, np.ones((1,), bool)], axis=0)

    for l in range(L):
        lp = _layer_at(params["layers"], l)
        planet_h, fleet_h, cls_h = _layer(
            lp, planet_h, fleet_h, cls_h, full_mask, pm, fm,
            nav_edge, battle_edge, fdest, fdbias)

    planet_h = _ln(planet_h, params["ln_final"])
    cls_out = _ln(cls_h, params["ln_final"])

    q = _aff(params["ptr_q"], planet_h)
    k = _aff(params["ptr_k"], planet_h)
    tgt = q @ k.T / _SQRT_D
    tgt = tgt + (nav_edge @ params["w_nav"]["w"])[..., 0] + params["w_nav"]["b"]
    hold = _aff(params["head_hold"], planet_h)
    logits = np.concatenate([tgt, hold], axis=1)
    am = pm & F.NON_COMET
    valid = np.broadcast_to(am[None, :], (P, P)) & ~np.eye(P, dtype=bool)
    valid = np.concatenate([valid, np.ones((P, 1), bool)], axis=1)
    target_logits = np.where(valid, logits, NEG).astype(_F32)

    beta_ab = (_softplus(_aff(params["head_beta"], planet_h)) + 1.0).astype(_F32)

    value_q = _aff(params["value_o"], _gelu(_aff(params["value_h"], cls_out[0])))
    return target_logits, beta_ab, value_q.astype(_F32)
