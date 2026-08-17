"""Pure-numpy inference for the trained Orbit Wars policy (the submission).

Mirrors the validated JAX path in anchor_eval.py exactly:
  obs -> KaggleFeatureExtractor (features_np.py, parity-tested)
      -> select_fleet_tokens twin: lexsort (y, x, -ships_norm), top K_FLEET=128
      -> model forward (numpy port of model.apply, float32)
      -> mask can't-fire rows to HOLD -> gumbel sample
      -> translate (numpy port of actions.translate) -> [pid, angle, ships]

Works for 2-player AND 4-player games: features are egocentric, so all
opponents are lumped into one "enemy"; source masking / can_fire use
owner == me with me in 0..3. The policy was TRAINED 1v1 as player 0 only —
4p play is zero-shot.

No JAX imports — build_submission.py inlines this file (plus features_np.py
and base64 weights) into a single self-contained main.py.
"""
# >>> LOCAL-IMPORTS (stripped by build_submission.py; the builder inlines
# features_np.py above this code so its names are already in scope)
import numpy as np
from features_np import KaggleFeatureExtractor, MAX_P, FLEET_FEAT_DIM
# <<< LOCAL-IMPORTS

K_FLEET = 128
HOLD = MAX_P
N_TARGET = MAX_P + 1
NEG_L = -1e9
D, H = 64, 4
HD = D // H
HORIZON = 200
N_BISECT = 12
LOG1000_T = np.log(1000.0)
CENTER_T = 50.0
COMET_SLOTS = (44, 45, 46, 47)


# ------------------------------------------------------------ weights
def unflatten_params(flat):
    """'layers.0.wq.w' -> nested dicts; all-digit dict levels -> lists."""
    root = {}
    for key, v in flat.items():
        node = root
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = np.asarray(v, np.float32)

    def fix(node):
        if isinstance(node, dict):
            if node and all(k.isdigit() for k in node):
                return [fix(node[str(i)]) for i in range(len(node))]
            return {k: fix(v) for k, v in node.items()}
        return node
    return fix(root)


def flatten_params(tree, prefix=""):
    flat = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            flat.update(flatten_params(v, f"{prefix}{k}."))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            flat.update(flatten_params(v, f"{prefix}{i}."))
    else:
        flat[prefix[:-1]] = np.asarray(tree, np.float32)
    return flat


# ------------------------------------------------------------ model forward
def _aff(p, x):
    return x @ p["w"] + p["b"]


def _layernorm(x, p, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * p["s"] + p["b"]


def _softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def model_apply(params, pf, pm, ff, fm, edge):
    """Numpy twin of model.apply (policy heads only; value head skipped).
    Returns (target_logits (MAX_P, N_TARGET), fraction_logits (MAX_P, 10))."""
    tokens = np.concatenate([_aff(params["proj_p"], pf),
                             _aff(params["proj_f"], ff)], axis=0)
    mask = np.concatenate([pm, fm], axis=0)
    key_bias = np.where(mask, 0.0, NEG_L).astype(np.float32)

    for lp in params["layers"]:
        x = _layernorm(tokens, lp["ln1"])
        n = x.shape[0]
        q = _aff(lp["wq"], x).reshape(n, H, HD)
        k = _aff(lp["wk"], x).reshape(n, H, HD)
        v = _aff(lp["wv"], x).reshape(n, H, HD)
        scores = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(HD)
        attn = _softmax(scores + key_bias[None, None, :])
        out = np.einsum("hqk,khd->qhd", attn, v).reshape(n, D)
        tokens = tokens + _aff(lp["wo"], out)
        h = _layernorm(tokens, lp["ln2"])
        h = np.maximum(_aff(lp["w1"], h), 0.0) @ lp["w2"]["w"] + lp["w2"]["b"]
        tokens = tokens + h
    tokens = _layernorm(tokens, params["ln_final"])

    ptok = tokens[:MAX_P]
    q = _aff(params["ptr_q"], ptok)
    k = _aff(params["ptr_k"], ptok)
    tgt = q @ k.T / np.sqrt(float(D))
    tgt = tgt + (edge @ params["w_edge"]["w"])[..., 0] + params["w_edge"]["b"]
    hold = _aff(params["head_hold"], ptok)
    logits = np.concatenate([tgt, hold], axis=1)

    valid = (np.broadcast_to(pm[None, :], (MAX_P, MAX_P))
             & ~np.eye(MAX_P, dtype=bool))
    valid = np.concatenate([valid, np.ones((MAX_P, 1), bool)], axis=1)
    target_logits = np.where(valid, logits, NEG_L)
    fraction_logits = _aff(params["head_fraction"], ptok)
    return target_logits, fraction_logits


# ------------------------------------------------------------ aiming
def _fleet_speed(n, max_speed):
    return np.minimum(max_speed, 1.0 + (max_speed - 1.0) *
                      (np.log(np.maximum(n, 1.0)) / LOG1000_T) ** 1.5)


def translate_np(p_x, p_y, p_r, p_ships, p_owner, p_active, p_rot,
                 ang_vel, max_speed, target, frac_bin, me):
    """Numpy twin of actions.translate: (target, fraction bin) per planet ->
    (launch angle, ship count), zero ships on HOLD rows and planets not owned
    by `me` (source masking)."""
    mine = p_active & (p_owner == me)
    fire = mine & (target != HOLD) & (p_ships >= 1.0)
    tgt = np.clip(target, 0, MAX_P - 1)

    frac = (frac_bin + 1) / 10.0
    ships = np.maximum(np.floor(frac * p_ships), 1.0)
    ships = np.where(fire, np.minimum(ships, p_ships), 0.0)

    spd = _fleet_speed(ships, max_speed)
    sx, sy = p_x, p_y
    tx0, ty0 = p_x[tgt], p_y[tgt]
    rot = p_rot[tgt]
    base_a = np.arctan2(ty0 - CENTER_T, tx0 - CENTER_T)
    orb_r = np.hypot(tx0 - CENTER_T, ty0 - CENTER_T)

    def pos_at(t):
        if t.ndim > 1:
            a = base_a[:, None] + ang_vel * t
            cx, rr = orb_r[:, None], rot[:, None]
            x0, y0 = tx0[:, None], ty0[:, None]
        else:
            a = base_a + ang_vel * t
            cx, rr, x0, y0 = orb_r, rot, tx0, ty0
        return (np.where(rr, CENTER_T + cx * np.cos(a), x0),
                np.where(rr, CENTER_T + cx * np.sin(a), y0))

    ts = np.broadcast_to(np.arange(1.0, HORIZON + 1.0)[None, :],
                         (MAX_P, HORIZON))

    def solve(ox, oy):
        def dist_at(t):
            px, py = pos_at(t)
            oxx = ox[:, None] if t.ndim > 1 else ox
            oyy = oy[:, None] if t.ndim > 1 else oy
            return np.hypot(px - oxx, py - oyy)

        reach = dist_at(ts) <= spd[:, None] * ts
        t_hi = np.where(reach.any(axis=1),
                        reach.argmax(axis=1) + 1.0, float(HORIZON))
        lo, hi = t_hi - 1.0, t_hi
        for _ in range(N_BISECT):
            mid = 0.5 * (lo + hi)
            ok = spd * mid >= dist_at(mid)
            hi = np.where(ok, mid, hi)
            lo = np.where(ok, lo, mid)
        return pos_at(hi)

    tx, ty = solve(sx, sy)
    a0 = np.arctan2(ty - sy, tx - sx)
    spx = sx + np.cos(a0) * (p_r + 0.1)
    spy = sy + np.sin(a0) * (p_r + 0.1)
    tx, ty = solve(spx, spy)
    angle = np.arctan2(ty - spy, tx - spx)
    return np.where(fire, angle, 0.0), ships


# ------------------------------------------------------------ agent
class OrbitPolicy:
    """Stateful per-episode agent. Auto-resets when obs step goes backwards
    (new episode in the same process)."""

    def __init__(self, params, seed=None):
        self.params = params
        self.rng = np.random.default_rng(seed)
        self.ext = None
        self.last_step = -1

    def _ensure_ext(self, obs, me, step):
        if self.ext is not None and step <= self.last_step:
            self.ext = None                       # new episode
        if self.ext is None:
            id2slot = {p[0]: i for i, p in enumerate(obs["initial_planets"])}
            self.ext = KaggleFeatureExtractor(
                me, id2slot, obs["angular_velocity"], max_speed=6.0)
        self.last_step = step
        live = {self.ext.id2slot[p[0]] for p in obs["planets"]
                if p[0] in self.ext.id2slot}
        free = [s for s in COMET_SLOTS if s not in live]
        for p in obs["planets"]:
            if p[0] not in self.ext.id2slot:      # newly spawned comet
                self.ext.id2slot[p[0]] = free.pop(0)

    def _select_fleet_tokens(self, ff):
        n = ff.shape[0]
        if n:
            order = np.lexsort((ff[:, 4], ff[:, 3], -ff[:, 2]))[:K_FLEET]
            ffk, n = ff[order], min(n, K_FLEET)
        else:
            ffk = np.zeros((0, FLEET_FEAT_DIM))
        ffk = np.concatenate(
            [ffk, np.zeros((K_FLEET - ffk.shape[0], FLEET_FEAT_DIM))])
        return ffk, np.arange(K_FLEET) < n

    def _sample(self, logits):
        return (logits + self.rng.gumbel(size=logits.shape)).argmax(-1)

    def __call__(self, obs):
        me = int(obs.get("player", 0))
        planets, fleets = obs["planets"], obs["fleets"]
        step = int(obs.get("step", self.last_step + 1))
        self._ensure_ext(obs, me, step)

        pf, pm, ff, edge = self.ext.extract(planets, fleets, step)
        ffk, fmk = self._select_fleet_tokens(ff)
        tl, fl = model_apply(self.params,
                             pf.astype(np.float32), pm,
                             ffk.astype(np.float32), fmk,
                             edge.astype(np.float32))

        (p_owner, p_x, p_y, p_r, p_ships,
         _, p_active, p_rot) = self.ext._slot_arrays(planets)
        can_fire = pm & (p_owner == me) & (p_ships >= 1.0)
        hold_col = np.arange(N_TARGET) == HOLD
        tl = np.where(can_fire[:, None] | hold_col[None, :], tl, NEG_L)

        tgt = self._sample(tl)
        frb = self._sample(fl)
        ang, shp = translate_np(p_x, p_y, p_r, p_ships, p_owner, p_active,
                                p_rot, self.ext.av, self.ext.ms,
                                tgt, frb, me)

        slot2id = {self.ext.id2slot[p[0]]: p[0] for p in planets}
        return [[slot2id[i], float(ang[i]), int(shp[i])]
                for i in range(MAX_P) if shp[i] >= 1.0 and i in slot2id]
