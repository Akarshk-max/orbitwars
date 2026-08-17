"""Engine-side twins of train.py's scripted predators — rush / turtle /
floor_rush — as Kaggle-ready agents. Pure numpy + math, no local imports:
build_predator_submissions.py inlines this file into one main.py per
predator so each can be submitted to the leaderboard to measure the
absolute strength of the sparring partners.

Semantics mirror the JAX versions in train.py:
  rush       every owned planet with >=15 ships fires 80% at the nearest
             enemy planet (nearest neutral while no enemy exists).
  turtle     funnels 50% sends from planets with >=40 ships into its
             strongest planet until it holds a 1.5x total-ship lead (+20),
             then attacks all-out (90% from planets >=20).
  floor      attacks ONLY when 80% of the garrison clears the estimated
             defenders at arrival (+3 overhead), at the best
             production-per-eta target; fires from planets >=10 ships.

Aiming uses the same first-reachable-turn scan + bisect intercept solver as
actions.translate / the RL submission, so shots connect on orbiting targets.
"""
import math

import numpy as np

CENTER = 50.0
LOG1000 = math.log(1000.0)
HORIZON = 200
N_BISECT = 12
MAX_SPEED = 6.0


def _speed(n, mx=MAX_SPEED):
    return np.minimum(mx, 1.0 + (mx - 1.0) *
                      (np.log(np.maximum(n, 1.0)) / LOG1000) ** 1.5)


class _Board:
    def __init__(self, obs, me):
        planets = obs["planets"]
        fleets = obs.get("fleets", [])
        comets = set(obs.get("comet_planet_ids", []))
        self.me = me
        self.av = float(obs.get("angular_velocity", 0.0375))
        self.step = int(obs.get("step", 0))
        self.pid = [p[0] for p in planets]
        self.owner = np.array([p[1] for p in planets], np.int64)
        self.x = np.array([float(p[2]) for p in planets])
        self.y = np.array([float(p[3]) for p in planets])
        self.r = np.array([float(p[4]) for p in planets])
        self.ships = np.array([float(p[5]) for p in planets])
        self.prod = np.array([float(p[6]) for p in planets])
        self.comet = np.array([p[0] in comets for p in planets], bool)
        orb = np.hypot(self.x - CENTER, self.y - CENTER)
        self.rot = ((orb + self.r) < 50.0) & ~self.comet
        self.mine = self.owner == me
        self.enemy = (self.owner != me) & (self.owner != -1) & ~self.comet
        self.neutral = (self.owner == -1) & ~self.comet
        self.my_total = (self.ships * self.mine).sum() + sum(
            f[6] for f in fleets if f[1] == me)
        self.enemy_total = (self.ships * (self.owner != me)
                            * (self.owner != -1)).sum() + sum(
            f[6] for f in fleets if f[1] != me)
        self.n = len(planets)

    def nearest(self, cand):
        """Per-planet index of nearest candidate, -1 if no candidates."""
        if not cand.any():
            return np.full(self.n, -1, np.int64)
        d2 = ((self.x[:, None] - self.x[None, :]) ** 2 +
              (self.y[:, None] - self.y[None, :]) ** 2)
        d2 = np.where(cand[None, :], d2, np.inf)
        np.fill_diagonal(d2, np.inf)
        return d2.argmin(axis=1)


def _solve_angles(b, tgt, send):
    """Intercept angles for every planet with tgt >= 0 (same 2-pass
    scan+bisect as actions.translate)."""
    t = np.clip(tgt, 0, b.n - 1)
    spd = _speed(np.maximum(send, 1.0))
    tx0, ty0 = b.x[t], b.y[t]
    trot = b.rot[t]
    base_a = np.arctan2(ty0 - CENTER, tx0 - CENTER)
    orb_r = np.hypot(tx0 - CENTER, ty0 - CENTER)

    def pos_at(tt):
        if tt.ndim > 1:
            a = base_a[:, None] + b.av * tt
            cx, rr = orb_r[:, None], trot[:, None]
            x0, y0 = tx0[:, None], ty0[:, None]
        else:
            a = base_a + b.av * tt
            cx, rr, x0, y0 = orb_r, trot, tx0, ty0
        return (np.where(rr, CENTER + cx * np.cos(a), x0),
                np.where(rr, CENTER + cx * np.sin(a), y0))

    ts = np.broadcast_to(np.arange(1.0, HORIZON + 1.0)[None, :],
                         (b.n, HORIZON))

    def solve(ox, oy):
        def dist_at(tt):
            px, py = pos_at(tt)
            oxx = ox[:, None] if tt.ndim > 1 else ox
            oyy = oy[:, None] if tt.ndim > 1 else oy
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

    tx, ty = solve(b.x, b.y)
    a0 = np.arctan2(ty - b.y, tx - b.x)
    spx = b.x + np.cos(a0) * (b.r + 0.1)
    spy = b.y + np.sin(a0) * (b.r + 0.1)
    tx, ty = solve(spx, spy)
    return np.arctan2(ty - spy, tx - spx)


# ------------------------------------------------------------ policies
def _rush(b):
    cand = b.enemy if b.enemy.any() else b.neutral
    tgt = b.nearest(cand)
    fire = b.mine & (b.ships >= 15.0) & (tgt >= 0)
    return np.where(fire, tgt, -1), np.full(b.n, 0.8)


def _turtle(b):
    attack = b.my_total > 1.5 * b.enemy_total + 20.0
    cand = b.enemy if b.enemy.any() else b.neutral
    near = b.nearest(cand)
    mine_ships = np.where(b.mine, b.ships, -1.0)
    fort = int(mine_ships.argmax()) if b.mine.any() else -1
    idx = np.arange(b.n)
    if attack:
        fire = b.mine & (b.ships >= 20.0) & (near >= 0)
        return np.where(fire, near, -1), np.full(b.n, 0.9)
    fire = b.mine & (b.ships >= 40.0) & (idx != fort) & (fort >= 0)
    return np.where(fire, fort, -1), np.full(b.n, 0.5)


def _floor(b):
    cand = b.enemy | b.neutral
    send = np.floor(0.8 * b.ships)
    d = np.hypot(b.x[:, None] - b.x[None, :], b.y[:, None] - b.y[None, :])
    eta = d / _speed(np.maximum(send, 1.0))[:, None]
    defenders = (b.ships[None, :]
                 + np.where(b.owner != -1, b.prod, 0.0)[None, :] * eta + 3.0)
    ok = (send[:, None] >= defenders) & cand[None, :] & b.mine[:, None]
    np.fill_diagonal(ok, False)
    score = np.where(ok, (b.prod[None, :] + 1.0) / (eta + 5.0), -1.0)
    tgt = score.argmax(axis=1)
    fire = b.mine & (score.max(axis=1) > 0.0) & (b.ships >= 10.0)
    return np.where(fire, tgt, -1), np.full(b.n, 0.8)


# ---- exploiters: numpy twins of train.py's added predators ----
def _eta_def(b, send):
    d = np.hypot(b.x[:, None] - b.x[None, :], b.y[:, None] - b.y[None, :])
    eta = d / _speed(np.maximum(send, 1.0))[:, None]
    defenders = (b.ships[None, :]
                 + np.where(b.owner != -1, b.prod, 0.0)[None, :] * eta + 3.0)
    return eta, defenders


def _sniper(b):
    cand = b.enemy | b.neutral
    send = np.floor(0.8 * b.ships)
    eta, defenders = _eta_def(b, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & b.mine[:, None]
    np.fill_diagonal(ok, False)
    base = (b.prod[None, :] + 1.0) / (eta + 5.0)
    snipe = np.where(b.enemy[None, :], 3.0 * b.prod[None, :], 0.0)
    score = np.where(ok, base + snipe, -1e9)
    tgt = score.argmax(axis=1)
    fire = b.mine & (score.max(axis=1) > -1e9) & (b.ships >= 10.0)
    return np.where(fire, tgt, -1), np.full(b.n, 0.8)


def _vulture(b):
    cand = b.enemy | b.neutral
    send = np.floor(0.8 * b.ships)
    eta, defenders = _eta_def(b, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & b.mine[:, None]
    np.fill_diagonal(ok, False)
    base = (b.prod[None, :] + 1.0) / (eta + 5.0)
    soft = b.enemy & (b.ships <= 12.0)
    vult = np.where(soft[None, :], 5.0 / (b.ships[None, :] + 1.0), 0.0)
    score = np.where(ok, base + vult, -1e9)
    tgt = score.argmax(axis=1)
    fire = b.mine & (score.max(axis=1) > -1e9) & (b.ships >= 10.0)
    return np.where(fire, tgt, -1), np.full(b.n, 0.8)


def _hoarder(b):
    cand = b.enemy | b.neutral
    send = np.floor(0.3 * b.ships)
    eta, defenders = _eta_def(b, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & b.mine[:, None]
    np.fill_diagonal(ok, False)
    score = np.where(ok, (b.prod[None, :] + 1.0) / (eta + 5.0), -1e9)
    tgt = score.argmax(axis=1)
    fire = b.mine & (score.max(axis=1) > -1e9) & (b.ships >= 25.0)
    return np.where(fire, tgt, -1), np.full(b.n, 0.3)


def _comet(b):
    comet = b.comet & (b.owner != b.me)
    cand = b.enemy | b.neutral | comet
    send = np.floor(0.8 * b.ships)
    eta, defenders = _eta_def(b, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & b.mine[:, None]
    np.fill_diagonal(ok, False)
    base = (b.prod[None, :] + 1.0) / (eta + 5.0)
    cbonus = np.where(comet[None, :], 5.0 / (eta + 1.0), 0.0)
    score = np.where(ok, base + cbonus, -1e9)
    tgt = score.argmax(axis=1)
    fire = b.mine & (score.max(axis=1) > -1e9) & (b.ships >= 10.0)
    return np.where(fire, tgt, -1), np.full(b.n, 0.8)


def _expander(b):
    cand = b.neutral if b.step < 120 else (b.enemy | b.neutral)
    send = np.floor(0.8 * b.ships)
    eta, defenders = _eta_def(b, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & b.mine[:, None]
    np.fill_diagonal(ok, False)
    score = np.where(ok, 2.0 * b.prod[None, :] - 0.05 * eta, -1e9)
    tgt = score.argmax(axis=1)
    fire = b.mine & (score.max(axis=1) > -1e9) & (b.ships >= 8.0)
    return np.where(fire, tgt, -1), np.full(b.n, 0.8)


POLICIES = {"rush": _rush, "turtle": _turtle, "floor": _floor,
            "sniper": _sniper, "vulture": _vulture, "hoarder": _hoarder,
            "comet": _comet, "expander": _expander}


def predator_agent(obs, name):
    me = int(obs.get("player", 0))
    b = _Board(obs, me)
    if not b.mine.any():
        return []
    tgt, frac = POLICIES[name](b)
    send = np.where(tgt >= 0,
                    np.minimum(np.maximum(np.floor(frac * b.ships), 1.0),
                               b.ships), 0.0)
    ang = _solve_angles(b, tgt, send)
    return [[b.pid[i], float(ang[i]), int(send[i])]
            for i in range(b.n) if tgt[i] >= 0 and send[i] >= 1.0]
