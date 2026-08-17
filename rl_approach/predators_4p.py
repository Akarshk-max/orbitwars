"""4-player-aware scripted predators (sparring opponents for train_4p).

The 2p predators in train.py lump every rival into one `enemy` and use
thresholds tuned for 1v1 (e.g. turtle attacks only when it outweighs the SUM of
all rivals — unreachable in 4p, so it turtles forever). These are 4p-adapted:

  * **Leader suppression** — every attacker biases its target choice toward the
    planets of the current strongest *opponent* (rank-not-name). In 4p the live
    threat is whoever is winning; ganging the leader is the correct dynamic and
    it teaches the learner not to over-extend while in the lead.
  * **No kingmaking** — neutrals stay valid (economy), but force is steered off
    the weakest rival toward the leader via the same bias.
  * **4p-recalibrated thresholds** — comparisons are against the STRONGEST single
    opponent, not the summed field (turtle especially).

Same interface/contract as train.scripted_actions: each policy is single-env and
returns (target (MAX_P,) int with HOLD=MAX_P, frac_bin (MAX_P,) int 0..9);
`scripted_actions(kind, state_b, me_b)` vmaps over the batch. Owner masking is
owner==me / owner!=me so all of it is 4p-safe.
"""
import jax
import jax.numpy as jnp

import sim_jax as SJ
import features as F

HOLD = SJ.MAX_P
NEG = -1e9
LEAD_W = 2.0            # leader-suppression weight (added to a target's base score)
NON_COMET = F.NON_COMET


# ---- 4p owner aggregates -----------------------------------------------------
def _tots(s):
    """(A,) total ships per owner (active planets incl. comets + active fleets)."""
    A = SJ.NUM_AGENTS
    def one(o):
        return ((s.p_ships * (s.p_active & (s.p_owner == o))).sum()
                + (s.f_ships * (s.f_active & (s.f_owner == o))).sum())
    return jnp.stack([one(o) for o in range(A)])


def _leader(s, me):
    """(leader_planet_mask (MAX_P,), strongest_opponent_id). The strongest rival
    by total ships (the one to suppress); if I lead, that's 2nd place."""
    tots = _tots(s)
    opp = jnp.arange(SJ.NUM_AGENTS) != me
    strongest = jnp.argmax(jnp.where(opp, tots, -1.0))
    return (s.p_active & (s.p_owner == strongest)), strongest


def _eta_def(s, send):
    """(eta, defenders-at-arrival) for every (source,target) given per-source
    `send` size — the predators' shared arrival model (matches train.py)."""
    d = jnp.hypot(s.p_x[:, None] - s.p_x[None, :],
                  s.p_y[:, None] - s.p_y[None, :])
    spd = F._speed(jnp.maximum(send, 1.0), s.max_speed)
    eta = d / spd[:, None]
    defenders = (s.p_ships[None, :]
                 + jnp.where(s.p_owner != -1, s.p_prod, 0.0)[None, :] * eta + 3.0)
    return eta, defenders


def _lead_bonus(s, me):
    """(1,MAX_P) additive target bonus that focuses fire on the leader."""
    leader_mask, _ = _leader(s, me)
    return jnp.where(leader_mask[None, :], LEAD_W * (s.p_prod[None, :] + 1.0), 0.0)


# ---- score-based attackers (floor-discipline core + per-policy bias) ----------
def _attack_core(s, me, send_frac, bar, bonus, frac_bin, cand_extra=None,
                 neutral=True):
    pm = s.p_active & NON_COMET
    mine = pm & (s.p_owner == me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    cand = enemy
    if neutral:
        cand = cand | (pm & (s.p_owner == -1))
    if cand_extra is not None:
        cand = cand | cand_extra
    send = jnp.floor(send_frac * s.p_ships)
    eta, defenders = _eta_def(s, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & mine[:, None]
    base = (s.p_prod[None, :] + 1.0) / (eta + 5.0)
    score = jnp.where(ok, base + _lead_bonus(s, me) + bonus, NEG)
    tgt = score.argmax(axis=1)
    fire = mine & (score.max(axis=1) > NEG) & (s.p_ships >= bar)
    return jnp.where(fire, tgt, HOLD), jnp.full((SJ.MAX_P,), frac_bin, jnp.int32)


# ---- the 8 predators (4p-adapted) -------------------------------------------
def rush_policy(s, me):
    """Relentless early aggression, now leader-seeking: every planet >=15 ships
    fires 80% at the nearest LEADER planet (else nearest enemy, else neutral)."""
    pm = s.p_active & NON_COMET
    mine = pm & (s.p_owner == me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    leader_mask, _ = _leader(s, me)
    lead_cand = leader_mask & NON_COMET
    cand = jnp.where(lead_cand.any(), lead_cand,
                     jnp.where(enemy.any(), enemy, pm & (s.p_owner == -1)))
    d2 = ((s.p_x[:, None] - s.p_x[None, :]) ** 2
          + (s.p_y[:, None] - s.p_y[None, :]) ** 2)
    nearest = jnp.argmin(jnp.where(cand[None, :], d2, jnp.inf), axis=1)
    fire = mine & (s.p_ships >= 15.0) & cand.any()
    return jnp.where(fire, nearest, HOLD), jnp.full((SJ.MAX_P,), 7, jnp.int32)


def turtle_policy(s, me):
    """Fortress play, 4p-recalibrated: reinforces its strongest planet (50%)
    until it outweighs the STRONGEST single opponent by 1.3x (+20), then attacks
    the leader all-out (90%). The old 1.5x-of-summed-field bar never triggers in
    4p — this one does."""
    pm = s.p_active & NON_COMET
    mine = pm & (s.p_owner == me)
    tots = _tots(s)
    opp = jnp.arange(SJ.NUM_AGENTS) != me
    my_tot = tots[me]
    opp_strong = jnp.max(jnp.where(opp, tots, -1.0))
    attack = my_tot > 1.3 * opp_strong + 20.0
    leader_mask, _ = _leader(s, me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    atk_cand = jnp.where((leader_mask & NON_COMET).any(), leader_mask & NON_COMET, enemy)
    fort = jnp.argmax(jnp.where(mine, s.p_ships, -1.0))
    d2 = ((s.p_x[:, None] - s.p_x[None, :]) ** 2
          + (s.p_y[:, None] - s.p_y[None, :]) ** 2)
    nearest = jnp.argmin(jnp.where(atk_cand[None, :], d2, jnp.inf), axis=1)
    fire_atk = mine & attack & (s.p_ships >= 20.0) & atk_cand.any()
    fire_rf = (mine & ~attack & (s.p_ships >= 40.0) & (jnp.arange(SJ.MAX_P) != fort))
    target = jnp.where(fire_atk, nearest, jnp.where(fire_rf, fort, HOLD))
    frac = jnp.where(fire_atk, 8, 4).astype(jnp.int32)
    return target, frac


def floor_rush_policy(s, me):
    """ProducerLite-discipline pressure, leader-biased target choice."""
    return _attack_core(s, me, 0.8, 10.0, 0.0, 7)


def sniper_policy(s, me):
    """Economy-defense punisher: capture high-production rivals (extra-weighted
    on the leader's economy)."""
    enemy = (s.p_active & NON_COMET & (s.p_owner != me) & (s.p_owner != -1))
    snipe = jnp.where(enemy[None, :], 3.0 * s.p_prod[None, :], 0.0)
    return _attack_core(s, me, 0.8, 10.0, snipe, 7)


def vulture_policy(s, me):
    """Over-extension punisher: prefer the SOFTEST weakly-held enemy planets."""
    enemy = (s.p_active & NON_COMET & (s.p_owner != me) & (s.p_owner != -1))
    soft = enemy & (s.p_ships <= 12.0)
    vult = jnp.where(soft[None, :], 5.0 / (s.p_ships[None, :] + 1.0), 0.0)
    return _attack_core(s, me, 0.8, 10.0, vult, 7)


def hoarder_policy(s, me):
    """Ship-bleed punisher: only near-free 30% grabs from large planets (>=25)."""
    return _attack_core(s, me, 0.3, 25.0, 0.0, 2)


def comet_grabber_policy(s, me):
    """Comet-blindness punisher: strongly prefers nearby comets (free prod)."""
    comet = s.p_active & (~NON_COMET) & (s.p_owner != me)
    send = jnp.floor(0.8 * s.p_ships)
    eta, _ = _eta_def(s, send)
    cbonus = jnp.where(comet[None, :], 5.0 / (eta + 1.0), 0.0)
    return _attack_core(s, me, 0.8, 10.0, cbonus, 7, cand_extra=comet)


def expander_policy(s, me):
    """Slow-opening punisher: land-grab production-dense neutrals early (<step
    120), enemies too afterwards."""
    pm = s.p_active & NON_COMET
    mine = pm & (s.p_owner == me)
    enemy = pm & (s.p_owner != me) & (s.p_owner != -1)
    neutral = pm & (s.p_owner == -1)
    cand = jnp.where(s.step < 120, neutral, enemy | neutral)
    send = jnp.floor(0.8 * s.p_ships)
    eta, defenders = _eta_def(s, send)
    ok = (send[:, None] >= defenders) & cand[None, :] & mine[:, None]
    score = jnp.where(ok, 2.0 * s.p_prod[None, :] - 0.05 * eta + _lead_bonus(s, me), NEG)
    tgt = score.argmax(axis=1)
    fire = mine & (score.max(axis=1) > NEG) & (s.p_ships >= 8.0)
    return jnp.where(fire, tgt, HOLD), jnp.full((SJ.MAX_P,), 7, jnp.int32)


SCRIPTED = {1: rush_policy, 2: turtle_policy, 3: floor_rush_policy,
            4: sniper_policy, 5: vulture_policy, 6: hoarder_policy,
            7: comet_grabber_policy, 8: expander_policy}
N_PRED = len(SCRIPTED)


def scripted_actions(kind, state_b, me_b):
    """Batched 4p predator actions. kind 1..8 (static); me_b (B,)."""
    return jax.vmap(SCRIPTED[kind])(state_b, me_b)
