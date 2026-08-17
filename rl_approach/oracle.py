"""Ground-truth oracle: drive the REAL kaggle_environments orbit_wars engine
with deterministic scripted actions and record a frame-by-frame trace.

This is the spec our fast sim must reproduce exactly. The numpy reference sim
(sim_numpy.py) is reset from the same initial map and fed the same recorded
actions, then compared step-by-step against the trace recorded here.

We only generate actions HERE. The fast sim never generates actions; it only
replays the recorded ones. That removes any divergence in action generation as
a confounder when chasing parity.
"""
import warnings
warnings.filterwarnings("ignore")

import math
import random
import copy

from kaggle_environments import make

CENTER = 50.0
ROTATION_RADIUS_LIMIT = 50.0


def _is_static(p):
    orb = math.hypot(p[2] - CENTER, p[3] - CENTER)
    return orb + p[4] >= ROTATION_RADIUS_LIMIT


def _scripted_actions(obs, player, rng):
    """A deterministic, launch-heavy policy used only to exercise mechanics.

    From every owned planet with a worthwhile garrison, fire most of the ships
    at the nearest non-owned STATIC planet's current position. Static targets
    don't need lead, so fleets actually connect -> we exercise collision,
    combat and capture, not just movement.
    """
    planets = obs["planets"]
    # gentle: only launch from well-stocked planets, keep a real garrison, send a
    # third. Keeps games alive long enough to reach comet spawns (50/150/250...).
    mine = [p for p in planets if p[1] == player and p[5] > 15]
    static_targets = [p for p in planets if _is_static(p) and p[1] != player]
    moves = []
    for mp in mine:
        if not static_targets:
            moves.append([mp[0], rng.uniform(0, 2 * math.pi), mp[5] // 3])
            continue
        closest = min(
            static_targets,
            key=lambda t: (mp[2] - t[2]) ** 2 + (mp[3] - t[3]) ** 2,
        )
        angle = math.atan2(closest[3] - mp[3], closest[2] - mp[2])
        ships = mp[5] // 3
        if ships > 0:
            moves.append([mp[0], angle, int(ships)])
    return moves


def stress_actions(obs, player, rng):
    """Deliberately nasty policy to force rare engine paths: random angles (=> out
    of bounds, sun crossings, swept hits on orbiting planets), random fractions,
    launches from ANY owned planet incl. captured comets. ~50% launch chance to
    keep fleet counts under MAX_F."""
    moves = []
    for p in obs["planets"]:
        if p[1] == player and p[5] > 1 and rng.random() < 0.5:
            ships = max(1, int(p[5] * rng.uniform(0.1, 1.0)))
            moves.append([p[0], rng.uniform(0, 2 * math.pi), ships])
    return moves


def record_trace(seed, n_steps, num_agents=2, policy=None):
    if policy is None:
        policy = _scripted_actions
    """Run the real engine for n_steps and return the initial map + a trace.

    Returns dict:
      ang_vel    : float
      max_speed  : float (shipSpeed config)
      planets0   : step-0 planets WITH home owners assigned [[id,owner,x,y,r,ships,prod],...]
      steps      : list of {actions: [a0,a1,...], planets: [...], fleets: [...]}
                   one entry per executed step, holding the actions fed and the
                   resulting engine state.
    """
    env = make(
        "orbit_wars",
        configuration={"seed": seed, "episodeSteps": max(n_steps + 5, 60)},
        debug=True,
    )
    env.reset(num_agents=num_agents)

    obs0 = env.steps[-1][0]["observation"]
    planets0 = copy.deepcopy(list(obs0["planets"]))
    initial_planets = copy.deepcopy(list(obs0["initial_planets"]))
    ang_vel = obs0["angular_velocity"]
    max_speed = env.configuration["shipSpeed"]
    episode_seed = env.info.get("seed")

    rng = random.Random(seed * 1000 + 1)
    steps = []
    for _ in range(n_steps):
        if env.done:
            break
        cur = env.steps[-1]
        actions = [
            policy(cur[i]["observation"], i, rng)
            for i in range(num_agents)
        ]
        env.step(actions)
        new_obs = env.steps[-1][0]["observation"]
        steps.append(
            {
                "actions": copy.deepcopy(actions),
                "planets": copy.deepcopy(list(new_obs["planets"])),
                "fleets": copy.deepcopy(list(new_obs["fleets"])),
                "step": new_obs.get("step"),
            }
        )

    return {
        "ang_vel": ang_vel,
        "max_speed": max_speed,
        "seed": episode_seed,
        "planets0": planets0,
        "initial_planets": initial_planets,
        "steps": steps,
    }


if __name__ == "__main__":
    tr = record_trace(seed=7, n_steps=48)
    print("ang_vel:", round(tr["ang_vel"], 5))
    print("max_speed:", tr["max_speed"])
    print("planets at step 0:", len(tr["planets0"]))
    last = tr["steps"][-1]
    owners = {}
    for p in last["planets"]:
        owners[p[1]] = owners.get(p[1], 0) + 1
    print("after %d steps: planet ownership counts %s, active fleets %d"
          % (last["step"], owners, len(last["fleets"])))
