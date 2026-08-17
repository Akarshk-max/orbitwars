"""Numpy reference simulator for Orbit Wars per-step dynamics — WITH COMETS.

Parity oracle for the JAX version. Mirrors the real engine's `interpreter`
operation by operation, on fixed-size numpy arrays + active masks.

Comets (engine steps 50/150/250/350/450) are planets that:
  - spawn off-board, then follow a PRECOMPUTED elliptical path (no rotation),
  - appear mid-tick on their first placement (no collision that tick),
  - expire (with their garrison) when the path runs out,
  - are otherwise normal planets (capture, produce 1/turn, combat).
Their paths are seed-derived, so this reference imports the engine's OWN
`generate_comet_paths` + the comet RNG recipe to reproduce them exactly.

Per-tick order (engine): comet expiry -> comet spawn -> launch -> production ->
planet paths (rotation for planets, path-advance for comets) -> fleet move w/
swept collision -> apply planet move -> drop expired comets -> combat.
"""
import math
import random
import numpy as np

from kaggle_environments.envs.orbit_wars.orbit_wars import generate_comet_paths

CENTER = 50.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
BOARD_SIZE = 100.0
COMET_RADIUS = 1.0
COMET_PRODUCTION = 1
COMET_SPAWN_STEPS = [50, 150, 250, 350, 450]

MAX_P = 48
MAX_F = 1024


def point_to_segment_distance(px, py, vx, vy, wx, wy):
    l2 = (vx - wx) ** 2 + (vy - wy) ** 2
    if l2 == 0.0:
        return math.hypot(px - vx, py - vy)
    t = max(0.0, min(1.0, ((px - vx) * (wx - vx) + (py - vy) * (wy - vy)) / l2))
    return math.hypot(px - (vx + t * (wx - vx)), py - (vy + t * (wy - vy)))


def swept_pair_hit(Ax, Ay, Bx, By, P0x, P0y, P1x, P1y, r):
    d0x, d0y = Ax - P0x, Ay - P0y
    dvx = (Bx - Ax) - (P1x - P0x)
    dvy = (By - Ay) - (P1y - P0y)
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    if a < 1e-12:
        return c <= 0.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sq = math.sqrt(disc)
    return (-b + sq) / (2.0 * a) >= 0.0 and (-b - sq) / (2.0 * a) <= 1.0


class OrbitSim:
    def __init__(self, ang_vel, max_speed=6.0, num_agents=2, seed=0,
                 init_planets=None, comet_speed=4.0):
        self.ang_vel = ang_vel
        self.max_speed = max_speed
        self.num_agents = num_agents
        self.seed = seed
        self.init_planets = init_planets or []   # original [[id,owner,x,y,r,ships,prod],...]
        self.comet_speed = comet_speed
        self.step = 0
        self.next_fleet_id = 0
        self.comets = []  # list of {"slots":[...], "paths":[4 lists], "path_index":int}

        self.p_id = np.full(MAX_P, -1, dtype=np.int64)
        self.p_owner = np.full(MAX_P, -1, dtype=np.int64)
        self.p_x = np.zeros(MAX_P)
        self.p_y = np.zeros(MAX_P)
        self.p_r = np.zeros(MAX_P)
        self.p_ships = np.zeros(MAX_P)
        self.p_prod = np.zeros(MAX_P, dtype=np.int64)
        self.p_active = np.zeros(MAX_P, dtype=bool)
        self.p_orb_r = np.zeros(MAX_P)
        self.p_init_a = np.zeros(MAX_P)
        self.p_rot = np.zeros(MAX_P, dtype=bool)
        self.slot_is_comet = np.zeros(MAX_P, dtype=bool)

        self.f_id = np.full(MAX_F, -1, dtype=np.int64)
        self.f_owner = np.full(MAX_F, -1, dtype=np.int64)
        self.f_x = np.zeros(MAX_F)
        self.f_y = np.zeros(MAX_F)
        self.f_angle = np.zeros(MAX_F)
        self.f_from = np.full(MAX_F, -1, dtype=np.int64)
        self.f_ships = np.zeros(MAX_F)
        self.f_active = np.zeros(MAX_F, dtype=bool)

    @classmethod
    def reset_from_map(cls, planets0, ang_vel, seed=0, init_planets=None,
                       max_speed=6.0, num_agents=2, comet_speed=4.0):
        sim = cls(ang_vel, max_speed, num_agents, seed, init_planets, comet_speed)
        for slot, p in enumerate(planets0):
            sim.p_id[slot] = p[0]; sim.p_owner[slot] = p[1]
            sim.p_x[slot] = p[2]; sim.p_y[slot] = p[3]
            sim.p_r[slot] = p[4]; sim.p_ships[slot] = p[5]; sim.p_prod[slot] = p[6]
            sim.p_active[slot] = True
            orb_r = math.hypot(p[2] - CENTER, p[3] - CENTER)
            sim.p_orb_r[slot] = orb_r
            sim.p_init_a[slot] = math.atan2(p[3] - CENTER, p[2] - CENTER)
            sim.p_rot[slot] = (orb_r + p[4]) < ROTATION_RADIUS_LIMIT
        return sim

    def _planet_slot(self, pid, owner):
        idx = np.where(self.p_active & (self.p_id == pid) & (self.p_owner == owner))[0]
        return int(idx[0]) if len(idx) else -1

    def _free_fleet_slot(self):
        idx = np.where(~self.f_active)[0]
        return int(idx[0]) if len(idx) else -1

    def _drop_comet_slots(self, slots):
        for slot in slots:
            self.p_active[slot] = False
            self.slot_is_comet[slot] = False
            self.p_owner[slot] = -1
            self.p_ships[slot] = 0
        sset = set(slots)
        for g in self.comets:
            g["slots"] = [s for s in g["slots"] if s not in sset]
        self.comets = [g for g in self.comets if g["slots"]]

    def step_actions(self, actions):
        S = self.step

        # --- 0a. Comet expiry (before launch) ---
        expired = []
        for g in self.comets:
            if g["path_index"] >= len(g["paths"][0]):
                expired.extend(g["slots"])
        if expired:
            self._drop_comet_slots(expired)

        # --- 0b. Comet spawn ---
        if (self.step + 1) in COMET_SPAWN_STEPS:
            spawn_step = self.step + 1
            crng = random.Random(f"orbit_wars-comet-{self.seed}-{spawn_step}")
            cur_ids = {int(self.p_id[s]) for s in range(MAX_P)
                       if self.p_active[s] and self.slot_is_comet[s]}
            paths = generate_comet_paths(self.init_planets, self.ang_vel, spawn_step,
                                         cur_ids, self.comet_speed, rng=crng)
            if paths:
                comet_ships = min(crng.randint(1, 99), crng.randint(1, 99),
                                  crng.randint(1, 99), crng.randint(1, 99))
                next_id = int(self.p_id[self.p_active].max()) + 1
                free = [s for s in range(MAX_P) if not self.p_active[s]]
                g = {"slots": [], "paths": paths, "path_index": -1}
                for i in range(len(paths)):
                    slot = free[i]
                    self.p_id[slot] = next_id + i
                    self.p_owner[slot] = -1
                    self.p_x[slot] = -99.0; self.p_y[slot] = -99.0
                    self.p_r[slot] = COMET_RADIUS
                    self.p_ships[slot] = comet_ships
                    self.p_prod[slot] = COMET_PRODUCTION
                    self.p_active[slot] = True
                    self.p_rot[slot] = False
                    self.slot_is_comet[slot] = True
                    g["slots"].append(slot)
                self.comets.append(g)

        # --- 1. Launch ---
        for player in range(self.num_agents):
            for move in actions[player]:
                if len(move) != 3:
                    continue
                from_id, angle, ships = move
                ships = int(ships)
                slot = self._planet_slot(from_id, player)
                if slot < 0:
                    continue
                if self.p_ships[slot] >= ships and ships > 0:
                    self.p_ships[slot] -= ships
                    fs = self._free_fleet_slot()
                    if fs < 0:
                        raise RuntimeError("MAX_F exceeded — raise the cap")
                    self.f_id[fs] = self.next_fleet_id
                    self.f_owner[fs] = player
                    self.f_x[fs] = self.p_x[slot] + math.cos(angle) * (self.p_r[slot] + 0.1)
                    self.f_y[fs] = self.p_y[slot] + math.sin(angle) * (self.p_r[slot] + 0.1)
                    self.f_angle[fs] = angle
                    self.f_from[fs] = from_id
                    self.f_ships[fs] = ships
                    self.f_active[fs] = True
                    self.next_fleet_id += 1

        # --- 2. Production ---
        prod_mask = self.p_active & (self.p_owner != -1)
        self.p_ships[prod_mask] += self.p_prod[prod_mask]

        # --- 3. Planet end-of-tick positions ---
        p_new_x = self.p_x.copy()
        p_new_y = self.p_y.copy()
        rot_mask = self.p_active & self.p_rot  # comets have p_rot=False
        cur_a = self.p_init_a + self.ang_vel * S
        p_new_x = np.where(rot_mask, CENTER + self.p_orb_r * np.cos(cur_a), p_new_x)
        p_new_y = np.where(rot_mask, CENTER + self.p_orb_r * np.sin(cur_a), p_new_y)

        check_arr = self.p_active.copy()  # collision-checkable this tick?
        moved_expired = []
        for g in self.comets:
            g["path_index"] += 1
            idx = g["path_index"]
            plen = len(g["paths"][0])
            for i, slot in enumerate(g["slots"]):
                if not self.p_active[slot]:
                    continue
                if idx >= plen:
                    moved_expired.append(slot)
                    p_new_x[slot] = self.p_x[slot]
                    p_new_y[slot] = self.p_y[slot]
                    check_arr[slot] = True
                else:
                    oldx = self.p_x[slot]
                    p_new_x[slot] = g["paths"][i][idx][0]
                    p_new_y[slot] = g["paths"][i][idx][1]
                    check_arr[slot] = (oldx >= 0.0)  # first placement old=-99 -> skip

        active_pslots = np.where(self.p_active)[0]

        # --- 4. Fleet movement + swept collision ---
        combat = {}
        for fs in np.where(self.f_active)[0]:
            ships = self.f_ships[fs]
            speed = 1.0 + (self.max_speed - 1.0) * (math.log(ships) / math.log(1000)) ** 1.5
            speed = min(speed, self.max_speed)
            old_x, old_y = self.f_x[fs], self.f_y[fs]
            new_x = old_x + math.cos(self.f_angle[fs]) * speed
            new_y = old_y + math.sin(self.f_angle[fs]) * speed
            self.f_x[fs] = new_x; self.f_y[fs] = new_y

            hit = False
            for ps in active_pslots:
                if not check_arr[ps]:
                    continue
                if swept_pair_hit(old_x, old_y, new_x, new_y,
                                  self.p_x[ps], self.p_y[ps],
                                  p_new_x[ps], p_new_y[ps], self.p_r[ps]):
                    combat.setdefault(ps, []).append(fs)
                    self.f_active[fs] = False
                    hit = True
                    break
            if hit:
                continue
            if not (0 <= new_x <= BOARD_SIZE and 0 <= new_y <= BOARD_SIZE):
                self.f_active[fs] = False
                continue
            if point_to_segment_distance(CENTER, CENTER, old_x, old_y, new_x, new_y) < SUN_RADIUS:
                self.f_active[fs] = False

        # --- 5. Apply planet movement ---
        self.p_x = p_new_x
        self.p_y = p_new_y

        # --- 6. Drop comets that expired during movement (before combat) ---
        if moved_expired:
            self._drop_comet_slots(moved_expired)

        # --- 7. Combat ---
        for ps, fslots in combat.items():
            if not self.p_active[ps]:   # comet removed this tick
                continue
            player_ships = {}
            for fs in fslots:
                o = int(self.f_owner[fs])
                player_ships[o] = player_ships.get(o, 0) + self.f_ships[fs]
            ordered = sorted(player_ships.items(), key=lambda kv: kv[1], reverse=True)
            top_player, top_ships = ordered[0]
            if len(ordered) > 1:
                second = ordered[1][1]
                survivor_ships = 0 if ordered[0][1] == ordered[1][1] else top_ships - second
                survivor_owner = top_player if survivor_ships > 0 else -1
            else:
                survivor_owner, survivor_ships = top_player, top_ships
            if survivor_ships > 0:
                if self.p_owner[ps] == survivor_owner:
                    self.p_ships[ps] += survivor_ships
                else:
                    self.p_ships[ps] -= survivor_ships
                    if self.p_ships[ps] < 0:
                        self.p_owner[ps] = survivor_owner
                        self.p_ships[ps] = abs(self.p_ships[ps])

        self.step += 1

    def planets_by_id(self):
        out = {}
        for ps in np.where(self.p_active)[0]:
            out[int(self.p_id[ps])] = (
                int(self.p_owner[ps]), float(self.p_x[ps]), float(self.p_y[ps]),
                float(self.p_r[ps]), int(round(self.p_ships[ps])), int(self.p_prod[ps]),
            )
        return out

    def fleets_by_id(self):
        out = {}
        for fs in np.where(self.f_active)[0]:
            out[int(self.f_id[fs])] = (
                int(self.f_owner[fs]), float(self.f_x[fs]), float(self.f_y[fs]),
                float(self.f_angle[fs]), int(self.f_from[fs]), int(round(self.f_ships[fs])),
            )
        return out
