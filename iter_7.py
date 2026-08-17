import math
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet

# ==================== CONSTANTS ====================
SUN = (50.0, 50.0)
SUN_R = 10.0
ORBIT_LIM = 50.0
MIN_GARRISON = 3
MAX_FLEET_SIZE = 300
INTERCEPT_HORIZON = 80       # hard ceiling on turns to scan
SPAWN_EPS = 0.5              # fleet spawns just outside planet radius

# ==================== PERSISTENT STATE ====================
_UNDER_ATTACK = {}  # target_id → arrival_turn (absolute game turn)

# ==================== GEOMETRY ====================
def derive_turn_offset(planets, ang_vel, initial_planets):
    """Derive current turn from observed orbiting planet positions. O(1)."""
    if ang_vel == 0 or not initial_planets:
        return 0
    ip_map = {r[0]: r for r in initial_planets}
    for p in planets:
        d = math.hypot(p.x - SUN[0], p.y - SUN[1])
        if d + p.radius >= ORBIT_LIM:
            continue  # static
        ip = ip_map.get(p.id)
        if ip is None:
            continue
        orb_r = math.hypot(ip[2] - SUN[0], ip[3] - SUN[1])
        init_a = math.atan2(ip[3] - SUN[1], ip[2] - SUN[0])
        current_a = math.atan2(p.y - SUN[1], p.x - SUN[0])
        delta = (current_a - init_a) % (2 * math.pi)
        t = delta / ang_vel
        return round(t)
    return 0

def is_static(p):
    return math.hypot(p.x - SUN[0], p.y - SUN[1]) + p.radius >= ORBIT_LIM

def fleet_speed(n, mx=6.0):
    if n <= 0:
        return 1.0
    return min(mx, 1.0 + (mx - 1.0) * (math.log(max(n, 1)) / math.log(1000)) ** 1.5)

def speed_to_ships(speed):
    """Inverse of fleet_speed: minimum ships to achieve a given speed."""
    if speed <= 1.0:
        return 1
    if speed >= 6.0:
        return 1000
    return max(1, int(math.ceil(1000 ** (((speed - 1.0) / 5.0) ** (1.0 / 1.5)))))

def sun_blocks(x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return math.hypot(x1 - SUN[0], y1 - SUN[1]) < SUN_R
    t = max(0.0, min(1.0, ((SUN[0] - x1) * dx + (SUN[1] - y1) * dy) / l2))
    return math.hypot(x1 + t * dx - SUN[0], y1 + t * dy - SUN[1]) < SUN_R

def seg_to_point_dist(x1, y1, x2, y2, px, py):
    """Min distance from point to line segment — engine's contact geometry."""
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(x1 + t * dx - px, y1 + t * dy - py)

def arc_to_point_dist(fx, fy, orb_r, angle_before, angle_after):
    af = math.atan2(fy - SUN[1], fx - SUN[0])
    a0 = math.atan2(math.sin(angle_before), math.cos(angle_before))
    a1 = math.atan2(math.sin(angle_after), math.cos(angle_after))
    arc_span = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    t_af = (af - a0 + math.pi) % (2 * math.pi) - math.pi
    if arc_span > 0 and 0 <= t_af <= arc_span:
        return abs(math.hypot(fx - SUN[0], fy - SUN[1]) - orb_r)
    elif arc_span < 0 and arc_span <= t_af <= 0:
        return abs(math.hypot(fx - SUN[0], fy - SUN[1]) - orb_r)
    d0 = math.hypot(fx - (SUN[0] + orb_r * math.cos(a0)),
                    fy - (SUN[1] + orb_r * math.sin(a0)))
    d1 = math.hypot(fx - (SUN[0] + orb_r * math.cos(a1)),
                    fy - (SUN[1] + orb_r * math.sin(a1)))
    return min(d0, d1)

def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def dist_xy(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)

# ==================== ORBIT HELPERS ====================

def get_orbit_params(p, initial_planets):
    """(orbital_radius, initial_angle) from game-start snapshot."""
    ip_map = {r[0]: r for r in initial_planets} if initial_planets else {}
    r = ip_map.get(p.id)
    ox, oy = (r[2], r[3]) if r else (p.x, p.y)
    orb_r = math.hypot(ox - SUN[0], oy - SUN[1])
    init_a = math.atan2(oy - SUN[1], ox - SUN[0])
    return orb_r, init_a

def planet_pos_at(orb_r, init_a, ang_vel, turn):
    """Planet position at absolute game turn."""
    a = init_a + ang_vel * turn
    return SUN[0] + orb_r * math.cos(a), SUN[1] + orb_r * math.sin(a)

# ==================== PHASE COMPUTATION ====================

def compute_phase(src, planets, player, comet_ids):
    """
    Determine whether src is in expansion or attack phase based on its
    3 nearest non-comet neighbors and 2 nearest orbiting neighbors within 40 units.
    Attack phase = all those neighbors are owned by us.
    """
    non_comets = [p for p in planets if p.id not in comet_ids and p.id != src.id]
    nearest3 = sorted(non_comets, key=lambda p: dist(src, p))[:3]
    orb_near = sorted(
        [p for p in non_comets if not is_static(p) and dist(src, p) <= 40],
        key=lambda p: dist(src, p)
    )[:2]
    all3_own = len(nearest3) > 0 and all(p.owner == player for p in nearest3)
    if len(orb_near) >= 2:
        return "attack" if (all3_own and all(p.owner == player for p in orb_near)) else "expansion"
    return "attack" if all3_own else "expansion"

# ==================== FIXED-POINT INTERCEPT SOLVER ====================

def compute_intercept_fp(sx, sy, target, ang_vel, orb_r, init_a, turn_offset):
    """
    For each candidate turn i=1..N, run fixed-point iteration to find the
    converged (arrival_turn j, fleet_size, angle, target_x, target_y).

    Returns list of (j, fleet, angle, tx, ty) sorted by j ascending.
    """
    static = is_static(target)

    # Adaptive window: at minimum fleet speed=1, distance/1=max turns needed.
    # Use fleet_speed(5) as an optimistic cap.
    dist_now = dist_xy(sx, sy, target.x, target.y)
    N = min(INTERCEPT_HORIZON, max(15, math.ceil(dist_now / fleet_speed(5))))

    results = []

    for i in range(1, N + 1):
        # Seed: project target to turn i
        if static:
            tx_i, ty_i = target.x, target.y
        else:
            tx_i, ty_i = planet_pos_at(orb_r, init_a, ang_vel, turn_offset + i)

        if not (0.0 <= tx_i <= 100.0 and 0.0 <= ty_i <= 100.0):
            continue

        di = dist_xy(sx, sy, tx_i, ty_i)
        if di < 0.5:
            continue
        if target.owner == -1:
            garrison_i = target.ships + 1
        else:
            garrison_i = target.ships + target.production * i + 1
        fleet = max(speed_to_ships(di / i), garrison_i)
        # Fixed-point: iterate arrival time until convergence (max 7 rounds)
        d_prev = di
        j = i
        tx_j, ty_j = tx_i, ty_i

        for _ in range(10):
            spd = fleet_speed(fleet)
            j_new = max(1, math.ceil(d_prev / spd))
            j_new = min(j_new, INTERCEPT_HORIZON)
            if static:
                tx_new, ty_new = target.x, target.y
            else:
                tx_new, ty_new = planet_pos_at(orb_r, init_a, ang_vel, turn_offset + j_new)

            dj = dist_xy(sx, sy, tx_new, ty_new)

            if target.owner == -1:
                garrison_j = target.ships + 1
            else:
                garrison_j = target.ships + target.production * j_new + 1

            fleet_new = max(speed_to_ships(dj / j_new), garrison_j)

            if fleet_new - fleet < 1e-6 and j_new -j< 1e-6:
                break

            fleet = fleet_new
            j = j_new
            d_prev = dj
            tx_j, ty_j = tx_new, ty_new

        if not (0.0 <= tx_j <= 100.0 and 0.0 <= ty_j <= 100.0):
            continue

        angle = math.atan2(ty_j - sy, tx_j - sx)
        results.append((j, fleet, angle, tx_j, ty_j))

    results.sort(key=lambda r: r[0])
    return results


# ==================== VERIFICATION ====================

def verify_hit(sx, sy, heading, n_ships, target, ang_vel, orb_r, init_a,
               turn_offset, arrival_turn):
    """
    Verify a shot actually connects using the engine's real geometry:
      Step 5 — segment check (fleet flies into planet)
      Step 6 — sweep check (planet rotates into fleet)
    Returns True if confirmed hit.
    """
    speed = fleet_speed(n_ships)
    static = is_static(target)

    for k in range(max(1, arrival_turn - 3), arrival_turn + 4):
        if k < 1:
            continue

        ox = sx + speed * (k - 1) * math.cos(heading)
        oy = sy + speed * (k - 1) * math.sin(heading)
        nx = sx + speed * k * math.cos(heading)
        ny = sy + speed * k * math.sin(heading)

        if not (0 <= nx <= 100 and 0 <= ny <= 100):
            continue

        if static:
            tx, ty = target.x, target.y
        else:
            tx, ty = planet_pos_at(orb_r, init_a, ang_vel, turn_offset + k)

        seg = seg_to_point_dist(ox, oy, nx, ny, tx, ty)
        if seg <= target.radius:
            return True

        if not static:
            a_k = init_a + ang_vel * (turn_offset + k)
            a_k1 = init_a + ang_vel * (turn_offset + k + 1)
            sw = arc_to_point_dist(nx, ny, orb_r, a_k, a_k1)
            if sw <= target.radius:
                return True

    return False


# ==================== ATTACK SOLVER ====================

def solve_attack(source, target, ang_vel, initial_planets, turn_offset,
                 available_ships):
    """
    Fixed-point intercept solver.
    Returns (angle, ships_to_send, travel_turns) or None.

    1. Build fixed-point candidates sorted by arrival time j
    2. For each feasible candidate: sun check, spawn offset, verify (orbiting only)
    3. Return first verified shot, else None.
    """
    if is_static(target):
        orb_r, init_a = 0.0, 0.0
    else:
        orb_r, init_a = get_orbit_params(target, initial_planets)

    sx, sy = source.x, source.y

    candidates = compute_intercept_fp(
        sx, sy, target, ang_vel, orb_r, init_a, turn_offset
    )

    cap = min(available_ships, MAX_FLEET_SIZE)

    for j, fleet_cost, angle, tx, ty in candidates:
        if fleet_cost > cap:
            continue

        if sun_blocks(sx, sy, tx, ty):
            continue

        spawn_x = sx + (source.radius + SPAWN_EPS) * math.cos(angle)
        spawn_y = sy + (source.radius + SPAWN_EPS) * math.sin(angle)
        true_angle = math.atan2(ty - spawn_y, tx - spawn_x)

        if sun_blocks(spawn_x, spawn_y, tx, ty):
            continue

        if not is_static(target):
            hit = verify_hit(
                spawn_x, spawn_y, true_angle, fleet_cost,
                target, ang_vel, orb_r, init_a,
                turn_offset, j
            )
            if not hit:
                continue

        return true_angle, fleet_cost, j

    return None


# ==================== MAIN AGENT ====================

def agent(obs):
    moves = []

    # ── Parse observation ──
    if isinstance(obs, dict):
        player = obs.get("player", 0)
        raw_planets = obs.get("planets", [])
        raw_fleets = obs.get("fleets", [])
        ang_vel = obs.get("angular_velocity", 0.03)
        initial_planets = obs.get("initial_planets", [])
        comet_ids = set(obs.get("comet_planet_ids", []))
    else:
        player = obs.player
        raw_planets = obs.planets
        raw_fleets = obs.fleets
        ang_vel = obs.angular_velocity
        initial_planets = obs.initial_planets
        comet_ids = set(getattr(obs, "comet_planet_ids", []))

    planets = [Planet(*p) for p in raw_planets]
    turn_offset = derive_turn_offset(planets, ang_vel, initial_planets)

    my_planets = [p for p in planets if p.owner == player]
    enemies = [p for p in planets if p.owner not in (player, -1)]
    neutrals = [p for p in planets if p.owner == -1 and p.id not in comet_ids]

    if not my_planets:
        return moves

    # ── Prune stale under_attack entries ──
    for tid in list(_UNDER_ATTACK):
        if turn_offset > _UNDER_ATTACK[tid]:
            del _UNDER_ATTACK[tid]

    # Sources sorted by production descending (highest-value planets fire first)
    sources = sorted(my_planets, key=lambda p: -p.production)

    for src in sources:
        phase = compute_phase(src, planets, player, comet_ids)
        if phase == "expansion":
            targets = neutrals
        else:
            targets = neutrals + enemies

        targets = [t for t in targets if t.id not in _UNDER_ATTACK]
        if not targets:
            continue

        available = src.ships - MIN_GARRISON
        if available < 1:
            continue

        # Pick the target with the minimum converged arrival time j
        best = []  # (j, angle, ships, tgt)
        for tgt in targets:
            result = solve_attack(src, tgt, ang_vel, initial_planets,
                                  turn_offset, available)
            if result is None:
                continue
            # angle,ships,j= result
            a=result
            if a[1] > available:
                continue
            if best is None or a[2] < best[0]:
                best.append( (a[2], a[0], a[1], tgt))

        if best is not None:
            best.sort(key=lambda r: r[0])
            left_ships=available
            for b in best:
                j, angle, ships, tgt = b
                if ships < left_ships:
                    if tgt.id not in _UNDER_ATTACK:
                       moves.append([src.id, angle, left_ships])
                       _UNDER_ATTACK[tgt.id] = turn_offset + j
                       left_ships -= ships
                    continue
    return moves
