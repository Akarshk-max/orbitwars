import math
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet

# ==================== CONSTANTS ====================
SUN = (50.0, 50.0)
SUN_R = 10.0
ORBIT_LIM = 50.0
MIN_GARRISON = 3
MAX_FLEET_SIZE = 200
INTERCEPT_HORIZON = 80       # turns to scan for intercepts
SPAWN_EPS = 0.5              # fleet spawns just outside planet radius
COMMIT_ANGLE_TOL = 0.35      # radians — max heading error to count a fleet as committed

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
    # Normalize angle_before/after to [-pi, pi]
    a0 = math.atan2(math.sin(angle_before), math.cos(angle_before))
    a1 = math.atan2(math.sin(angle_after), math.cos(angle_after))
    # Check if af is within the short arc from a0 to a1
    # Use angular difference to handle wrapping
    arc_span = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi  # signed, small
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

# ==================== ARRAY-BASED INTERCEPT SOLVER ====================
#
# For source S and target T, build two arrays over turns i=1..N:
#
#   angle[i]  = atan2(Ty(i) - sy, Tx(i) - sx)
#
#   fleet[i]  = max(intercept_ships[i], base_ships[i])
#     where:
#       dist[i]            = hypot(Tx(i)-sx, Ty(i)-sy)
#       intercept_speed[i] = dist[i] / i
#       intercept_ships[i] = speed_to_ships(intercept_speed[i])
#       base_ships[i]      = garrison at turn i (+1 to capture)
#
# fleet[i] has a valley. The minimum is the optimal attack turn.
# After choosing i_opt, verify with segment/sweep geometry.

def compute_intercept_arrays(sx, sy, target, ang_vel, orb_r, init_a, turn_offset):
    """
    Build the angle and fleet-cost arrays for a (source, target) pair.
    Returns list of (turn_i, angle, fleet_cost, intercept_ships, base_ships,
                     tx, ty) sorted by fleet_cost ascending.
    """
    static = is_static(target)
    results = []

    for i in range(1, INTERCEPT_HORIZON + 1):
        # Projected target position at turn_offset + i
        if static:
            tx, ty = target.x, target.y
        else:
            tx, ty = planet_pos_at(orb_r, init_a, ang_vel, turn_offset + i)

        # Bounds check on projected position
        if not (0.0 <= tx <= 100.0 and 0.0 <= ty <= 100.0):
            continue

        # dist[i]
        d = dist_xy(sx, sy, tx, ty)
        if d < 0.5:
            continue  # too close, degenerate

        # intercept_speed[i] = dist / i
        ispeed = d / i

        # intercept_ships[i] — min fleet for that speed
        iships = speed_to_ships(ispeed)

        # base_ships[i] — garrison at arrival + 1 to capture
        if target.owner == -1:
            bships = target.ships + 1
        else:
            bships = target.ships + target.production * i + 1

        # fleet[i] = max(intercept, base)
        fleet_cost = max(iships, bships)

        # angle[i]
        angle = math.atan2(ty - sy, tx - sx)

        results.append((i, angle, fleet_cost, iships, bships, tx, ty))

    # Sort by fleet_cost so caller gets cheapest first
    results.sort(key=lambda r: r[2])
    return results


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

    # Check each step from 1 to arrival_turn for a hit
    # (the fleet might clip the planet on an earlier step too)
    for k in range(max(1, arrival_turn - 3), arrival_turn + 4):
        if k < 1:
            continue

        # Fleet segment this step
        ox = sx + speed * (k - 1) * math.cos(heading)
        oy = sy + speed * (k - 1) * math.sin(heading)
        nx = sx + speed * k * math.cos(heading)
        ny = sy + speed * k * math.sin(heading)

        # Out of bounds?
        if not (0 <= nx <= 100 and 0 <= ny <= 100):
            continue

        # Planet position at turn k
        if static:
            tx, ty = target.x, target.y
        else:
            tx, ty = planet_pos_at(orb_r, init_a, ang_vel, turn_offset + k)

        # Step 5: fleet path segment vs planet
        seg = seg_to_point_dist(ox, oy, nx, ny, tx, ty)
        if seg <= target.radius:
            return True

        # Step 6: planet rotation arc vs fleet endpoint (orbiting targets only)
        if not static:
            a_k = init_a + ang_vel * (turn_offset + k)
            a_k1 = init_a + ang_vel * (turn_offset + k + 1)
            sw = arc_to_point_dist(nx, ny, orb_r, a_k, a_k1)
            if sw <= target.radius:
                return True

    return False


def solve_attack(source, target, ang_vel, initial_planets, turn_offset,
                 available_ships):
    """
    Full array-based intercept solver.
    Returns (angle, ships_to_send, travel_turns) or None.

    1. Build arrays → find cheapest feasible turn
    2. Verify with segment/sweep geometry
    3. If verified, return. Else try next cheapest. Else None (hold ships).
    """
    if is_static(target):
        orb_r, init_a = 0.0, 0.0
    else:
        orb_r, init_a = get_orbit_params(target, initial_planets)

    # Source position (use center for array computation)
    sx, sy = source.x, source.y

    # Build the intercept arrays
    candidates = compute_intercept_arrays(
        sx, sy, target, ang_vel, orb_r, init_a, turn_offset
    )

    cap = min(available_ships, MAX_FLEET_SIZE)

    for turn_i, angle, fleet_cost, iships, bships, tx, ty in candidates:
        # Feasibility: can we afford it?
        if fleet_cost > cap:
            continue

        # Sun check
        if sun_blocks(sx, sy, tx, ty):
            continue

        # Compute spawn-offset source (fleet launches from planet surface)
        spawn_x = sx + (source.radius + SPAWN_EPS) * math.cos(angle)
        spawn_y = sy + (source.radius + SPAWN_EPS) * math.sin(angle)

        # Recompute angle from true spawn point
        true_angle = math.atan2(ty - spawn_y, tx - spawn_x)

        # Sun check from true spawn
        if sun_blocks(spawn_x, spawn_y, tx, ty):
            continue

        # Verification gate — never emit an unverified shot
        if not is_static(target):
            hit = verify_hit(
                spawn_x, spawn_y, true_angle, fleet_cost,
                target, ang_vel, orb_r, init_a,
                turn_offset, turn_i
            )
            if not hit:
                continue

        return true_angle, fleet_cost, turn_i

    return None


# ==================== IN-FLIGHT COMMITTED TRACKING ====================

def build_committed(my_fleets_raw, planets, player):
    """
    Scan all friendly in-flight fleets and identify their intended target planet
    by heading-angle matching. Accumulate total ships committed per target.

    Returns dict: planet_id -> total friendly ships already inbound.

    A planet with committed[id] >= its garrison + 1 is "spoken for" —
    don't fire another fleet at it.

    Matching rule: for each fleet, find the non-own planet whose direction
    from the fleet's current position has the smallest angle difference
    from the fleet's heading, requiring:
      - angle difference < COMMIT_ANGLE_TOL (0.35 rad ≈ 20 degrees)
      - planet is ahead of the fleet (dot product > 0)
    """
    committed = {}
    for f in my_fleets_raw:
        # Fleet raw format: [id, owner, x, y, angle, from_planet_id, ships]
        fx, fy, fangle, fships = f[2], f[3], f[4], f[6]

        best_pid = None
        best_diff = COMMIT_ANGLE_TOL  # only accept matches within tolerance

        for p in planets:
            if p.owner == player:
                continue  # don't track own planets as targets
            dx, dy = p.x - fx, p.y - fy
            d = math.hypot(dx, dy)
            if d < 0.5:
                continue
            # Fleet must be moving toward this planet, not away
            dot = dx * math.cos(fangle) + dy * math.sin(fangle)
            if dot <= 0:
                continue
            angle_to = math.atan2(dy, dx)
            diff = abs((fangle - angle_to + math.pi) % (2 * math.pi) - math.pi)
            if diff < best_diff:
                best_diff = diff
                best_pid = p.id

        if best_pid is not None:
            committed[best_pid] = committed.get(best_pid, 0) + fships

    return committed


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

    # ── Build committed map from all currently in-flight friendly fleets ──
    # committed[planet_id] = total friendly ships already heading there.
    # A planet is "spoken for" if committed ships >= ships needed to capture it.
    my_fleets_raw = [f for f in raw_fleets if f[1] == player]
    committed = build_committed(my_fleets_raw, planets, player)

    launched = set()   # source planet ids that have fired this turn
    targeted = set()   # target planet ids claimed this turn

    # Sources sorted by available ships descending (richest fires first)
    sources_sorted = sorted(my_planets, key=lambda p: -(p.ships - MIN_GARRISON))

    # ════════════════════════════════════════════════════════════
    # PHASE 1: EXPANSION — capture neutrals (cheapest first)
    # ════════════════════════════════════════════════════════════
    neutrals_sorted = sorted(neutrals, key=lambda p: p.ships)

    for src in sources_sorted:
        available = src.ships - MIN_GARRISON
        if available < 1:
            continue
        for tgt in neutrals_sorted:
            if tgt.id in targeted:
                continue
            # Skip if already enough ships inbound to capture this neutral.
            # Neutrals don't produce, so garrison is fixed at tgt.ships.
            if committed.get(tgt.id, 0) >= tgt.ships + 1:
                continue

            result = solve_attack(src, tgt, ang_vel, initial_planets,
                                  turn_offset, available)
            if result is None:
                continue
            angle, ships_needed, tt = result
            if ships_needed > available:
                continue

            moves.append([src.id, angle, ships_needed])
            launched.add(src.id)
            targeted.add(tgt.id)
            # Update committed so later sources in this same turn see this target
            # as already claimed and don't double-fire.
            committed[tgt.id] = committed.get(tgt.id, 0) + ships_needed
            break

    # ════════════════════════════════════════════════════════════
    # PHASE 2: ATTACK — hit enemies (weakest first)
    # ════════════════════════════════════════════════════════════
    enemies_sorted = sorted(enemies, key=lambda p: p.ships)

    for src in sources_sorted:
        if src.id in launched:
            continue
        available = src.ships - MIN_GARRISON
        if available < 1:
            continue
        for tgt in enemies_sorted:
            if tgt.id in targeted:
                continue
            # Skip if committed ships already exceed current enemy garrison.
            # Conservative: ignores enemy production/reinforcement during transit,
            # but prevents the worst of the double-spending.
            if committed.get(tgt.id, 0) >= tgt.ships + 1:
                continue

            result = solve_attack(src, tgt, ang_vel, initial_planets,
                                  turn_offset, available)
            if result is None:
                continue
            angle, ships_needed, tt = result
            if ships_needed > available:
                continue

            moves.append([src.id, angle, ships_needed])
            launched.add(src.id)
            targeted.add(tgt.id)
            committed[tgt.id] = committed.get(tgt.id, 0) + ships_needed
            break

    return moves
