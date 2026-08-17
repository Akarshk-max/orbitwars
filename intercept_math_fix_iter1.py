import math
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet

# ==================== CONFIGURATION ====================
SUN_CENTER       = (50.0, 50.0)
SUN_RADIUS       = 10.0
ORBIT_LIMIT      = 50.0          # orbital_radius + planet_radius threshold
MAX_FLEET_SIZE   = 60            # hard cap on ships per launch
MAX_TURNS_AHEAD  = 150           # horizon for intercept search
SPAWN_EPSILON    = 0.5           # fleet spawns just outside planet radius

# Phase thresholds
PHASE_THRESHOLD_COUNT       = 4
PHASE_THRESHOLD_TOTAL_SHIPS = 40

# Turn counter (persists across agent calls inside a single episode)
_AGENT_STATE = {"turn": 0}

# ==================== BASIC HELPERS ====================

def is_static(planet):
    d = math.hypot(planet.x - SUN_CENTER[0], planet.y - SUN_CENTER[1])
    return (d + planet.radius) >= ORBIT_LIMIT


def get_fleet_speed(num_ships, max_speed=6.0):
    if num_ships <= 0:
        return 1.0
    speed = 1.0 + (max_speed - 1.0) * (math.log(num_ships) / math.log(1000)) ** 1.5
    return min(speed, max_speed)


def get_orbit_params(planet, initial_planets):
    """Return (orbital_radius, initial_angle) from the game-start snapshot."""
    ip_map = {ip[0]: ip for ip in initial_planets} if initial_planets else {}
    if planet.id in ip_map:
        ox, oy = ip_map[planet.id][2], ip_map[planet.id][3]
    else:
        ox, oy = planet.x, planet.y
    orb_r     = math.hypot(ox - SUN_CENTER[0], oy - SUN_CENTER[1])
    init_angle = math.atan2(oy - SUN_CENTER[1], ox - SUN_CENTER[0])
    return orb_r, init_angle


# ==================== POSITIONAL PRIMITIVES ====================

def planet_pos_at(orb_r, init_angle, angular_velocity, turn_offset, k):
    """Exact planet position at game-turn (turn_offset + k)."""
    a = init_angle + angular_velocity * (turn_offset + k)
    return (SUN_CENTER[0] + orb_r * math.cos(a),
            SUN_CENTER[1] + orb_r * math.sin(a))


def seg_to_point_dist(x1, y1, x2, y2, px, py):
    """
    Minimum distance from point (px,py) to the line segment (x1,y1)-(x2,y2).
    This is the engine's continuous collision check geometry.
    """
    dx, dy = x2 - x1, y2 - y1
    L = dx * dx + dy * dy
    if L == 0:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / L
    t = max(0.0, min(1.0, t))
    return math.hypot(x1 + t * dx - px, y1 + t * dy - py)


def arc_to_point_dist(fleet_x, fleet_y, orb_r, angle_before, angle_after):
    """
    Minimum distance from (fleet_x, fleet_y) to the arc swept by the planet
    during its step-6 rotation from angle_before to angle_after.

    The arc is short (ω ≈ 0.025-0.05 rad/turn) so no wrap-around needed.
    Three cases: projection lands inside arc, or nearest endpoint wins.
    """
    a_f = math.atan2(fleet_y - SUN_CENTER[1], fleet_x - SUN_CENTER[0])
    lo  = min(angle_before, angle_after)
    hi  = max(angle_before, angle_after)

    if lo <= a_f <= hi:
        # Radial projection is on the arc: distance = |r_fleet - orb_r|
        r_fleet = math.hypot(fleet_x - SUN_CENTER[0], fleet_y - SUN_CENTER[1])
        return abs(r_fleet - orb_r)
    else:
        # Nearest arc endpoint
        d1 = math.hypot(fleet_x - (SUN_CENTER[0] + orb_r * math.cos(angle_before)),
                        fleet_y - (SUN_CENTER[1] + orb_r * math.sin(angle_before)))
        d2 = math.hypot(fleet_x - (SUN_CENTER[0] + orb_r * math.cos(angle_after)),
                        fleet_y - (SUN_CENTER[1] + orb_r * math.sin(angle_after)))
        return min(d1, d2)


# ==================== SUN COLLISION CHECK ====================

def path_crosses_sun(x1, y1, x2, y2):
    """
    Returns True if the segment (x1,y1)-(x2,y2) comes within SUN_RADIUS
    of the sun — mirrors the engine's per-step sun check.
    """
    return seg_to_point_dist(x1, y1, x2, y2,
                              SUN_CENTER[0], SUN_CENTER[1]) < SUN_RADIUS


# ==================== CORE: VERIFIED INTERCEPT SOLVER ====================
# Design principle:
#   We scan every integer arrival turn k. For each k we ask: if we fire
#   a straight-heading fleet NOW aimed at where the planet WILL BE at turn k,
#   does the fleet's actual trajectory (fixed heading, fixed speed) produce a
#   contact event before or at turn k?
#
#   Contact is evaluated with the SAME geometry the engine uses:
#     Step 5 — segment check: fleet path segment on turn k vs planet position.
#     Step 6 — sweep check:   fleet end-of-turn position vs planet rotation arc.
#
#   Only turns that pass the contact check are accepted. The first such turn
#   is returned (earliest arrival = least production growth on the defender).

def find_intercept(src_x, src_y, target, angular_velocity, orb_r, init_angle,
                   n_ships, turn_offset, max_turns=MAX_TURNS_AHEAD):
    """
    Returns (heading, intercept_x, intercept_y, travel_turns) or None.

    src_x/y: TRUE launch position (already spawn-offset from source planet).
    """
    speed = get_fleet_speed(n_ships)
    R     = target.radius  # engine contact threshold

    if is_static(target):
        dist = math.hypot(target.x - src_x, target.y - src_y)
        k    = max(1, math.ceil(dist / speed))
        heading = math.atan2(target.y - src_y, target.x - src_x)
        return heading, target.x, target.y, k

    for k in range(1, max_turns + 1):
        # Where will the planet be at the END of turn k?
        tx, ty = planet_pos_at(orb_r, init_angle, angular_velocity, turn_offset, k)
        dist_needed = math.hypot(tx - src_x, ty - src_y)

        # Early-out: fleet can't reach even the planet's orbit yet
        if speed * k < dist_needed - R:
            continue

        # Heading aimed at planet's turn-k position
        heading = math.atan2(ty - src_y, tx - src_x)

        # Fleet positions at start and end of step k
        ox = src_x + speed * (k - 1) * math.cos(heading)
        oy = src_y + speed * (k - 1) * math.sin(heading)
        nx = src_x + speed * k       * math.cos(heading)
        ny = src_y + speed * k       * math.sin(heading)

        # --- Check: does any earlier step clip the sun? ---
        # (We only need to check once per k, not every prior step —
        #  if heading passes through sun at all, it does so on an early step.)
        if path_crosses_sun(src_x, src_y, nx, ny):
            continue  # entire heading is sun-blocked, skip

        # --- Step 5: fleet segment vs planet position at turn k ---
        seg = seg_to_point_dist(ox, oy, nx, ny, tx, ty)
        if seg <= R:
            return heading, tx, ty, k

        # --- Step 6: planet rotation arc vs fleet endpoint ---
        # Planet rotates from its turn-k position to turn-(k+1) position.
        # Any fleet parked at (nx,ny) during this rotation can be swept.
        angle_k   = init_angle + angular_velocity * (turn_offset + k)
        angle_k1  = init_angle + angular_velocity * (turn_offset + k + 1)
        sweep = arc_to_point_dist(nx, ny, orb_r, angle_k, angle_k1)
        if sweep <= R:
            return heading, tx, ty, k

    return None


# ==================== FIXED-POINT SHIP SOLVER ====================
# ship count -> speed -> travel_turns -> ships_needed -> speed -> ...
# Iterate to the true fixed point instead of one-shot guessing.

def solve_ships_and_intercept(source, target, angular_velocity, orb_r,
                               init_angle, turn_offset, available_ships,
                               max_iterations=6):
    """
    Returns (heading, ix, iy, travel_turns, final_ships) or None.

    Converges the (ships, turns) pair to a consistent fixed point, then
    verifies the resulting launch is achievable and profitable.
    """
    # Spawn-offset: true launch origin is just outside source planet's surface
    # We don't know heading yet, so we iterate:
    # iter 0 uses planet center (approximate), iter 1+ uses corrected source.
    src_cx, src_cy = source.x, source.y
    src_r          = source.radius

    ships = max(1, min(5, available_ships))   # seed: small starting guess

    last_ships = -1
    result     = None

    for _ in range(max_iterations):
        if ships == last_ships:
            break   # already converged
        last_ships = ships

        # Compute true source with spawn offset along current heading
        # (first iteration: no heading known yet, use center; subsequent: use heading)
        if result is not None:
            prev_heading = result[0]
            src_x = src_cx + (src_r + SPAWN_EPSILON) * math.cos(prev_heading)
            src_y = src_cy + (src_r + SPAWN_EPSILON) * math.sin(prev_heading)
        else:
            src_x, src_y = src_cx, src_cy

        result = find_intercept(src_x, src_y, target, angular_velocity,
                                orb_r, init_angle, ships, turn_offset)
        if result is None:
            return None

        heading, ix, iy, k = result

        # How many ships are needed to capture at the moment of arrival?
        if target.owner == -1:
            needed = target.ships + 1
        else:
            needed = target.ships + target.production * k + 1

        needed = max(1, min(needed, available_ships, MAX_FLEET_SIZE))
        ships  = needed

    if result is None:
        return None

    heading, ix, iy, k = result

    # Final needed ships (with converged k)
    if target.owner == -1:
        final_needed = target.ships + 1
    else:
        final_needed = target.ships + target.production * k + 1

    if final_needed > available_ships or final_needed > MAX_FLEET_SIZE:
        return None
    if final_needed <= 0:
        return None

    return heading, ix, iy, k, final_needed


# ==================== SCORING ====================

def score_move(move, phase):
    """
    Lower score = higher priority.
    Weighted combination of arrival time and target value.
    """
    turns = move['turns']
    prod  = move['target_production']
    owned = move['target_owner'] != -1   # enemy planet costs more ships, worth prioritizing

    if phase == "EXPANSION":
        # Speed dominates: get territory fast
        return turns - prod * 0.5
    else:
        # Value dominates: prefer high-production planets near home
        return turns - prod * 2.0 + (3.0 if owned else 0.0)


# ==================== MAIN AGENT ====================

def agent(obs):
    moves = []
    _AGENT_STATE["turn"] += 1
    turn_offset = _AGENT_STATE["turn"]

    # --- Parse observation ---
    if isinstance(obs, dict):
        player           = obs.get("player", 0)
        raw_planets      = obs.get("planets", [])
        raw_fleets       = obs.get("fleets", [])
        angular_velocity = obs.get("angular_velocity", 0.03)
        initial_planets  = obs.get("initial_planets", [])
        comet_ids        = set(obs.get("comet_planet_ids", []))
    else:
        player           = obs.player
        raw_planets      = obs.planets
        raw_fleets       = obs.fleets
        angular_velocity = obs.angular_velocity
        initial_planets  = obs.initial_planets
        comet_ids        = set(getattr(obs, "comet_planet_ids", []))

    planets = [Planet(*p) for p in raw_planets]

    fleets_parsed = [
        {'id': f[0], 'owner': f[1], 'x': f[2], 'y': f[3],
         'angle': f[4], 'from_planet_id': f[5], 'ships': f[6]}
        for f in raw_fleets
    ]

    my_planets = [p for p in planets if p.owner == player]
    if not my_planets:
        return moves

    # Precompute orbit params for all planets once
    orbit_cache = {}
    for p in planets:
        if not is_static(p):
            orbit_cache[p.id] = get_orbit_params(p, initial_planets)

    # --- Phase detection ---
    owned_count  = len(my_planets)
    total_ships  = (sum(p.ships for p in my_planets) +
                    sum(f['ships'] for f in fleets_parsed if f['owner'] == player))

    if owned_count <= PHASE_THRESHOLD_COUNT and total_ships <= PHASE_THRESHOLD_TOTAL_SHIPS:
        phase         = "EXPANSION"
        search_radius = float('inf')
    else:
        phase         = "GROWTH"
        search_radius = 30.0

    # Targets: never comets (they leave, ships die with them)
    targets = [p for p in planets if p.owner != player and p.id not in comet_ids]
    if not targets:
        return moves

    # --- Build candidate moves ---
    possible_moves = []

    for mine in my_planets:
        if mine.ships < 2:
            continue

        for target in targets:
            # Phase radius gate (use current position for initial filter)
            if math.hypot(target.x - mine.x, target.y - mine.y) > search_radius:
                continue

            # Get orbit params for this target
            if is_static(target):
                orb_r, init_angle = 0.0, 0.0   # unused for static
            else:
                orb_r, init_angle = orbit_cache.get(target.id,
                                        get_orbit_params(target, initial_planets))

            result = solve_ships_and_intercept(
                mine, target, angular_velocity,
                orb_r, init_angle, turn_offset,
                available_ships=mine.ships
            )

            if result is None:
                continue

            heading, ix, iy, travel_turns, final_ships = result

            # Bounds check on intercept point
            if not (0.0 <= ix <= 100.0 and 0.0 <= iy <= 100.0):
                continue

            move = {
                'from_id':          mine.id,
                'target_id':        target.id,
                'angle':            heading,
                'ships':            final_ships,
                'turns':            travel_turns,
                'target_production': target.production,
                'target_owner':     target.owner,
            }
            move['score'] = score_move(move, phase)
            possible_moves.append(move)

    # --- Select non-conflicting moves (one source, one target each) ---
    possible_moves.sort(key=lambda m: m['score'])

    launched_from    = set()
    targeted_planets = set()

    for move in possible_moves:
        if move['from_id']  in launched_from:
            continue
        if move['target_id'] in targeted_planets:
            continue

        moves.append([move['from_id'], move['angle'], move['ships']])
        launched_from.add(move['from_id'])
        targeted_planets.add(move['target_id'])

    return moves