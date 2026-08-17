from kaggle_environments.envs.orbit_wars.orbit_wars import Planet
import math
# ==================== CONSTANTS ====================
SUN = (50.0, 50.0)
SUN_R = 10.0
ORBIT_LIM = 50.0
# MAX_DIST = 70.0
# MIN_GARRISON = 3
# REINFORCE_RANGE = 35.0
# OVEREXTEND_LIMIT = 45.0
# DEFEND_PROD_FLOOR = 3
MAX_FLEET_SIZE = 200
INTERCEPT_HORIZON = 80       # turns to scan for intercepts
SPAWN_EPS = 0.5  

def is_static(p):
    return math.hypot(p.x - SUN[0], p.y - SUN[1]) + p.radius >= ORBIT_LIM 
def fleet_speed(n, mx=6.0):
    if n <= 0:
        return 1.0
    return min(mx, 1.0 + (mx - 1.0) * (math.log(max(n, 1)) / math.log(1000)) ** 1.5)  
def speed_to_ships(needed_speed):
    if needed_speed>6:
        return -1
    return  math.ceil(10**(((needed_speed-1)/5)**0.6667)*math.log(1000)) 


def sun_blocks(x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return math.hypot(x1 - SUN[0], y1 - SUN[1]) < SUN_R
    t = max(0.0, min(1.0, ((SUN[0] - x1) * dx + (SUN[1] - y1) * dy) / l2))
    return math.hypot(x1 + t * dx - SUN[0], y1 + t * dy - SUN[1]) < SUN_R
#  distance of point from a line 
def seg_to_point_dist(x1, y1, x2, y2, px, py):
    """Min distance from point to line segment — engine's contact geometry."""
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(x1 + t * dx - px, y1 + t * dy - py)   

def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)
def dist_xy(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)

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
def compute_intercept_arrays(sx, sy, target, ang_vel, orb_r, init_a, turn_offset):
    """
    Build the angle and fleet-cost arrays for a (source, target) pair.
    Returns list of (turn_i, angle, fleet_cost, intercept_ships, base_ships,
                     tx, ty) sorted by fleet_cost ascending.
    """
    static = is_static(target)
    results = []
    position=[]
    for i in range(1, INTERCEPT_HORIZON + 1):
        # Projected target position at turn_offset + i
        if static:
            tx, ty = target.x, target.y
        else:
            tx, ty = planet_pos_at(orb_r, init_a, ang_vel, turn_offset + i)
            position.append((tx,ty))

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
    for k in range(max(1, arrival_turn - 2), arrival_turn + 2):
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






