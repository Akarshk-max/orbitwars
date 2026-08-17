import math
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet
# ==================== CONSTANTS ====================
SUN = (50.0, 50.0)
SUN_R = 10.0
ORBIT_LIM = 50.0
MAX_DIST = 70.0
MIN_GARRISON = 3
REINFORCE_RANGE = 35.0      # planets within this are "connected"
OVEREXTEND_LIMIT = 45.0     # don't capture beyond this from nearest ally                                   # (unless production >= 4)
DEFEND_PROD_FLOOR = 3     
# this a to b radius based attack .defense strategy needs to be changed 
# we cant do coordinated attacks with this anything that beats chaos attack is controlled strategy 
def is_static(p):
    return math.hypot(p.x - SUN[0], p.y - SUN[1]) + p.radius >= ORBIT_LIM

# min is 1 and max speed is 6.0
def fleet_speed(n, mx=6.0):
    if n <= 0:
        return 1.0
    return min(mx, 1.0 + (mx - 1.0) * (math.log(max(n, 1)) / math.log(1000)) ** 1.5)

def sun_blocks(x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return math.hypot(x1 - SUN[0], y1 - SUN[1]) < SUN_R
    t = max(0.0, min(1.0, ((SUN[0] - x1) * dx + (SUN[1] - y1) * dy) / l2))
    return math.hypot(x1 + t * dx - SUN[0], y1 + t * dy - SUN[1]) < SUN_R


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def dist_xy(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)
def orb_radius(p, initial_planets):
    m = {r[0]: r for r in initial_planets} if initial_planets else {}
    r = m.get(p.id)
    return math.hypot((r[2] if r else p.x) - SUN[0], (r[3] if r else p.y) - SUN[1])
