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
DEFEND_PROD_FLOOR = 3       # always defend planets with prod >= this

# ==================== GEOMETRY ====================

def is_static(p):
    return math.hypot(p.x - SUN[0], p.y - SUN[1]) + p.radius >= ORBIT_LIM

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

# ==================== ORBIT INTERCEPT ====================
# Uses current planet position as starting angle — O(1), no turn estimation.

def orb_radius(p, initial_planets):
    m = {r[0]: r for r in initial_planets} if initial_planets else {}
    r = m.get(p.id)
    return math.hypot((r[2] if r else p.x) - SUN[0], (r[3] if r else p.y) - SUN[1])

def solve_intercept(sx, sy, target, ang_vel, initial_planets, num_ships):
    """Damped fixed-point iteration — always converges, never diverges."""
    speed = fleet_speed(num_ships)
    if is_static(target):
        d = dist_xy(sx, sy, target.x, target.y)
        return target.x, target.y, max(1, math.ceil(d / speed))
    orb_r = orb_radius(target, initial_planets)
    curr_angle = math.atan2(target.y - SUN[1], target.x - SUN[0])

    def pos(t):
        a = curr_angle + ang_vel * t
        return SUN[0] + orb_r * math.cos(a), SUN[1] + orb_r * math.sin(a)

    # Converge on intercept time with damping (0.6/0.4 split)
    t_est = max(1.0, dist_xy(sx, sy, target.x, target.y) / speed)
    for _ in range(25):
        px, py = pos(t_est)
        new_t = dist_xy(sx, sy, px, py) / speed
        if abs(new_t - t_est) < 0.05:
            break
        t_est = 0.6 * t_est + 0.4 * new_t

    # Refine to integer turns — check nearby candidates
    tt = max(1, round(t_est))
    best_tt, best_err = tt, float('inf')
    for c in range(max(1, tt - 2), tt + 4):
        cx, cy = pos(c)
        err = abs(max(1, math.ceil(dist_xy(sx, sy, cx, cy) / speed)) - c)
        if err < best_err:
            best_err, best_tt = err, c

    ix, iy = pos(best_tt)
    return ix, iy, best_tt

# ==================== COST CALCULATION ====================

def ships_needed(target, travel_turns):
    """Exact ships to capture, accounting for production during travel."""
    if target.owner == -1:
        return target.ships + 1
    return target.ships + target.production * travel_turns + 1

# ==================== STRATEGIC VALUE FUNCTION ====================
# Fixes: greedy expansion, no positional theory, overextension
#
# Scores targets on 5 dimensions:
#   1. Production (quadratic — compounding advantage)
#   2. Connectivity (reinforcement corridor potential)
#   3. Bridge value (does this connect two of my planets?)
#   4. Safety (enemy proximity risk)
#   5. Cluster (nearby neutrals for future expansion)

def strategic_value(target, my_planets, enemy_planets, neutrals):
    # 1. Production — quadratic to heavily favor high-prod planets
    prod_val = target.production ** 1.8

    # 2. Connectivity — nearest ally + count of allies in reinforcement range
    if my_planets:
        nearest_ally = min(dist(target, p) for p in my_planets)
        nearby_allies = sum(1 for p in my_planets if dist(target, p) < REINFORCE_RANGE)
        conn_val = (1.0 / (1.0 + nearest_ally / 20.0)) * (1.0 + 0.1 * nearby_allies)
    else:
        conn_val = 0.2

    # 3. Bridge value — does capturing this connect two of my planets?
    bridge_val = 1.0
    if len(my_planets) >= 2:
        bridges = 0
        for i, a in enumerate(my_planets[:8]):
            for b in my_planets[i + 1:8]:
                # Target is "between" a and b if triangle inequality is favorable
                if dist(a, target) + dist(target, b) < dist(a, b) * 1.2:
                    bridges += 1
        bridge_val = 1.0 + 0.2 * min(bridges, 3)

    # 4. Safety — prefer targets far from enemies
    if enemy_planets:
        nearest_enemy = min(dist(target, p) for p in enemy_planets)
        safety_val = 1.0 / (1.0 + 20.0 / (nearest_enemy + 1))
    else:
        safety_val = 1.0

    # 5. Cluster — nearby neutrals enable follow-up expansion
    cluster_val = 1.0 + 0.1 * sum(
        1 for n in neutrals if n.id != target.id and dist(target, n) < 25
    )

    return prod_val * conn_val * bridge_val * safety_val * cluster_val

# ==================== THREAT DETECTION ====================

def detect_threats(my_planets, enemy_fleets):
    """Identify which of my planets are being attacked."""
    threatened = {}
    for p in my_planets:
        for f in enemy_fleets:
            d = dist_xy(p.x, p.y, f['x'], f['y'])
            if d > 25:
                continue
            angle_to_planet = math.atan2(p.y - f['y'], p.x - f['x'])
            angle_diff = abs((f['angle'] - angle_to_planet + math.pi) % (2 * math.pi) - math.pi)
            if angle_diff < 0.35:
                threatened[p.id] = threatened.get(p.id, 0) + f['ships']
    return threatened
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
    fleets = [{
        "owner": f[1], "x": f[2], "y": f[3], "angle": f[4], "ships": f[6]
    } for f in raw_fleets]

    my_planets = [p for p in planets if p.owner == player]
    enemies = [p for p in planets if p.owner not in (player, -1)]
    neutrals = [p for p in planets if p.owner == -1 and p.id not in comet_ids]
    targets = [p for p in planets if p.owner != player and p.id not in comet_ids]
    enemy_fleets = [f for f in fleets if f['owner'] != player]

    if not my_planets or not targets:
        return moves

    launched = set()   # planet IDs that already fired this turn
    targeted = set()   # target IDs already assigned

    # ════════════════════════════════════════════════════════════
    # LAYER 1: DEFENSE
    # Fixes: weak pressure handling, no defense
    # Priority: defend high-production planets first
    # ════════════════════════════════════════════════════════════

    threatened = detect_threats(my_planets, enemy_fleets)

    for planet in sorted(my_planets, key=lambda p: -p.production):
        threat = threatened.get(planet.id, 0)
        # Skip if planet can hold on its own
        if threat <= planet.ships + planet.production * 2:
            continue
        # Sacrifice low-value planets if threat isn't overwhelming
        if planet.production < DEFEND_PROD_FLOOR and threat < planet.ships * 2:
            continue

        shortfall = threat - planet.ships + 5
        donors = sorted(
            [o for o in my_planets
             if o.id != planet.id and o.id not in launched and o.ships > 8],
            key=lambda o: dist(o, planet)
        )
        # Allow up to 2 donors for critical defense
        for donor in donors[:2]:
            send = min(donor.ships - MIN_GARRISON, max(shortfall, donor.ships // 2))
            if send > 0 and not sun_blocks(donor.x, donor.y, planet.x, planet.y):
                moves.append([donor.id, math.atan2(planet.y - donor.y, planet.x - donor.x), send])
                launched.add(donor.id)
                shortfall -= send
                if shortfall <= 0:
                    break

    # ════════════════════════════════════════════════════════════
    # LAYER 2: STRATEGIC CAPTURE
    # Fixes: greedy expansion, no positional theory, overextension
    # Scores all (source, target) pairs by ROI using strategic_value
    # ════════════════════════════════════════════════════════════

    # Pre-compute strategic values (once per target, not per pair)
    target_values = {t.id: strategic_value(t, my_planets, enemies, neutrals) for t in targets}

    # Pre-compute nearest ally distance per target (overextension filter)
    nearest_ally = {
        t.id: min(dist(t, p) for p in my_planets) if my_planets else 100.0
        for t in targets
    }

    candidates = []
    for src in my_planets:
        if src.id in launched or src.ships <= MIN_GARRISON + 2:
            continue
        # Don't strip ships from planets under attack
        if threatened.get(src.id, 0) > src.ships * 0.6:
            continue

        available = src.ships - MIN_GARRISON
        best_for_source = None

        for tgt in targets:
            if tgt.id in targeted:
                continue
            if dist(src, tgt) > MAX_DIST:
                continue
            # Overextension filter: skip far targets unless high-production
            if nearest_ally[tgt.id] > OVEREXTEND_LIMIT and tgt.production < 4:
                continue

            # Try multiple fleet sizes — balance speed vs. cost
            for fleet_size in [max(5, tgt.ships + 1), 15, 30, 50, available]:
                if fleet_size > available or fleet_size < 3:
                    continue
                ix, iy, tt = solve_intercept(src.x, src.y, tgt, ang_vel, initial_planets, fleet_size)
                if not (0 <= ix <= 100 and 0 <= iy <= 100):
                    continue
                if sun_blocks(src.x, src.y, ix, iy):
                    continue
                needed = ships_needed(tgt, tt)
                if needed > fleet_size:
                    continue

                # ROI = strategic value / investment (time × cost)
                roi = target_values[tgt.id] / max(1, tt * needed * 0.5)
                if tgt.owner == -1:
                    roi *= 1.4   # neutrals are cheaper to hold
                if tgt.production >= 4:
                    roi *= 1.2   # high-prod compounding advantage
                if tt <= 5:
                    roi *= 1.3   # quick capture bonus
                if tt > 25:
                    roi *= 0.5   # long travel = uncertainty

                if best_for_source is None or roi > best_for_source['roi']:
                    best_for_source = {
                        'from': src.id, 'target': tgt.id,
                        'angle': math.atan2(iy - src.y, ix - src.x),
                        'ships': needed, 'turns': tt, 'roi': roi,
                    }

        if best_for_source:
            candidates.append(best_for_source)

    # Execute best moves — one per source, best ROI first
    candidates.sort(key=lambda m: -m['roi'])
    for m in candidates:
        if m['from'] in launched or m['target'] in targeted:
            continue
        src = next((p for p in my_planets if p.id == m['from']), None)
        if not src or src.ships < m['ships'] + MIN_GARRISON:
            continue
        moves.append([m['from'], m['angle'], m['ships']])
        launched.add(m['from'])
        targeted.add(m['target'])

    # ════════════════════════════════════════════════════════════
    # LAYER 3: COORDINATED ATTACKS
    # Fixes: fleet fragmentation, weak concentration
    # Multi-source convergent attacks on high-value targets
    # ════════════════════════════════════════════════════════════

    high_value = sorted(
        [t for t in targets if t.id not in targeted and target_values.get(t.id, 0) > 5],
        key=lambda t: -target_values.get(t.id, 0)
    )[:3]

    for tgt in high_value:
        sources = []
        for src in my_planets:
            if src.id in launched or src.ships <= MIN_GARRISON + 2:
                continue
            ix, iy, tt = solve_intercept(
                src.x, src.y, tgt, ang_vel, initial_planets, src.ships - MIN_GARRISON
            )
            if not (0 <= ix <= 100 and 0 <= iy <= 100):
                continue
            if sun_blocks(src.x, src.y, ix, iy):
                continue
            sources.append((src, ix, iy, tt))

        if len(sources) < 2:
            continue

        sources.sort(key=lambda x: x[3])
        base_tt = sources[0][3]

        # Group sources that arrive within 2 turns of each other
        group = [s for s in sources if abs(s[3] - base_tt) <= 2]
        if len(group) < 2:
            continue

        total_avail = sum(s[0].ships - MIN_GARRISON for s in group)
        needed = ships_needed(tgt, base_tt)
        if total_avail < needed:
            continue

        # Launch coordinated wave
        remaining = needed
        for src, ix, iy, tt in group:
            send = min(src.ships - MIN_GARRISON, remaining + 1)
            if send > 0:
                moves.append([src.id, math.atan2(iy - src.y, ix - src.x), send])
                launched.add(src.id)
                remaining -= send
                if remaining <= 0:
                    break
        targeted.add(tgt.id)

    # ════════════════════════════════════════════════════════════
    # LAYER 4: REINFORCEMENT NETWORK
    # Fixes: economic collapse, no consolidation
    # Strengthen high-production planets with low garrison
    # ════════════════════════════════════════════════════════════

    for src in my_planets:
        if src.id in launched or src.ships < 15:
            continue

        # Find the most under-defended high-production ally
        best_ally, best_urgency = None, -1
        for ally in my_planets:
            if ally.id == src.id:
                continue
            urgency = ally.production * 5 / (ally.ships + 1)
            if urgency > best_urgency:
                best_urgency, best_ally = urgency, ally

        if (best_ally and best_ally.ships < 20
                and not sun_blocks(src.x, src.y, best_ally.x, best_ally.y)):
            send = max(1, src.ships // 3)
            moves.append([
                src.id,
                math.atan2(best_ally.y - src.y, best_ally.x - src.x),
                send
            ])
            launched.add(src.id)

    # ════════════════════════════════════════════════════════════
    # LAYER 5: PRESSURE
    # Fixes: reactive strategy, no tempo control
    # Surplus ships create threats on enemy territory
    # ════════════════════════════════════════════════════════════

    for src in my_planets:
        if src.id in launched or src.ships < 40 or not enemies:
            continue

        weakest_enemy = min(enemies, key=lambda e: e.ships)
        ix, iy, tt = solve_intercept(
            src.x, src.y, weakest_enemy, ang_vel, initial_planets, src.ships - MIN_GARRISON
        )
        if not (0 <= ix <= 100 and 0 <= iy <= 100):
            continue
        if sun_blocks(src.x, src.y, ix, iy):
            continue

        needed = ships_needed(weakest_enemy, tt)
        send = min(src.ships - MIN_GARRISON, max(needed, src.ships // 2))
        # Only send if we can actually capture — don't waste ships
        if send >= needed and send > 5:
            moves.append([src.id, math.atan2(iy - src.y, ix - src.x), send])
            launched.add(src.id)

    return moves