# Orbit Wars Devlog

---
## Session — May 28, 2026

### What we did
Rebuilt the intercept system from scratch. Replaced Newton-Raphson solver with array-based intercept scan. Analyzed game log 77632907 to find why the old agent had a 100% miss rate. Found and fixed 4 bugs: turn offset off-by-two, narrow verify window, arc angle wrapping, and arc normalization.

### What changed in the code
- **Removed**: `_STATE["turn"]` counter and all references. It drifted because observation at step N shows positions at t=N-1, not t=N, causing a +2 error on every prediction.
- **Added**: `derive_turn_offset()` — derives current game turn by matching an orbiting planet's observed angle to its initial angle. O(1) trig, always exact. Verified: step 8 → t=7, step 50 → t=49.
- **Replaced**: `solve_intercept()` (Newton-Raphson) → `compute_intercept_arrays()` + `solve_attack()`. New system builds two arrays over turns 1..80: `angle[i] = atan2(projected_target - source)` and `fleet[i] = max(intercept_ships[i], base_ships[i])`. Finds the cheapest feasible turn, verifies with segment geometry before emitting.
- **Fixed**: `arc_to_point_dist()` — old code used `lo <= af <= hi` which breaks when angles cross pi/-pi boundary. New code normalizes with `atan2(sin, cos)` and uses signed arc span.
- **Widened**: `verify_hit()` window from [arrival-2, arrival+2) to [arrival-3, arrival+4). Prevents valid shots from being rejected by integer rounding.
- **Added**: `speed_to_ships()` — inverse of `fleet_speed()`, used to compute minimum ships needed for a given intercept speed.
- **Kept**: All 5 strategic layers from Gemini code (defense, strategic capture, coordinated attacks, reinforcement, pressure) and their scoring functions.
- **Fixed**: Overextension filter — relaxed for empires with ≤3 planets so single-planet starts can expand.

### Current agent behavior
On each turn, the agent derives the current game turn from observed planet positions (no counter). It runs 5 layers in order: (1) Defense — detects incoming enemy fleets, sends reinforcements to threatened planets with production ≥ 3. (2) Strategic capture — for each (source, target) pair, builds intercept arrays over 80 turns, finds the cheapest fleet cost, verifies the shot with segment+sweep geometry, scores by ROI (strategic value / time × cost). (3) Coordinated attacks — multi-source convergent attacks on high-value targets. (4) Reinforcement — sends surplus ships to under-defended high-production allies. (5) Pressure — surplus ships (40+) attack weakest enemies. Key constants: MIN_GARRISON=3, INTERCEPT_HORIZON=80, MAX_FLEET_SIZE=200, SPAWN_EPS=0.5.

### What works
- Turn offset derivation: verified against game 77632907, step 8 returns t=7 (correct), step 50 returns t=49 (correct)
- Array-based intercept: finds cheapest feasible attack turn with no circularity
- Segment verification: confirms fleet path actually contacts planet radius before emitting
- Sweep check: detects planet-rotates-into-fleet hits with angle wrapping handled
- Ship conservation: agent holds ships when no verified shot exists (0 wasted ships in simulation)
- Timing: 30ms average on worst-case boards (10 planets × 25 targets × 80 turns), well within 1-second budget
- Simulated replay of game 77632907: would have captured planet 23 at step 7 (old agent missed everything), planet 15 at step 23

### What's broken / not yet done
- No real Kaggle submission tested yet — all verification is against replayed observations from the old agent's game
- Comet targeting is disabled (comets leave the board, ships die with them) — might be worth enabling for short-term production
- Coordinated attacks layer is mostly untested — hard to test without multi-planet scenarios from real games
- Defense layer uses simple fleet-heading detection (angle < 0.35 rad) — could miss flanking attacks
- No handling of 4-player games — current logic treats all non-self players as enemies equally
- Strategic value function is inherited from Gemini, not tuned — might misprior prioritize targets
- Moving source to moving target: the array scan uses source's current position, which is correct for the fleet (it launches from there), but doesn't account for the source planet moving away from the fired fleet's heading (shouldn't matter since fleet travels straight, but untested)

### Next session priorities
1. Submit to Kaggle and get a real game log with the fixed agent
2. Analyze that log with `/test` — confirm intercept hits in a live game
3. If hits confirmed: tune strategic value weights and ROI scoring
4. If hits still miss: check whether the engine's contact geometry exactly matches our segment check
5. Consider enabling comet interception for late-game bonus production

### Don'ts (things we tried that didn't work)
- **Don't use a turn counter** (`_STATE["turn"]`) — it drifts because observation at step N shows positions at t=N-1. The counter was off by +2 and caused a 100% miss rate on orbiting targets. Use `derive_turn_offset()` instead.
- **Don't use Newton-Raphson for intercept** — it finds continuous roots but the game uses integer turns. It can land in the wrong basin when the distance function oscillates (orbiting targets). The array scan over integer turns is more reliable and just as fast.
- **Don't check endpoint-only for hits** — the engine uses continuous segment checks along the fleet's per-step path. A fleet can clip a planet mid-step even if its endpoint is past it. Always use `seg_to_point_dist()`.
- **Don't use `lo <= af <= hi` for arc checks** — breaks when angles cross pi/-pi boundary. Always normalize with `atan2(sin, cos)`.
- **Don't fix ship count in one pass** — `ships → speed → travel_turns → ships_needed` is circular when combat ships add speed. The array approach (`fleet[i] = max(intercept_ships, base_ships)`) avoids this but may slightly overspend on high-production enemies. Acceptable tradeoff (3% waste worst case).
- **Don't target comets** — they leave the board and your ships die with them. The production gain (1/turn) is not worth the risk.