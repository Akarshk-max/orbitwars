# Orbit Wars — Forensic Project Reconstruction & Resume Dossier

Reconstructed from source, training logs, checkpoints, gate-result JSON, and the
project devlog. Every technical claim is tagged with a confidence level.

---

## 1. Executive Summary

Orbit Wars is a Kaggle real-time-strategy competition: a 500-turn, continuous 2D
game on a 100×100 board where 2 or 4 players capture orbiting planets by
launching fleets that travel in straight lines at speed determined by fleet size.

The project ran in four stages over roughly one month (late May – late June 2026):

1. **Heuristic agents** with an analytic orbital-interception solver, evolved
   across five recoverable generations plus one documented-but-deleted predecessor.
2. **A frame-exact JAX reimplementation of the competition engine** for fast
   parallel simulation (150,104 env-steps/sec measured on GPU).
3. **A custom-written PPO self-play trainer** (no RL library) driving a 165,841-parameter
   entity transformer, trained across two runs totalling **1.55 billion environment
   steps / ~7.96 million completed games**.
4. **A 4-player two-stream transformer** — designed, built, and parity-validated,
   but **never trained beyond CPU smoke tests**.

Final competition placement: **38th of 4,404** (user-reported; no leaderboard
artifact exists in the workspace).

Three memory corrections this reconstruction establishes:
- "~1.5 billion games" is actually **1.55 billion environment steps**; the game
  count is ~7.96 million.
- **Newton-Raphson was used and then removed**, but no Newton-Raphson code
  survives; the earliest recoverable solver is a *damped fixed-point iteration*.
- The **4v4 agent was built but not trained**. The shipped submission plays
  4-player games with the 2-player model, zero-shot.

---

## 2. Evidence & Confidence Legend

| Tag | Meaning |
|---|---|
| **CONFIRMED** | Directly readable in source, checkpoint, log file, or result JSON. Cited. |
| **STRONGLY SUPPORTED** | Not in one place, but forced by two or more independent artifacts. |
| **UNCERTAIN** | Remembered or implied, but artifacts do not settle it. |
| **NOT FOUND** | No artifact supports it. Not claimable. |
| **CONTRADICTED** | Artifacts actively disprove the recollection. |

The workspace is **not a git repository** — no commit history, branches, or
authorship metadata exist. Chronology is reconstructed from `devlog.md` session
entries, file modification times, and checkpoint step counters.

---

## 3. Chronological Project Evolution

| Stage | Date (devlog) | Artifact | What it was |
|---|---|---|---|
| Pre-history | before May 28 | *deleted* | Newton-Raphson intercept solver + turn counter. 100% miss rate on orbiting targets. **Known only from devlog.** |
| S0 | ~May 28 | `intercept_math_fix_iter1.py` | First surviving full agent: phase logic, `find_intercept`, 150-turn horizon, `MAX_FLEET_SIZE=60` |
| S1 | ~May 28 | `main.py`, `main_rerwrite.py` | Damped fixed-point intercept; 5-layer tactical stack (defense→capture→coordinated→reinforce→pressure); multiplicative 5-term strategic value function |
| S2 | ~May 29 | `iter_5.py`, `my_work.py` | **Array-scan solver** replaces iteration; `derive_turn_offset` replaces the drifting turn counter; segment+sweep hit verification |
| S3 | ~May 29 | `iter_6.py` | Fleet commitment tracking (angle-matched) — found broken for orbiting targets |
| S4 | ~May 30 | `iter_7.py` | **2-pass fixed-point solver** (`compute_intercept_fp`); persistent `_UNDER_ATTACK` commitment registry; adaptive horizon. Also introduced a `compute_phase` gate later proven to be a permanent embargo bug |
| S5 | — | `iter_8.py` | Phase gate removed; `MAX_FLEET_SIZE` 300→200 |
| S6 | — | `iter_9.py` | `ENEMY_GARRISON_MARGIN = 1.2` safety multiplier. **Final heuristic; later used as the RL agent's benchmark opponent** |
| RL-0 | Jun ~10 | `oracle.py`, `sim_numpy.py`, `sim_jax.py`, `map_bank.py`, parity tests | Fast simulator, frame-exact vs. real engine |
| RL-1 | Jun 11 | `features.py`, `model.py`, `actions.py`, `train.py` | Full PPO stack built in one session |
| RL-2 | Jun 11–12 | `metrics.jsonl` | Run 1: 886 updates, 348M steps. Entropy collapsed to 0.12; seat-1 win rate 15% |
| RL-3 | Jun 12–13 | `run_2_outputs/` | Run 2: seat randomization + entropy-target controller + 8 predators. 894 upd, 351M steps |
| RL-4 | Jun 14–15 | `run2_phase_2_outputs/` | Phase 2: warm-start, entropy target 1.8 → 842M cumulative steps |
| RL-5 | Jun 17–20 | `run2_phase_3_outputs/` | Phase 3: cosine entropy anneal → 1.202B cumulative steps. **Shipped** |
| 4P | Jun 17–20 | `features_4p.py`, `model_4p.py`, `train_4p.py`, `jax_parity_test_4p.py` | 4-player stack built + parity-validated; **training never run** |

---

## 4. Heuristic Agent Reconstruction

**CONFIRMED** — `main.py:152` five-layer decision stack, executed in fixed order:

1. **Defense** — `detect_threats` (`main.py:137`): for each owned planet, any enemy
   fleet within distance 25 whose heading is within 0.35 rad of the bearing to
   that planet counts as inbound; ships are summed per target. Planets with
   `production >= DEFEND_PROD_FLOOR (3)` are always reinforced.
2. **Strategic capture** — scored by `strategic_value` (`main.py:98`), a
   *multiplicative* 5-term score:
   - `production ** 1.8` (superlinear — compounding advantage)
   - connectivity: `1/(1 + nearest_ally/20) × (1 + 0.1 × allies_within_35)`
   - bridge value: counts pairs of owned planets `(a,b)` where
     `d(a,t) + d(t,b) < 1.2 × d(a,b)` — i.e. the target lies near the segment
     between two of mine; capped at 3, `1 + 0.2 × bridges`
   - safety: `1/(1 + 20/(nearest_enemy + 1))`
   - cluster: `1 + 0.1 × neutrals_within_25`
3. **Coordinated attacks** — multi-source convergent strikes on high-value targets
4. **Reinforcement** — surplus to under-defended high-production allies
5. **Pressure** — 40+ ship surpluses attack weakest enemies

**CONFIRMED** — Constants: `MIN_GARRISON=3`, `REINFORCE_RANGE=35.0`,
`OVEREXTEND_LIMIT=45.0`, `MAX_DIST=70.0`, `INTERCEPT_HORIZON=80`,
`MAX_FLEET_SIZE=200`, `SPAWN_EPS=0.5`.

**CONFIRMED** — `derive_turn_offset` (`iter_5.py:14` onward): recovers the absolute
game turn by matching an orbiting planet's *observed* angle against its
game-start angle. This replaced a stateful turn counter that drifted +2 because
the observation at step *N* reports positions at *t = N−1*. The devlog records
the counter caused a **100% intercept miss rate** on orbiting targets.

**CONFIRMED** — `iter_7.py:110` `compute_phase` was a real, diagnosed bug: it
required a source's nearest 3 planets to all be owned, which never occurs on
20–36-planet orbital maps. Instrumented trace: **564/564 decisions returned
"expansion"** across `log_29_2`, and since expansion excluded enemies, sources
that could not afford any neutral froze permanently. Removed in `iter_8.py`.

**CONFIRMED (devlog, `agent_logs/`)** — measured heuristic behaviour:
- Intercept hit rate **94–96%** across games 1–3, verified by fleet-disappearance
  and ownership-change tracking in game logs
- Worst-case decision latency **~30 ms** (10 planets × 25 targets × 80 turns)
  against a 1-second per-turn budget
- Failure mode found by log analysis: enemy fired **444 fleets vs. our 98** in
  game 3 (4.5:1 volume deficit) — the structural limitation that motivated RL

---

## 5. Interception Solver Reconstruction

This is the deepest single technical thread in the project: **five distinct
solver formulations**, each replacing a specific, diagnosed failure of its
predecessor.

### The physics being solved

Fleet speed is a nonlinear function of fleet size (`main.py:19`, engine-exact):

```
speed(n) = min(6.0, 1.0 + 5.0 × (ln(n) / ln(1000))^1.5)
```

Targets orbit the sun at fixed angular velocity ω ∈ [0.025, 0.05] rad/turn:

```
pos(t) = (50 + r·cos(a₀ + ωt),  50 + r·sin(a₀ + ωt))
```

The core difficulty is a **genuine circular dependency**: ships → speed →
travel time → garrison at arrival (target produces during transit) → ships
needed. And the target is *moving on an arc*, not a straight line.

Additional engine constraints: fleets die crossing the sun (radius 10); the
engine uses **continuous swept collision** over the whole path segment, not
endpoint checks; and orbiting planets can *rotate into* a stationary fleet.

### Solver v0 — Newton–Raphson — **NOT FOUND (code); STRONGLY SUPPORTED (existence)**

No Newton-Raphson code survives anywhere in the workspace. Its existence and
removal are documented in two independent places:
- `devlog.md`: *"Replaced: `solve_intercept()` (Newton-Raphson) → `compute_intercept_arrays()` + `solve_attack()`"*
- `rl_approach/actions.py:13` refers back to *"the same wrong-basin family as the devlog's Newton-Raphson don't"*

Documented failure reason: **it finds continuous roots, but the game advances in
integer turns, and it lands in the wrong basin when the distance function
oscillates** (which it does for orbiting targets). Parameters, convergence
criteria, and initial guesses are **NOT DETERMINED FROM AVAILABLE ARTIFACTS**.

### Solver v1 — Damped fixed-point iteration — **CONFIRMED** (`main.py:46`)

```
t ← 0.6·t + 0.4·(‖S − P(t)‖ / speed)     max 25 iters, tol 0.05
```

Then integer refinement: scan candidate turns in `[⌊t⌋−2, ⌊t⌋+4)`, pick the one
minimising `|⌈d(c)/speed⌉ − c|`. Docstring: *"Damped fixed-point iteration —
always converges, never diverges."* The 0.6/0.4 damping is what buys stability
over Newton's root-finding. Static targets short-circuit to a closed form.

### Solver v2 — Integer-turn array scan — **CONFIRMED** (`iter_5.py:122`)

Abandons iteration entirely. For every integer turn *i* ∈ [1, 80], build:

```
d[i]      = ‖S − P(t₀+i)‖
ispeed[i] = d[i] / i                        # speed required to arrive at turn i
iships[i] = speed_to_ships(ispeed[i])       # inverse of the speed curve
bships[i] = ships + production·i + 1        # garrison at arrival, +1 to capture
fleet[i]  = max(iships[i], bships[i])       # the binding constraint
```

`fleet[i]` has a **valley** — too early is speed-bound, too late is
garrison-bound — and its minimum is the optimal launch. This dissolves the
circular dependency by enumerating over the free variable instead of solving
for it. `speed_to_ships` (`iter_5.py:41`) is the analytic inverse of the speed
curve. Complexity O(H) per source-target pair, H = 80.

### Solver v3 — 2-pass fixed point with adaptive horizon — **CONFIRMED** (`iter_9.py:117`)

Seeds from each candidate turn *i*, then runs **at most 4 refinement rounds**:

```
j ← max(1, ⌈d_prev / speed(fleet)⌉)  clipped to horizon
recompute target position at j, recompute d, recompute fleet
converged when (fleet, j) is a fixed point
```

Improvements over v2: adaptive horizon `N = min(80, max(15, ⌈d_now/speed(5)⌉))`
instead of always scanning 80; and `ENEMY_GARRISON_MARGIN = 1.2` — a 20% safety
multiplier on enemy garrisons to absorb reinforcements arriving during transit.
Results sorted by **arrival time ascending** (v2 sorted by cost) — a deliberate
strategic shift toward earlier, lower-risk shots.

### Verification gate (all versions v2 onward) — **CONFIRMED** (`iter_9.py:185`)

No shot is ever emitted unverified. `verify_hit` replays the engine's own
geometry over turns `[arrival−3, arrival+4)`:
- **Segment check**: `seg_to_point_dist(prev_pos, next_pos, planet) ≤ radius` —
  catches fleets that clip a planet mid-step
- **Sweep check** (orbiting only): `arc_to_point_dist` measures the planet's
  rotation arc from angle `a_k` to `a_{k+1}` against the fleet's endpoint —
  catches the planet rotating *into* the fleet

`arc_to_point_dist` (`iter_5.py:65`) normalises angles with `atan2(sin, cos)`
and uses a **signed arc span** rather than `lo <= a <= hi`, which the devlog
records as broken across the ±π boundary.

**Spawn-point correction** — **CONFIRMED** (`iter_9.py:255`): fleets spawn at
`planet_radius + SPAWN_EPS` along the launch heading, not at the planet centre.
The solver therefore does two passes: aim from the centre to get a provisional
heading, derive the true spawn point, then **recompute the final angle from the
spawn point**. Sun-blocking is re-checked from the true spawn point too.

### Solver v4 — Vectorized scan + bisection (the RL aiming layer) — **CONFIRMED** (`rl_approach/actions.py`)

Rewritten in JAX to run inside the training loop for 2,048 games in parallel.
The docstring (`actions.py:9-17`) states the reasoning explicitly:

> *"the fixed point t ← d(t)/speed is not a contraction and diverges"* for a slow
> fleet chasing a fast orbiter — tangential speed reaches `r·ω ≈ 2.4` against a
> fleet minimum speed of 1.0.

The replacement:
1. **Ships are fixed first** by the policy's fraction head, so speed is known —
   the circular dependency is removed *by the architecture*, not solved numerically
2. **Vectorized reachability scan** over 200 integer turns:
   `reach[t] = d(t) ≤ speed·t`; take `argmax` = first reachable turn
3. **12 rounds of bisection** on `[t−1, t]` to find the *continuous* crossing time —
   because the engine interpolates linearly within a tick, so continuous-time
   aiming is what actually connects
4. **Two-pass spawn correction**, same as v3

**CONFIRMED (devlog:151)** — measured accuracy of this layer:
**0 true geometric misses across 828 shots**, including orbiting targets
(`action_test.py`).

### Progression summary

| Ver | Method | Fixed what |
|---|---|---|
| v0 | Newton–Raphson | — (wrong basin on oscillating distance; 100% miss) |
| v1 | Damped fixed point (0.6/0.4) | Divergence |
| v2 | Integer-turn array scan | Continuous-vs-integer mismatch; circular ship/speed dependency |
| v3 | 2-pass fixed point + adaptive horizon | Wasted scanning; transit-time reinforcements |
| v4 | Vectorized scan + 12-step bisection | Non-contraction for fast orbiters; sub-tick aiming; batch parallelism |

---

## 6. RL Architecture Reconstruction

**Design axiom — CONFIRMED** (`features.py:3`):

> *"the transformer is a PURE STRATEGIST. All physics — distances, orbital
> projection, travel times, fleet impact resolution — is precomputed here and
> handed in as numbers. The network never sees a distance formula."*

This is a genuine architectural separation and the strongest single idea in the
project:

```
EnvState → [physics feature extractor] → tokens + edge tensor
         → [entity transformer]         → (target, fraction) per planet
         → [physics aiming layer]       → (angle, ships)
         → engine
```

The learned component decides **which planet to attack and with what fraction of
the garrison**. It never computes an angle. A deterministic solver converts that
intent into a launch heading. Both boundaries are unit-tested against the real
engine.

---

## 7. Transformer / Entity Representation

### Tokenization — **CONFIRMED** (`features.py`)

| Token type | Count | Dim | Contents |
|---|---|---|---|
| Planet | 48 slots (`MAX_P`) | **22** | 18 entity + 4 global |
| Fleet | top-128 of 1024 slots | **15** | 11 entity + 4 global |

**Planet features (18)**: ownership (3-way one-hot: mine/enemy/neutral), ships,
production, x, y, is_orbiting, dist_sun, incoming_my, incoming_enemy,
t_first_my_impact, t_first_enemy_impact, plus a 5-feature **projection block**:
will_lose, will_gain, t_change, min_garrison_dip, garrison_at_horizon.

**Fleet features (11)**: ownership (2), ships, x, y, cos(heading), sin(heading),
turns_to_impact, target_is_mine, target_is_other, will_die.

**Globals (4)**, appended to *every* token: game_phase (`step/500`),
`ship_share − 0.5`, `prod_share − 0.5`, normalized angular velocity.

### Encoding decisions — **CONFIRMED**

- Ships log-normalized: `log1p(ships)/log1p(500)`
- Impact times passed through `tanh(t/20)`; edge travel times `tanh(t/40)`
- Angular velocity linearly mapped from [0.025, 0.05] to [−1, 1]
- **Absolute** coordinates on tokens; **relative** physics carried by the edge tensor
- **Egocentric ownership** — features are computed relative to `me`, so the same
  weights serve either seat (and, zero-shot, any of four seats)
- **No positional encoding** — entities are a set; position is a *feature*, not an index
- Comets (slots 44–47) are masked out of the planet mask and edges

### The garrison projection — **CONFIRMED** (`features.py:101`)

The most sophisticated feature. A **do-nothing forward rollout over 8 turns**
using the engine's exact combat rule (production → largest-minus-second-largest
survivor → garrison fight → ownership flip), driven by exact launch-time fleet
intents that `sim_jax` annotates when each fleet is created. Implemented as a
`lax.scan` so XLA compiles the body once instead of unrolling 8 copies. It is
**player-agnostic** — computed once per state and shared between both seats,
which is also why it is cached in the rollout buffer rather than recomputed per
PPO minibatch.

### The edge tensor — **CONFIRMED** (`features.py:21`)

A `(48, 48, 4)` pair-physics tensor computed by a 2-pass fixed point for every
ordered planet pair: **travel_turns, cost_to_capture, affordable, sun_blocked**.
This is injected *directly into the attention-free pointer logit*, not into the
trunk.

### Trunk architecture — **CONFIRMED** (`model.py`)

| Parameter | Value |
|---|---|
| Embedding dim `D` | **64** |
| Attention heads `H` | **4** (head dim 16) |
| Layers `L` | **3** |
| Feed-forward dim | **256** (4×D) |
| Activation | ReLU |
| Normalization | **Pre-LN** residual blocks + final LayerNorm |
| Positional encoding | **None** |
| Attention masking | Inactive **keys** masked to −1e9 before softmax |
| Init | Orthogonal; gain √2 on ReLU layers, **0.01 on policy heads**, 1.0 on value out |
| **Parameter count** | **165,841** (counted from `ckpt_phase3_004607.pkl`) |

Note `model.py:11` records a deliberate reversal: layers were tried at 5 and
**reverted to 3** because *"capacity was never the measured bottleneck and the
SPS cost is constant."*

### Heads — **CONFIRMED** (`model.py:127`)

**Pointer target head** — the key design choice:

```
logit(i→j) = (q_i · k_j)/√D  +  w_e · E[i,j]      (column 48 = HOLD)
```

Targets are scored by the *content of their token*, not by slot index, so the
same weights generalise across maps with different planet counts and layouts.
`w_edge` is **zero-initialised**, so the physics edge starts neutral and its
influence is learned. Masking: only active planets are valid targets, the
diagonal (self-target) is always masked, HOLD is always valid.

**Fraction head**: `D → 10` logits, bins = 10%…100% of the source garrison.

**Value head**: mask-weighted mean-pool over all active tokens → `D → D → 1` MLP.

---

## 8. Policy Optimization

### Algorithm: **PPO — CONFIRMED. DPO — NOT FOUND** (no reference anywhere in the workspace)

Written from scratch in raw JAX. **No RL library, no Flax/Haiku** — even Adam is
hand-implemented (`train.py:376`).

### Loss — **CONFIRMED** (`train.py:455`)

```
ratio  = exp(logp − logp_old)
adv_n  = (adv − mean) / (std + 1e-8)              # per-minibatch normalization
pg     = −min(ratio·adv_n, clip(ratio, 1−ε, 1+ε)·adv_n)
loss   = mean(pg) + 0.5·mean((v − ret)²) − ent_coef·mean(entropy)
```

### Hyperparameters — **CONFIRMED** (`train.py:614-684` defaults)

| Parameter | Value |
|---|---|
| Optimizer | Adam, hand-written, β₁=0.9, β₂=0.999, ε=1e-8 |
| Learning rate | 3e-4 (constant) |
| Global grad-norm clip | **0.5** |
| Discount γ | **0.999** (chosen to span the full 500-step episode) |
| GAE λ | 0.95 |
| PPO clip ε | 0.2 |
| Value coefficient | 0.5 |
| Parallel envs `B` | **2048** |
| Rollout length `T` | **128** → **262,144 env-steps per update** |
| Epochs / update | 2 |
| Minibatches | 8 → minibatch size 32,768 |
| Reward shaping λ | 0.1 |

### Reward — **CONFIRMED** (`train.py:422`)

```
r = 0.1 · (γ·φ(s′) − φ(s)) · sign   +   terminal ±1 / 0
φ(s) = ship_share − 0.5
```

This is **Ng et al. (1999) potential-based shaping** — policy-invariant, and
because φ is antisymmetric with the `sign` term flipping by seat, it preserves
the zero-sum structure. The terminal reward is +1 win / −1 loss / 0 tie from the
engine's own outcome rule.

### Composite action log-probability — **CONFIRMED** (`train.py:342`)

The action is *per-planet*, so the joint log-prob is the **sum over all 48 planet
rows** of `logp(target)`, plus `logp(fraction)` **only where the sampled target
is not HOLD**. Entropy is computed the same way and then **normalized by the
number of fire-capable planets** — so the entropy signal doesn't scale with how
many planets the agent happens to own.

### Entropy control — **CONFIRMED** (`train.py:815`)

This is the project's most interesting training-dynamics contribution. Run 1
used a fixed entropy-coefficient floor and **collapsed to entropy 0.12**. The
devlog diagnosis (`devlog.md:110`):

> *"Entropy floor FAILED... 0.002 coeff × 0.12 ent ≈ 0.0002 — negligible vs
> advantages"* — a fixed coefficient sets a **price**, not a **level**, and a
> confident policy simply pays it.

Replacement: a **SAC-style multiplicative target controller**:

```
ent_coef ← clip( ent_coef · exp(η · (target − measured_entropy)), 1e-4, 0.05 )    η = 0.03
```

with a cosine schedule on the *target* (phase 3: hold 1.8, then cosine to a floor
over a step window measured from the resume point). Measured effect: run 2
resumed inside the collapsed basin at entropy 0.13 with the coefficient pinned
at its 1e-4 floor; the controller ramped it to ~0.046 and entropy recovered to a
healthy 1.2–1.8 band.

### Rollout memory optimization — **CONFIRMED** (`train.py:26`)

The rollout buffer stores **raw `EnvState`s and recomputes features per
minibatch** — documented as 3–4× smaller than storing extracted features. The
seat-independent garrison projection is the exception: it *is* cached, since
recomputing it in every minibatch would be pure waste.

### Compile-time optimization — **CONFIRMED** (`train.py:484`)

The minibatch loop is a `lax.scan`, not a Python loop, so XLA builds **one**
gradient graph regardless of `epochs × n_mb`. The devlog records the original
Python loop compiled 64 copies and **blew past a 10-minute timeout**.

---

## 9. Self-Play Training

### Opponent sampling — **CONFIRMED** (`train.py:795`)

Per update, one opponent for the whole batch:

| Probability | Opponent |
|---|---|
| 20% (`--scripted-frac`) | One of **8 scripted predators**, uniform |
| 40% | A random snapshot from the **historical pool** |
| 40% | **Mirror** — the current parameters |

**Pool mechanics**: snapshot appended every **25 updates**, FIFO, **max 20
snapshots**. Verified live in the checkpoints — both `ckpt.pkl` and
`ckpt_phase2.pkl` carry `pool` lists of length 20.

### The 8 predators — **CONFIRMED** (`train.py:333`)

`rush`, `turtle`, `floor_rush`, `sniper`, `vulture`, `hoarder`, `comet_grabber`,
`expander` — all written as vectorized JAX policies so they run inside the jitted
rollout at full batch width.

Design rationale, stated in the source (`train.py:147`):

> *"Scripted opponents mixed into self-play ('predators, not fences'): they never
> constrain the learner's actions; they punish its weaknesses. Born of the Jun 12
> leaderboard postmortem: 46 threatened planets, 7 reinforced, 40 lost — pure
> self-play never punished ignoring defense."*

A recorded design failure (devlog): pure-specialist predators with no economy
"idle early, lose, and become punching bags that teach nothing" — each exploiter
had to be given an expansion baseline to stay economically alive.

### Seat randomization — **CONFIRMED** (`train.py:398`, `train.py:426`)

The learner's seat is resampled by a Bernoulli(0.5) draw **at every episode
reset**, so gradients flow from both roles. Source comment:

> *"homes are 90 deg apart on an always-CCW board — the seats are different games"*

Because planetary rotation is always counter-clockwise, the two starting
positions are **not mirror-equivalent**. Run 1 trained seat 0 only and won ~15%
of games as seat 1. Post-fix, both seats read 1.00 against every anchor.

### Evaluation methodology — **CONFIRMED**

- **Held-out map bank**: `map_bank.npz` = 512 training maps (seeds 100000+),
  `map_bank_eval.npz` = 64 held-out maps (seeds 900000+). `train.py:699` prints
  an explicit warning if the eval bank is missing, because reusing training maps
  *"will overstate generalization."*
- **In-training anchors** every 25 updates: vs. do-nothing, vs. random (both
  seats), vs. rush (both seats)
- **Out-of-loop gates in the real Kaggle engine**: `anchor_eval.py`,
  `phase2_gate.py`, `phase3_gate.py`, `plite_match_phase3.py`

### Training scale — **CONFIRMED** (summed from the four metrics files)

| Run | Updates | Env steps (cumulative) | Completed episodes |
|---|---|---|---|
| Run 1 | 886 | 348,389,376 | 2,347,487 |
| Run 2 phase 1 | 894 | 351,535,104 | 1,669,646 |
| Run 2 phase 2 | 890→2262 | 842,045,440 | 2,350,756 |
| Run 2 phase 3 | 2263→4606 | **1,202,083,840** | 1,593,750 |
| **Total across all runs** | **~4,120 updates** | **1,550,473,216** | **7,961,639** |

**Throughput**: median **12,671 env-steps/sec** end-to-end (policy forward +
backward + env), max 14,102, over 2,344 logged phase-3 updates.

> ### ⚠️ MEMORY CORRECTION — "1.5 billion games"
> The number **1.55 billion is environment steps**, not games. The actual
> completed-game count is **7,961,639 (~8 million)**. The 1.5B figure is the sum
> of run 1 (348M) and the run-2 lineage (1.202B); the shipped agent's own
> lineage is **1.202B steps**. Both framings are defensible on a resume as long
> as the unit is correct.

---

## 10. Action Filtering / Post-Processing

This is a strong differentiator and the code supports a precise account of it.

### The full path

```
tokens → transformer → target logits (48×49), fraction logits (48×10)
   ↓  [1] source masking — BEFORE softmax, inside the graph
   ↓  [2] target validity masking — BEFORE softmax, inside the graph
   ↓  [3] categorical sampling
   ↓  [4] HOLD-conditional log-prob / entropy
   ↓  [5] deterministic physics aiming layer (no gradient)
   ↓  [6] second, independent source mask (correctness guard)
engine
```

### [1] Source masking — **CONFIRMED** (`train.py:115`)

```python
def mask_cant_fire(tl, can_fire):
    """Rows that can't fire keep only HOLD."""
    hold_col = jnp.arange(M.N_TARGET) == M.HOLD
    return jnp.where(can_fire[..., None] | hold_col, tl, NEG)
```

`can_fire = active & owned_by_me & ships >= 1`. Every other logit in that row is
set to −1e9 **before the softmax**, so those rows become a point mass on HOLD.

### [2] Target validity masking — **CONFIRMED** (`model.py:138`)

Inside the head, before returning: only active planets are valid targets, the
diagonal is always masked (never target yourself), HOLD is always valid.
Targeting *another of your own* planets stays legal — that's reinforcement.

### [4] Why the masking doesn't corrupt learning — **CONFIRMED** (`train.py:342`)

The critical detail. Because masking happens **before** the log-softmax:

- A forced-HOLD row has `log_softmax` = 0 at the HOLD index → contributes
  **exactly 0** to the summed log-probability
- Its entropy is **exactly 0** → contributes 0 to the entropy bonus
- Therefore it contributes **zero gradient**

The devlog states this was explicitly checked, not assumed (`devlog.md:132`):

> *"Don't conclude an architecture flaw from masked head outputs on enemy planet
> rows — forced-HOLD rows have logp 0 and entropy 0, contributing zero gradient
> (verified by design + inval=0)."*

Separately, the **fraction head's log-prob and entropy are excluded whenever the
sampled target is HOLD** — you don't train a fleet-size decision that was never
made. Entropy is then normalized by `can_fire.sum()`.

### [5] The physics aiming layer — **CONFIRMED** (`actions.py`)

Deterministic, **not differentiable, and no gradient flows through it**. It runs
identically in training and inference — the sampled `(target, fraction)` pair
goes in, `(angle, ships)` comes out. Since the policy's output is the discrete
pair, the policy gradient is complete without touching the solver.

### [6] The second source mask — **CONFIRMED** (`actions.py:19`)

```
"SOURCE MASKING LIVES HERE and is correctness-critical: sim_jax.step's launch
 guard checks owner != -1 but NOT owner == me, so any nonzero act_ships row on
 a planet the player doesn't own would launch the OPPONENT's ships."
```

A genuine, documented near-miss. `merge()` combines both seats' decisions into
one per-planet action array; ownership makes the rows disjoint, so ships sum and
the angle is taken wherever that owner actually launched.

### Two deliberate non-filters — **CONFIRMED** (`actions.py:24`)

1. **A fire decision never silently no-ops**: `ships = max(1, floor(frac ×
   garrison))` whenever the planet has ≥ 1 ship. A planet that decided to fire
   always fires.
2. **Sun-blocked shots are NOT masked** — *"they fly and die; that's a real
   consequence the policy learns from."* This is a considered choice about where
   to draw the line between hard constraints (illegal) and soft ones (legal but
   bad).

### Verification — **CONFIRMED**

The `invalid` counter — launches exceeding a planet's garrison — is logged every
update and was **0 for the entire run 1** and every subsequent run.

**On the resume claim "learned strategic policy → deterministic physics layer":
this is accurate and the code supports it.**

---

## 11. 4v4 Agent

> ### ⚠️ MEMORY CORRECTION — "developed/trained a 4v4 agent"
> The 4-player agent was **designed, implemented, and parity-validated, but never
> trained.** `metrics_4p.jsonl` contains **4 rows totalling 128 environment
> steps** at 0.13–0.54 steps/sec — CPU smoke tests, not training. The shipped
> submission routes 4-player games to the **2-player phase-2 model, zero-shot**.

### What was genuinely built — **CONFIRMED**

**Simulator (fully validated)**: `jax_parity_test_4p.py` drives the real
4-player Kaggle engine and checks map reproduction plus full-episode dynamics
(planets, fleets, comets) **frame-exact across 6 seeds**. `build_bank_4p.py`
bakes a diverse 4-player map bank.

A real engine finding recorded in `rl_approach/README.md:76`: the engine
generates maps **identically for 2p and 4p** — same RNG order, same
`generate_planets`. The only difference is home assignment (owners `{0,3}` vs
`{0,1,2,3}`). So a seed's planet geometry is mode-independent.

**Architecture — a substantially different design from the 2p model** (`model_4p.py`):

| Parameter | 2p model | 4p model |
|---|---|---|
| Embedding dim | 64 | **128** |
| Heads | 4 | **8** |
| Layers | 3 | 3 |
| FFN | 4×D = 256 | **2×D = 256** |
| Activation | ReLU | **GELU** |
| Planet feature dim | 22 | **44** |
| Fleet feature dim | 15 | **14** |
| Value head | scalar MLP | **32-quantile distributional** (quantile-Huber / pinball loss) |
| Fraction head | 10-way categorical | **Beta(α, β) continuous** |
| Pooling | masked mean | **learned CLS token** |
| Parameters | 165,841 | **7,499,219** |

**The two-stream edge-conditioned attention** — the core 4p idea
(`model_4p.py:1`). Two separate planet↔planet attention streams with opposite
directionality:

- **Navigation stream**, source-centric, dense: `E_nav[i,j]` = march i→j.
  Row *i* = "where can I send force?"
- **Battle stream**, destination-centric, sparse: `E_battle[i,j]` = traffic j→i.
  Row *i* = "who is sending force to me?"

Rationale (`features_4p.py:11`): *"A launched fleet is severed from its source
(no recall), so its only live consumer is the destination."*

Both streams are **edge-conditioned on the key and the value**, not merely biased:

```
K′_ij = K_j + W_e·E[i,j]
V′_ij = V_j + W_v·E[i,j]
logit_ij = Q_i·K′_ij/√d + b_head(E[i,j])
```

then fused per-planet by a learned sigmoid gate:
`α_i = σ(W_f·[out_battle ; out_nav])`.

Edge dims: 7 navigation channels, 7 battle channels, 3 fleet→destination bias
channels. A documented memory constraint (`model_4p.py:24`): edge-conditioning
produces `(P,P,H,HD)` tensors that scale with batch size, so it is confined to
the 48-planet block — fleets get only the cheap scalar bias.

**Multi-agent-specific design — CONFIRMED**:

- **Canonical opponent ordering**: opponents are tagged by **ship-share rank**
  (leader / 2nd / 3rd), never by raw player id. Stated purpose: kill the
  binary-enemy assumption and enable coalition/kingmaker behaviour.
- **Placement reward**: `r = 1 − 2·rank/3` → +1 / +⅓ / −⅓ / −1
- **Shaping potential**: `φ = w₁·my_share + w₂·prod_share`
- **All 4 seats share the learner's parameters** → 4 trajectories per game
- Distributional quantile critic, since 4-player returns are multi-modal

**Numpy inference port** — `features_4p_np.py`, `model_4p_np.py`,
`np_agent_4p.py`, `parity_4p_np.py` — built and parity-validated.

### What was NOT done — **CONFIRMED**

- No GPU training run. `train_4p.py:22` lists as not-yet-done: predator/pool
  opponent swap-in, 4-fold symmetry augmentation, auxiliary opponent-next-launch
  head.
- `HANDOFF_4p_v4.md`: *"No real training run has happened yet — CPU here is
  compile-bound."*

---

## 12. Engineering / Infrastructure

### The three-implementation verification strategy — **CONFIRMED**

| Implementation | Role |
|---|---|
| `kaggle_environments` official engine | Ground truth, driven by `oracle.py` |
| `sim_numpy.py` | Readable reference, loop-based correctness oracle |
| `sim_jax.py` | Vectorized, `vmap`-able production simulator |

Stated as the project's "golden rule" (`rl_approach/README.md:6`): *"The fast sim
must behave identically to Kaggle's real engine. Every change is checked
frame-by-frame against it."*

Parity harness:

| Test | Checks |
|---|---|
| `parity_test.py` | numpy == engine |
| `jax_parity_test.py` | JAX (float64) == engine, full episodes incl. comets, 6 seeds |
| `validate.py` | 40+ seeds, adversarial random policy (out-of-bounds, sun crossings, swept hits, combat ties, comet launches); reports float64 exactness **and** float32 drift separately |
| `feature_parity_test.py` | JAX features == numpy features vs. engine traces |
| `jax_parity_test_4p.py` | 4-player frame-exact parity |
| `action_test.py` | Geometric aim accuracy |
| `test_submission.py` | JAX model == numpy port, and the built agent in the real engine |

### Simulator design — **CONFIRMED** (`sim_jax.py`)

Fixed-size arrays throughout (`MAX_P=48`, `MAX_F=1024`) so everything is
`jit`/`vmap`-able. Engine facts reverse-engineered by measurement and documented
in `README.md:56`:

- Planet rotation for the tick producing state `step=t` uses `S=t−1` — *"Measured,
  not guessed"*
- Rotation is recomputed from the **initial** angle every tick, never integrated
- Per-tick order: launch → production → planet paths → fleet move + swept
  collision → apply planet move → drop dead fleets → combat
- Combat: sum ships per owner; largest minus second-largest survives; exact tie
  → 0 survivors

**Comet handling**: comet paths are seed-derived, so `map_bank.py` **pre-bakes a
per-step schedule** on CPU (using the engine's own `generate_comet_paths`) and
`sim_jax` plays it into the last 4 planet slots, indexed by the env's own step
counter so it works under `vmap`. Map generation uses rejection sampling and is
therefore CPU-only; JAX never generates maps.

### Kaggle offline-GPU pipeline — **CONFIRMED** (`kaggle/INSTRUCTIONS.md`)

Kaggle competition GPU notebooks have **no internet**, so `pip install` is
impossible there. Solution: a two-notebook offline kit.

1. **CPU notebook, internet ON**: downloads `jax[cuda12]` wheels (several GB) and
   bakes `map_bank.npz` → committed as a dataset
2. **GPU notebook, internet OFF**: attaches that dataset,
   `pip install --no-index --find-links=...` from local wheels, trains

Documented insight: *"You do NOT need GPU + internet at the same time"* — wheels
are selected by OS/arch/Python version, not by GPU presence.

Six notebooks were generated programmatically by `kaggle/_gen_notebooks.py`:
offline-kit build (+ a Blackwell variant), train, validate, phase-2, phase-3, 4p.

### Multi-day training infrastructure — **CONFIRMED** (`train.py:739`)

Checkpoints contain `params`, full `Adam` state, the **opponent pool**, the
global env-step counter, the entropy coefficient, and the RNG key — everything
needed for bit-faithful resumption. Writes are **atomic** (`.tmp` + `os.replace`)
with a rolling `--ckpt-keep 5` history for rollback. `--seed-pool` re-injects a
prior champion after FIFO eviction on warm-start.

Hardware, per devlog: Kaggle **RTX PRO 6000, 96 GB**.

### Submission packaging — **CONFIRMED** (`build_submission_dual.py`)

`build_submission.py` / `build_submission_dual.py` inline `features_np.py` +
`np_agent.py` + base64-encoded weights into a **single self-contained
`main.py` (1.71 MB)** with **no JAX import**. The dual builder embeds two weight
blobs and detects player count once per episode from home-planet owners
(`max owner id + 1`), re-detecting when the step counter resets.

Shipped configuration: 2-player route = phase-3 checkpoint; 3/4-player route =
phase-2 checkpoint (chosen as the stronger zero-shot 4p player).

### Instrumentation — **CONFIRMED**

Per-update JSONL metrics: win/loss/tie, episode length, explained variance,
entropy, approximate KL, clip fraction, grad norm, `hold` %, mean fraction bin,
max active fleets (a `MAX_F` overflow watch), and **invalid-launch count (must be
0)**. 2,344 rows for phase 3 alone. Purpose-built analysis scripts:
`inspect_metrics.py`, `replay_analysis.py`, `seat_probe.py`, `phase2_defense.py`,
`ab_temp.py`.

---

## 13. Verified Quantitative Results

### Competition
| Metric | Value | Confidence |
|---|---|---|
| Final placement | **38 / 4,404** | **UNCERTAIN in artifacts** — user-reported; no leaderboard file exists in the workspace |

### Simulator
| Metric | Value | Confidence |
|---|---|---|
| GPU throughput | **150,104 env-steps/sec** (B=8192, comet-free, Kaggle GPU) | CONFIRMED (README:37, devlog:194) |
| Reference point | ~15× a ~10k-SPS figure from a competitor's forum writeup | STRONGLY SUPPORTED — *but the comparison is not like-for-like; theirs included policy inference* |
| Parity | Frame-exact vs. real engine, full 500-step episodes, 6+ seeds, float64 | CONFIRMED |
| Parity error | worst ~1e-14 | CONFIRMED (INSTRUCTIONS.md:57) |
| Feature parity | worst error ~3e-15, 5 seeds × 160 steps × 2 seats | CONFIRMED (devlog:149) |
| CPU throughput | ~3.3k SPS (laptop) | CONFIRMED |

### Training
| Metric | Value | Confidence |
|---|---|---|
| Total env steps, all runs | **1,550,473,216** | CONFIRMED (summed metrics) |
| Shipped lineage env steps | **1,202,083,840** | CONFIRMED (checkpoint field) |
| Total completed games | **7,961,639** | CONFIRMED (summed `episodes`) |
| Total PPO updates | ~4,120 | CONFIRMED |
| End-to-end training throughput | median **12,671** SPS, max 14,102 | CONFIRMED (2,344 phase-3 rows) |
| Policy parameters (2p) | **165,841** | CONFIRMED (checkpoint) |
| Model parameters (4p, untrained) | **7,499,219** | CONFIRMED (`ckpt_4p.pkl`) |
| Final entropy | 1.19 (target 1.31) | CONFIRMED |
| Final explained variance | 0.95 | CONFIRMED |
| Invalid launches | **0**, entire run 1 and after | CONFIRMED |

### Agent strength (all in the real Kaggle engine, seat-balanced)

| Matchup | Run 1 | Run 2 | Phase 2 | Phase 3 | Confidence |
|---|---|---|---|---|---|
| vs. ProducerLite (top public agent) | 1W–9L (10%) | 9W–11L (45%) | 16W–4L (80%) | **19W–1L (95%)** | CONFIRMED (`plite_phase3_match.log`) |
| vs. `iter_9` (own heuristic) | 28W–2L | 20W–0L | 20W–0L | — | CONFIRMED (anchor JSONL tallies) |
| vs. scripted rush | 30W–0L | 20W–0L | 20W–0L | — | CONFIRMED |
| vs. 8-predator panel | — | — | 96–0 | **96–0** | CONFIRMED (gate JSON) |
| Head-to-head vs. previous champion | — | — | 27W–3L vs. run 2 | **20W–4L vs. phase 2** (seat0 10–2, seat1 10–2) | CONFIRMED (gate JSON) |

### Diagnostic results
| Metric | Value | Confidence |
|---|---|---|
| Seat asymmetry, run 1 | ~85% seat 0 / ~15% seat 1 win rate | STRONGLY SUPPORTED (devlog + both run-1 losses were seat 1) |
| Seat asymmetry, post-fix | seat0 == seat1 == 1.00 vs. all anchors; 40–0 across both anchors | CONFIRMED |
| Entropy collapse → recovery | 0.13 (coefficient pinned at 1e-4 floor) → 1.2–1.8 band | CONFIRMED |
| Passivity (`hold` rate) | 0.94 → **0.55** | CONFIRMED |
| Defense (planet loss rate, head-to-head) | run 2: 348 planets held at 160% churn → phase 2: **592 held at 61% loss** | CONFIRMED (`phase2_defense.py`) |
| Leaderboard postmortem that motivated predators | 46 planets threatened, 7 reinforced, **40 lost** | CONFIRMED (devlog + memory) |
| Aiming accuracy (RL layer) | **0 geometric misses / 828 shots**, incl. orbiters | CONFIRMED (devlog:151) |
| Aiming accuracy (heuristic) | **94–96%** hit rate, games 1–3 | CONFIRMED (devlog) |
| Inference-port parity | max abs target-logit diff **1.40e-5**, fraction **2.25e-6**, argmax identical, angle diff 2.62e-8 rad | CONFIRMED (`test_submission_phase3.log`) |
| Heuristic decision latency | ~30 ms worst case vs. 1 s budget | CONFIRMED (devlog) |
| Temperature A/B (phase 2) | T=1.0: 16–4 @ 715 launches; **T=0.5: 17–3 @ 513**; T=0.0: 15–5 @ 157 | CONFIRMED (`ab_temp.py` + memory) |

### Codebase scale
| Metric | Value | Confidence |
|---|---|---|
| RL stack | 59 Python files, **9,690 lines** | CONFIRMED |
| Heuristic agents + analysis | **5,026 lines** | CONFIRMED |
| Total authored | **~14,700 lines** (excludes vendored public notebooks) | CONFIRMED |
| Submission artifact | single file, 1.71 MB, zero third-party imports at inference | CONFIRMED |

---

## 14. Technology Stack

**CONFIRMED (found in source):** Python · JAX (`jit`, `vmap`, `lax.scan`,
`value_and_grad`, PRNG keys) · NumPy · `kaggle_environments` · CUDA 12 via
`jax[cuda12]` wheels · Jupyter notebooks · pickle checkpointing · JSONL metrics
logging · base64 weight embedding

**Explicitly NOT used (verified absent):** PyTorch in the author's own code —
`torch` appears only inside the vendored ProducerLite benchmark opponent ·
TensorFlow · Flax / Haiku / Optax · Stable-Baselines / RLlib / CleanRL ·
TensorBoard · Weights & Biases · Docker · distributed / multi-GPU training

Everything — the transformer, PPO, Adam, GAE, the entropy controller, the
simulator, the feature extractor, and the inference engine — is hand-written.

---

## 15. Top Technical Contributions

1. **Frame-exact GPU reimplementation of a competition game engine**, verified by
   a three-implementation parity harness (official engine ↔ NumPy reference ↔
   JAX), at 150k env-steps/sec.
2. **A strict physics/strategy architectural separation**: the network chooses
   *what*, a deterministic solver computes *how*. Both boundaries independently
   unit-tested.
3. **A pointer-network action head over entity tokens with a physics edge bias
   injected into the logit** — content-addressed targeting that generalises
   across maps with different planet counts and layouts.
4. **A provably gradient-neutral action-masking scheme**: masking before
   log-softmax makes illegal rows contribute exactly zero log-prob and zero
   entropy; the fraction head's terms are excluded on HOLD; verified by an
   `invalid == 0` counter across all runs.
5. **Diagnosis and repair of entropy collapse** by replacing a fixed
   entropy-coefficient floor (a *price*) with a SAC-style multiplicative target
   controller (a *level*) — with a behavioural metric, not just a curve, as proof.
6. **Discovery of a non-obvious environment asymmetry**: always-counter-clockwise
   rotation makes the two starting seats non-equivalent; a 15% seat-1 win rate
   was hidden behind healthy aggregate metrics until every evaluation was split
   by seat.
7. **Five-generation evolution of an orbital interception solver**, each version
   replacing a specific measured failure of its predecessor, ending in a
   vectorized scan-plus-bisection that solves continuous crossing time inside a
   jitted batch of 2,048 games.
8. **Train-heavy / ship-light deployment**: a 165k-parameter policy trained in JAX
   and shipped as a single-file pure-NumPy agent, with numerical parity to the
   training model asserted to 1.4e-5.
9. **Adversarial opponent-pool design** — 8 vectorized scripted exploiters plus a
   historical snapshot pool — built specifically because pure self-play failed to
   punish poor defense (40 of 46 threatened planets lost in a real match).
10. **Multi-day training infrastructure under a no-internet GPU constraint**:
    a two-stage offline wheel/dataset pipeline plus fully resumable checkpoints
    (params + optimizer + opponent pool + RNG).

---

## 16. Resume Bullet Candidates

**B1 — Simulator (CONFIRMED)**
> Reimplemented a competition RTS engine as a fully vectorized JAX simulator,
> verified frame-exact against the reference implementation over complete 500-turn
> episodes via a three-way parity harness (official engine / NumPy reference /
> JAX), reaching **150,104 environment-steps/sec** on a single GPU and making
> billion-step reinforcement learning feasible on free-tier hardware.

**B2 — Interception solver (CONFIRMED)**
> Formulated and iterated five generations of an orbital interception solver for
> targets on circular orbits, resolving a circular ship-count → fleet-speed →
> travel-time → garrison-growth dependency by enumerating over integer arrival
> turns and bisecting to the continuous crossing time; the final vectorized solver
> recorded **zero geometric misses across 828 launches**, against 94–96% for the
> earlier iterative version.

**B3 — RL system (CONFIRMED)**
> Implemented PPO self-play end-to-end in raw JAX with no RL framework —
> including Adam, GAE(γ=0.999, λ=0.95), clipped surrogate loss, potential-based
> reward shaping, and a hand-written entity transformer — training a
> 165,841-parameter policy across **1.55 billion environment steps / 7.9 million
> self-play games** at 12.7k steps/sec on a single GPU.

**B4 — Entity representation (CONFIRMED)**
> Designed a permutation-invariant entity-transformer state encoding (48 planet
> tokens × 22 features, 128 fleet tokens × 15 features, plus a 48×48×4
> pair-physics edge tensor) with a **pointer-network action head scoring targets
> by token content rather than slot index**, so a single set of weights
> generalises across maps of varying size and layout.

**B5 — Action masking / physics layer (CONFIRMED)**
> Architected a strict separation between a learned strategic policy and a
> deterministic physics layer: the transformer emits a per-planet (target,
> fraction) pair, and a non-differentiable solver converts it to a launch
> heading — with illegal actions masked **before** log-softmax so they contribute
> exactly zero log-probability and zero entropy, keeping the policy gradient
> uncorrupted (verified by a zero invalid-action counter across all runs).

**B6 — Training-dynamics diagnosis (CONFIRMED)**
> Diagnosed and fixed two silent failure modes invisible in aggregate metrics:
> policy-entropy collapse to 0.13 — repaired by replacing a fixed entropy
> coefficient with a SAC-style target controller, cutting passive turns from 94%
> to 55% — and a starting-position asymmetry caused by unidirectional board
> rotation, which had left the agent winning only ~15% of games from one seat
> until seat randomization brought both seats to parity (40–0 across benchmark
> opponents).

**B7 — Competition result (CONFIRMED except rank)**
> Placed **38th of 4,404** in a Kaggle multi-agent RTS competition; the final
> policy beat the strongest public agent **19–1** (up from 1–9 for the first
> trained model), swept an 8-opponent scripted panel 96–0, and beat its own
> previous champion 20–4 in symmetric seat-balanced head-to-head evaluation.

**B8 — Deployment (CONFIRMED)**
> Deployed the trained policy as a single self-contained pure-NumPy agent with
> base64-embedded weights and zero third-party runtime dependencies, hand-porting
> the transformer forward pass and the physics solver out of JAX and asserting
> numerical parity to **1.4e-5 max logit deviation with identical argmax**
> against the training model.

**B9 — Infrastructure (CONFIRMED)**
> Engineered a multi-day training pipeline for internet-isolated GPU notebooks —
> a two-stage offline CUDA-wheel and pre-baked-map dataset kit — with atomic,
> fully resumable checkpoints capturing parameters, optimizer state, the
> self-play opponent pool, and RNG state across four sequential training phases.

**B10 — Opponent-pool design (CONFIRMED)**
> Built an adversarial curriculum of 8 vectorized scripted exploiters alongside a
> 20-snapshot historical self-play pool after replay analysis showed pure
> self-play never penalised weak defense (40 of 46 threatened planets lost);
> win rate against the strongest public agent rose from 10% to 95% across the
> resulting training phases.

**B11 — 4-player architecture (CONFIRMED as built; NOT trained)**
> Designed and parity-validated a 4-player extension: a 7.5M-parameter
> dual-stream edge-conditioned transformer with separate source-centric
> navigation and destination-centric battle attention fused by a learned
> per-planet gate, rank-based canonical opponent ordering, a 32-quantile
> distributional critic, and a Beta-distributed continuous sizing head —
> verified frame-exact against the 4-player engine.
> *(Must be phrased as designed/validated, not trained.)*

---

## 17. Ranked Best Resume Bullets

| # | Bullet | Why it lands | Evidence | Confidence |
|---|---|---|---|---|
| **1** | **B3 — RL system in raw JAX** | "No RL framework" plus a billion-step number is the single fastest credibility signal for an ML recruiter. Most candidates call `PPO()` from a library. | `train.py` 856 lines; hand-written Adam at :376; four metrics files summing to 1.55B | CONFIRMED |
| **2** | **B1 — Simulator + parity** | Shows you can build infrastructure, not just consume it. The parity harness is what separates engineering from tinkering. | `sim_jax.py`, 6 parity test files, README:37 | CONFIRMED |
| **3** | **B7 — Competition result** | The only bullet with an external, adversarial ranking. Recruiters anchor on it. | Gate JSONs, `plite_phase3_match.log`; rank is user-reported | CONFIRMED (rank user-reported) |
| **4** | **B5 — Masking / physics layer** | The most *interview-durable* bullet. It survives "why doesn't that break the gradient?" — and few candidates can answer that. | `train.py:115`, `:342`; `model.py:138`; `actions.py:19` | CONFIRMED |
| **5** | **B6 — Diagnosis** | Debugging maturity. Both stories are memorable and neither is a library bug. | `devlog.md:110`, `train.py:815`, `:398`, defense stats | CONFIRMED |
| **6** | **B2 — Interception solver** | Strongest bullet for **quant** roles specifically: numerical methods, convergence failure, root-finding vs. enumeration, tolerance. | `main.py:46`, `iter_5.py:122`, `iter_9.py:117`, `actions.py` | CONFIRMED |
| **7** | **B4 — Entity representation** | Real architectural thinking; the pointer head is a genuinely good idea, not a stock choice. | `model.py:127`, `features.py` | CONFIRMED |
| **8** | **B8 — Deployment** | Ships-to-production signal; the parity number makes it concrete. | `test_submission_phase3.log`, `np_agent.py` | CONFIRMED |
| **9** | **B10 — Opponent pool** | Good, but overlaps B3/B6 and is the easiest to compress into them. | `train.py:147`, `:333` | CONFIRMED |
| **10** | **B9 — Infrastructure** | True and non-trivial, but reads as logistics next to the others. | `kaggle/INSTRUCTIONS.md`, `train.py:739` | CONFIRMED |
| **11** | **B11 — 4v4** | Real work, but "designed, not trained" costs it most of its punch. Keep only if you have space. | `model_4p.py`, `jax_parity_test_4p.py`, `metrics_4p.jsonl` (128 steps) | CONFIRMED as built |

**Role-specific ordering:**
- **ML / AI Engineer** → B3, B1, B7, B5, B6
- **Quant** → B2, B1, B3, B6 (numerical methods and measurement discipline dominate)
- **AI Research** → B4, B5, B6, B3 (architecture + training dynamics)
- **General SWE / top-tier placement** → B7, B1, B3, B8 (result, scale, shipping)

---

## 18. Three Compression Levels

### Version A — Full technical project (7 bullets)

**Orbit Wars — Multi-Agent Reinforcement Learning for a Real-Time Strategy Competition**
*Kaggle · 38th of 4,404 · Python, JAX, NumPy · ~14,700 LOC*

- Reimplemented the competition's RTS engine as a fully vectorized JAX simulator,
  verified frame-exact against the reference implementation over complete 500-turn
  episodes through a three-way parity harness (official engine / NumPy reference /
  JAX), reaching **150,104 environment-steps/sec** on a single GPU.
- Implemented PPO self-play end-to-end in raw JAX with no RL framework — including
  hand-written Adam, GAE (γ=0.999, λ=0.95), clipped surrogate loss, and
  potential-based reward shaping — training a 165,841-parameter entity transformer
  across **1.55 billion environment steps / 7.9 million self-play games** at 12.7k
  steps/sec.
- Designed a permutation-invariant entity-token state encoding (48 planet × 22
  features, 128 fleet × 15 features, 48×48×4 pair-physics edge tensor) with a
  **pointer-network action head scoring targets by token content rather than slot
  index**, so one set of weights generalises across maps of varying size and layout.
- Architected a strict separation between the learned strategic policy and a
  deterministic physics layer, masking illegal actions **before** log-softmax so
  they contribute exactly zero log-probability and zero entropy — keeping the
  policy gradient uncorrupted, verified by a zero invalid-action counter across
  every training run.
- Formulated a five-generation orbital interception solver, resolving a circular
  ship-count → speed → travel-time → garrison-growth dependency by enumerating
  integer arrival turns and bisecting to the continuous crossing time;
  **zero geometric misses across 828 launches**.
- Diagnosed two silent failure modes invisible in aggregate metrics — entropy
  collapse to 0.13, fixed with a SAC-style target controller that cut passive
  turns from 94% to 55%; and a starting-position asymmetry from unidirectional
  board rotation that had capped one seat's win rate near 15% until seat
  randomization brought both to parity.
- Deployed the policy as a single self-contained pure-NumPy agent with
  base64-embedded weights and no third-party runtime dependencies, asserting
  **1.4e-5 max logit parity with identical argmax** against the JAX training
  model; final agent beat the strongest public agent **19–1** (from 1–9) and swept
  an 8-opponent scripted panel 96–0.

### Version B — Standard placement resume (5 bullets)

**Orbit Wars — Multi-Agent RL for a Real-Time Strategy Competition** | *Kaggle, 38/4,404* | *Python, JAX, NumPy*

- Reimplemented the competition RTS engine as a vectorized JAX simulator, verified
  frame-exact against the reference implementation over complete 500-turn episodes,
  reaching **150,104 environment-steps/sec** on a single GPU.
- Implemented PPO self-play end-to-end in raw JAX with no RL framework (hand-written
  Adam, GAE, clipped surrogate loss, potential-based shaping), training a
  165,841-parameter entity transformer over **1.55 billion environment steps /
  7.9 million self-play games**.
- Designed an entity-token state encoding with a pointer-network action head and a
  48×48 pair-physics edge tensor, paired with a deterministic interception solver
  that converts the policy's target choice into a launch heading — **zero geometric
  misses across 828 launches**.
- Diagnosed and fixed entropy collapse (SAC-style target controller; passive turns
  94% → 55%) and a starting-seat asymmetry caused by unidirectional board rotation
  (~15% → parity win rate), neither visible in aggregate training curves.
- Beat the strongest public agent **19–1** (from 1–9 for the first trained model)
  and shipped the policy as a single-file pure-NumPy agent with **1.4e-5** logit
  parity to the training model.

### Version C — Extremely compact (3 bullets)

**Orbit Wars — Multi-Agent RL for an RTS Competition** | *Kaggle, 38/4,404* | *JAX, NumPy*

- Reimplemented the competition game engine as a vectorized JAX simulator verified
  frame-exact against the reference implementation (**150k env-steps/sec, single
  GPU**), then implemented PPO self-play end-to-end in raw JAX with no RL
  framework, training a 165k-parameter entity transformer over **1.55 billion
  environment steps**.
- Designed a pointer-network action head over entity tokens with a pair-physics
  edge tensor, coupled to a deterministic orbital-interception solver — illegal
  actions masked before log-softmax so they contribute zero gradient (**0
  geometric misses / 828 launches; 0 invalid actions across all runs**).
- Diagnosed entropy collapse and a starting-seat asymmetry invisible in aggregate
  metrics; the final policy beat the strongest public agent **19–1** (from 1–9)
  and shipped as a single-file pure-NumPy agent at **1.4e-5** parity to the
  trained model.

---

## 19. Unresolved Questions / Missing Evidence

| Question | Status |
|---|---|
| Newton-Raphson implementation details (equations, tolerance, initial guess, convergence criteria) | **NOT FOUND** — code deleted; only the devlog's record of its existence and failure survives |
| Leaderboard rank / score / competition Elo | **NOT FOUND in artifacts** — no leaderboard file, screenshot, or submission record exists in the workspace. The 38/4,404 figure is yours to vouch for. |
| Whether the final Kaggle upload actually used the phase-3 dual submission | **UNCERTAIN** — the file is built and validated locally; the last recorded state is "user uploads to Kaggle (manual)" with no confirmation artifact |
| Sampling temperature in the shipped phase-3 agent | **UNCERTAIN** — phase 2 shipped at T=0.5 after an A/B; the phase-3 build defaults to T=1.0 and the A/B was never re-run |
| GPU SPS *with* comets enabled | **NOT FOUND** — the 150,104 figure is explicitly comet-free; the re-measurement is listed as never done |
| Per-turn inference latency of the submitted NumPy agent | **NOT FOUND** — never benchmarked (the heuristic's 30 ms is a separate measurement) |
| Wall-clock GPU hours consumed | **NOT DETERMINED** — derivable in principle from step counts ÷ SPS (≈ 34 hours at 12.7k SPS), but never logged directly |
| Ablation studies (e.g. edge tensor on/off, layers 3 vs 5) | **NOT FOUND** — the 5→3 layer reversal is recorded as a judgment call, not a measured ablation. The only true A/B is the sampling-temperature test. |
| Exact run-1 seat-1 win rate | **UNCERTAIN** — "~15%" comes from the devlog and memory; the underlying per-seat eval numbers were not preserved for run 1 |

---

## 20. Claims I Should NOT Put on My Resume

These sound plausible and several match your recollection, but the artifacts do
not support them. Each would be a real liability in a technical interview,
because an interviewer who probes will find the gap.

1. **"Trained a 4v4 multi-agent RL agent."** ❌ **CONTRADICTED.** The 4-player
   model was built and parity-validated but trained for **128 environment steps
   across 4 CPU smoke updates**. The shipped submission plays 4-player games with
   the 2-player model, zero-shot. Say **"designed and parity-validated a 4-player
   architecture"** — that is both true and still impressive.

2. **"Trained on 1.5 billion games."** ❌ **CONTRADICTED.** 1.55 billion is
   **environment steps**. Games are ~7.96 million. Use whichever you like, with
   the correct unit attached. A knowledgeable interviewer will catch this
   instantly, because 1.5B games × ~150 turns would be a physically impossible
   amount of compute for a Kaggle notebook.

3. **"Implemented a Newton-Raphson intercept solver."** ⚠️ **NOT FOUND.** It
   existed and you removed it, but no code survives, so you cannot defend the
   implementation under questioning. What you *can* say — and it is a better
   story — is that you **replaced** a root-finding approach that landed in the
   wrong basin on oscillating distance functions with an enumeration-plus-
   bisection method. That is documented in two places.

4. **"DPO" / "used direct preference optimization."** ❌ **NOT FOUND.** Zero
   references anywhere in the workspace. It was PPO.

5. **"Distributed / multi-GPU training."** ❌ **NOT FOUND.** Single GPU
   throughout. Every training script is explicitly single-device. (`devlog.md:213`
   records a deliberate decision *not* to copy a multi-GPU recipe.)

6. **"Used PyTorch."** ❌ **CONTRADICTED for your own code.** `torch` appears
   only inside ProducerLite, the vendored public benchmark opponent. Claiming
   PyTorch here would be actively wrong.

7. **"Built the ProducerLite opponent."** ❌ **NOT YOURS.** ProducerLite is
   another competitor's public agent, extracted from a public Kaggle notebook by
   `_extract_plite.py` and wired into your evaluation harness. What is yours is
   **the harness that runs it as a benchmark** — say "benchmarked against the
   strongest public agent," never "built."

8. **"~15× faster than existing implementations."** ⚠️ **Not like-for-like.**
   Your 150k figure is *simulator throughput*; the ~10k figure it is compared
   against came from a forum post and **included policy inference**. Your own
   end-to-end training throughput was 12.7k SPS. Quote the 150k as **simulator
   throughput** and drop the multiplier, or the comparison is misleading.

9. **"Improved win rate by X% over the heuristic agent."** ⚠️ **Not measured that
   way.** You have RL-vs-heuristic head-to-head results (20–0, 28–2), but no
   common-opponent benchmark that isolates a percentage improvement of RL over
   the heuristic. State the head-to-head record, not a percentage lift.

10. **Any inference-latency or GPU-hours claim.** ⚠️ **NOT MEASURED.** The 30 ms
    figure belongs to the *heuristic* agent, not the neural one. Don't transfer it.

11. **"Ablation studies" / "systematic hyperparameter search."** ⚠️ **Overclaim.**
    You ran one genuine A/B (sampling temperature) and made several reasoned
    reversals. That is disciplined engineering, but it is not an ablation study.

12. **"Novel architecture" / "state-of-the-art."** ⚠️ Avoid entirely. The pointer
    head and entity transformer are established techniques, well applied. The
    strength of this project is *engineering rigor and verification discipline*,
    which is more credible and more interesting than a novelty claim.
