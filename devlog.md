---
## Session — June 14, 2026 (eve) — FINAL-DAY PLAN LOGGED → `rl_approach/PLAN_final_day.md`

### What we did
Wrote the in-depth runbook for tomorrow's decisive final-day sprint: **two
parallel tracks**, every config grounded in the actual code (resume mechanics,
entropy controller flags, 4p sim readiness all verified tonight). Full detail
lives in `rl_approach/PLAN_final_day.md` — this entry is the at-a-glance index.

### The two tracks
- **Track A — Run-2 Phase-2** (launch FIRST, ~9h → ~700M steps): resume
  `ckpt_000880.pkl` (warm-start valid — no feature change), force exploration to
  escape the collapsed basin with a **constant entropy target ~1.3**
  (`--ent-target 1.3`), opponent = the **new 8-predator pool** (`--scripted-frac
  0.2`, code already samples 8). Terminal reward fixed; do NOT also touch shaping
  (one package = entropy+pool). Steps/update = B*T = 262,144 → add ~1373 updates
  for +360M. **Early gate:** anchor win-rate by seat MOVING + entropy rising off
  0.15 → ride; FLAT → design wall, kill & repurpose. **Exit gate:** strict
  upgrade both seats + defense improves (lost-planet rate ↓ from 40/46).
- **Track B — 4v4 agent** (build AM, launch midday): sim is mostly 4p-ready
  (map_bank num_agents=4 ✅, multi-owner combat ✅, PROJ_A=4 ✅). Build =
  (1) `sim_jax.NUM_AGENTS 2→4` + argmax/tie `outcome` + `map_bank_4p`,
  (2) `features_4p.py` with **canonical opponent ordering** (tag opponents by
  ship-share rank: leader/2nd/3rd, not player id — kills binary-enemy, enables
  coalition/kingmaker), planet feat 22→27, (3) reuse the transformer trunk
  verbatim (only proj_p/proj_f + globals change; value head retrained on 4p
  return), (4) **placement reward** (rank→ +1/+⅓/−⅓/−1) + shaping
  φ=my_share−max(other_share), (5) `train_4p.py` with **4 learner seats/game**
  + predator swap-in. **Day-1 gate:** runs clean + placement beats baselines +
  entropy>~1 + seats balanced (NOT "beats LB").

### Why Track B is the leverage
LB ≈ 50/50 2p/4p; run-2's 1v1 brain plays the 4p half **zero-shot**. A 4p-native
agent unlocks half the ladder no 2p polish can reach, and the sim foundation
makes a v1 a one-day ship.

### Guardrails baked into the plan
Pre-register every gate before launch; run 2–3 parallel seeds for attribution
(compute is free, seed-noise is real); one package per run; keep terminal reward
fixed; entropy is the canary; `--ckpt-keep 5` for rollback.

### Next session = execute the runbook
Open `rl_approach/PLAN_final_day.md`, run the **FIRST 3 COMMANDS** block, follow
the hour-by-hour table.

### Don'ts (new)
- Don't warm-start Phase-2 without forcing entropy up first — a confident
  collapsed net ignores a fixed-price floor; use the LEVEL controller
  (`--ent-target`), and watch entropy actually climb off 0.15 before trusting it.
- Don't encode 4p opponents by raw player id — use canonical ship-share-rank
  ordering, or the policy can't learn leader/weakest semantics and re-collapses
  to binary-enemy.
- Don't aim for "4v4 beats the LB" on day 1 — the day-1 bar is a learning signal
  (clean + placement>baseline + entropy held + seats balanced).

---
## Session — June 14, 2026 — PRODUCERLITE CLONE + 5 SPARRING EXPLOITERS

### What we did
Two things. (1) Cloned the real ProducerLite into the eval pool and validated it. (2) Built and wired five new scripted exploiters into the self-play sparring pool, each targeting a specific weakness pure self-play never punishes. Both verified to run; neither yet validated as actually improving the learner (that needs a training run).

### What changed in the code
- `rl_approach/eval_pool/producerlite_exp48/` — NEW. Byte-identical clone of the original ProducerLite (`exp48_public`) extracted from the notebook tarball (`_extract_plite.py`). It is a torch "flow-diff" PLANNER with **no learned weights** (hand-written search: shortlist → safe-drain → ROI greedy-select over an 18-step forecast sim). Fidelity proven by SHA256 on all 14 source files; `_plite_match.py` played clone vs original 10 games (5-4-1, all DONE) — faithful + runs clean in the real engine.
- `train.py` — added 5 JAX exploiter policies (`sniper`, `vulture`, `hoarder`, `comet_grabber`, `expander`) + an `_eta_def` arrival-model helper. `SCRIPTED` dict now 8 kinds; opponent sampler draws uniformly from all 8 (was `integers(3)` → `integers(8)`).
- `predator_agents.py` — numpy twins of the same 5 (+ `_eta_def`, `self.step` on `_Board`); `POLICIES` now 8.
- `sniper`/`vulture` were first built as PURE specialists (only hit enemy / only hit <=8-ship enemy) → they idled early and lost both games to rush. Fixed: gave both a floor-style neutral-expansion baseline PLUS their specialist target-bias (sniper: +3×prod bonus on enemy targets; vulture: +5/(ships+1) bonus on <=12-ship enemy). Now competent.

### Current behavior (the 8 sparring partners)
rush (aggression), turtle (passivity/over-attack), floor (doomed launches), + NEW: sniper (punishes undefended high-prod planets), vulture (punishes emptied/soft planets), hoarder (punishes late-game ship-bleed; banks to 500), comet (punishes ignoring comets), expander (punishes slow economic openings). Mixed at `--scripted-frac` (default 20%), uniform; self-play still dominant. Predators only emit (target, fraction-bin); the shared `actions.translate` does the intercept aiming.

### What works (verified, `_predator_smoke.py`)
- All 5 JAX policies trace + run under `vmap` (the real training path) on a step-60 midgame: sniper/vulture/expander fire 3-4, comet 17, hoarder 0 (conditional — no big/near-free targets at that snapshot).
- All 5 numpy twins run clean in the real `orbit_wars` engine (every game DONE, legal moves).
- Post-fix strength vs rush (4 games, seat-swapped): sniper WWWW, vulture WWLW, hoarder WLWW, comet LWLW, expander WWWW — all now competent (were sniper/vulture LL before the baseline fix).

### What's broken / not yet done
- NOT validated that the exploiters actually improve the learner's defense/economy — only that they run and are competent. That is the real (falsifiable) test and needs a short training run with the 8-pool.
- ProducerLite JAX port for the TRAINING loop is deferred. The torch clone is eval-pool-only (too slow for the billion-step inner loop). Faithful port is a big job: no weights to transfer, so it means re-implementing branchy/dynamic control flow — especially the 89KB forecast sim — as static-shape vmap-able JAX. Open decision: faithful port vs fast approximation (upgrade `floor` toward ProducerLite's ROI/safe-drain rules).
- comet predator's aiming uses the orbital model (comets move on elliptical paths), so far-comet shots may miss; it biases to NEAR comets to limit lead error, but it's the least reliable of the five.

### Next session priorities
1. Diagnostic burst (from the run-2-phase-2 plan): short fresh run with raised entropy floor (~1.5) + the new 8-predator pool; watch whether anchor win-rate (split by seat) curve MOVES. Decides undertrained-vs-design-wall before spending the billion steps.
2. Decide ProducerLite: faithful JAX port vs fast approximation.
3. Later: one learned exploiter vs the champion (the non-saturating teacher).

### Don'ts (new this session)
- Don't think ProducerLite has "weights to port" — it's a hand-written torch search planner with zero learned params. Porting = re-implementing control flow (the forecast sim), which is exactly the part fast JAX hates (dynamic shapes, early-stop loops, data-dependent branches).
- Don't build pure-specialist predators with no economy — they idle early, lose, and become punching bags that teach nothing (sniper/vulture went LL vs rush until given a floor-style expansion baseline). An exploiter must stay economically alive to apply sustained pressure.
- Don't read a 2-game smoke as a strength measurement — it's a legality/competence check only. Whether a predator teaches anything is a separate training-run measurement.

---
## Session — June 11, 2026 (evening) — FIRST GPU TRAINING RUN

### What we did
Ran the first real PPO self-play session on Kaggle (RTX PRO 6000, 96GB). Fixed two launch blockers, then watched 388 updates / 153M env-steps live and analyzed the learning dynamics as they happened. Run still in progress at session end; checkpoints arrive tomorrow.

### What changed in the code
- `train.py`: minibatch loop rewritten as `lax.scan` (python loop inside jit compiled epochs×n_mb copies of the grad graph — 64 copies blew past a 10-min timeout). Same math, verified identical smoke numbers. Zipped as v5.
- Earlier same day: held-out eval bank wiring, `--ckpt-keep` rolling history.

### What happened in training (11.4k SPS, B=2048, T=128)
- vs_rand (held-out maps): 0.56 → 0.84 (upd 25) → 0.97 (upd 50) → 1.00 (upd 75+). Ladder rungs 2–3 PASSED in ~30 min.
- upd ~240: `hold` rose 0.03→0.10, fleets came off the 1024 cap — learned restraint from consequences alone (no enforcement, as designed).
- upd ~270–388: converged HARD into a "hoard-and-hammer" meta: hold 0.95+, ent 5.4→~0.12 (near-deterministic), fleets ~650–800, episodes ~115 turns (fast eliminations), win vs pool ~1.00.
- Entropy floor FAILED to keep the policy mixed: 0.002 coeff × 0.12 ent ≈ 0.0002 — negligible vs advantages. Akarsh predicted this lock-in; validated.
- Early exploitation tremors: occasional win 0.98–0.99 + kl spikes 0.010–0.013 — pool may be learning to counter the deterministic meta.
- inval = 0 for the entire run.

### What's broken / not yet done
- Can't tell if hoard-and-hammer is a summit or a hole — both anchors (random, pool) saturated at 1.00. No external opponent exists yet.
- Numpy inference port + submission still unbuilt.

### Next session priorities (agreed with Akarsh)
1. Pull committed ckpt.pkl + metrics.jsonl from the notebook output.
2. Build the ANCHOR EVAL: checkpoint vs iter_9 + a scripted early-rush bot (~20 lines) via the real engine. This decides everything downstream.
3. Implement entropy TARGET controller (SAC-style: fix the entropy level, auto-tune the coefficient) — replaces the failed fixed floor.
4. Add scripted opponents (rush/turtle, later iter_9) into the training mix at ~15–20% — sharpen the fitness landscape instead of constraining the agent ("predators, not fences").
5. Later experiment arm if controller-stabilized run still plateaus on anchors: Akarsh's cosine/restart entropy schedule.

### Don'ts (new this session)
- Don't write python loops over minibatches inside a jitted train step — XLA builds one graph copy per iteration; compile time scales with n_mb×epochs. Use lax.scan.
- Don't rely on a small fixed entropy-floor COEFFICIENT to keep a self-play policy mixed — it sets a price, not a level, and a confident policy just pays it (measured: collapse to ent 0.12 under floor 0.002). Use a target-entropy controller.
- Don't read saturated metrics (win 1.00 vs pool, vs_rand 1.00) as "perfect agent" — they mean the instruments are outgrown; build a stronger anchor.
- Don't conclude an architecture flaw from masked head outputs on enemy planet rows — forced-HOLD rows have logp 0 and entropy 0, contributing zero gradient (verified by design + inval=0).

---
## Session — June 11, 2026

### What we did
Built the ENTIRE RL training stack on top of the validated sim: reviewed the whole design (model/features/rules/reward/masking), then implemented v2 features + numpy twin + parity test, model v2, action translation, PPO self-play loop with diagnostics, and the Kaggle multi-session run kit. Everything is tested except an actual GPU training run.

### What changed in the code
All in `rl_approach/`:
- `sim_jax.py`: EnvState gains `f_target`/`f_arrival` — every launch annotated with its exact first impact (`_annotate_impacts`, swept quadratic, 100-tick horizon, comets excluded); new `outcome()` (done at step≥500/elimination, winner = most ships).
- `features.py` (rewritten): planet tokens 48×17 (incl. EXACT incoming my/enemy ships + first-impact times), fleet tokens 1024×15 (turns_to_impact, target flags, will_die), edge tensor 48×48×4 (travel/cost/affordable/sun-blocked via 2-pass fixed point), 4 globals (phase, ship-share, prod-share, ang_vel). Comets masked out.
- `features_np.py` (new): numpy twin for the Kaggle agent; reconstructs fleet intent by forward sim at first sight.
- `feature_parity_test.py` (new): JAX vs numpy features vs real-engine traces.
- `model.py` (rewritten): L=3 pre-LN blocks + final LN, POINTER target head (q·k/√D + zero-init edge bias, HOLD col, diagonal self-mask), 10-bin fraction head, value MLP, orthogonal init with 0.01 policy heads. 164k params.
- `actions.py` (new): (target,fraction)→(angle,ships); scan-first-reachable-turn + bisection, 2-pass solve from spawn point; SOURCE MASKING lives here.
- `action_test.py` (new): geometric aim test.
- `train.py` (new): full PPO (γ=0.999, GAE 0.95, clip 0.2, terminal ±1 + 0.1·potential shaping on ship share, HOLD-masked fraction loss, entropy 0.01→0.002 on global counter, manual Adam+clip, opponent pool ≤20 snapshots @25 upd with 50/50 mixing, top-128 fleet tokens, stores states not features, metrics.jsonl, eval anchors on HELD-OUT maps, atomic ckpt + rolling `--ckpt-keep 5` history, `--resume`).
- `map_bank.npz` rebuilt: 512 train maps (seeds 100000+); new `map_bank_eval.npz`: 64 held-out maps (900000+); both engine-spot-checked.
- `kaggle/INSTRUCTIONS.md`: Step 3 session-chaining; `orbit-wars-code-v4.zip` ready to upload.

### Current agent behavior
Competition agent unchanged (iter_8/9). The RL learner: state → features (physics pre-solved, network is a pure strategist) → 3-layer entity transformer → per-planet (target, fraction) → action translation aims via continuous-time intercept → sim. PPO self-play seat 0 vs mirror/pool seat 1.

### What works
- Feature parity: 5 seeds × 160 steps × 2 seats, worst err ~3e-15 (`feature_parity_test.py`).
- Sim regression after EnvState change: 6/6 full episodes vs engine (`jax_parity_test.py`).
- Aim: 0 true geometric misses / 828 shots incl. orbiters (`action_test.py`).
- train.py CPU smoke: losses finite, invalid launches = 0, EV→0.94, ckpt save/resume/history rotation verified.
- Map banks reproduce engine byte-exactly in both seed ranges.

### What's broken / not yet done
- NO actual training run yet — GPU SPS unmeasured (model attention may dominate).
- Numpy inference port + Kaggle submission unbuilt (`select_fleet_tokens` must be replicated exactly — flagged in train.py docstring).
- Opponent picked once per update for the whole batch (not per-env); fine for v1, revisit if eval oscillates.
- Multi-launch per planet, comets-as-targets still excluded by design.

### Next session priorities
1. Upload `orbit-wars-code-v4.zip`, run sanity notebook (3 tests), then SPS probe + first GPU training session (watch: inval=0, EV>0.8, eval_vs_nothing→1, eval_vs_random→1 on held-out maps).
2. If rung 3 passes: long self-play sessions with chaining; watch entropy/kl/clipfrac per playbook.
3. Build numpy inference port + obs adapter, gate on feature parity, first RL submission.

### Don'ts (things we tried that didn't work)
- Don't aim with the naive fixed point t←d(t)/speed: a slow fleet (speed≥1.0) chasing a fast orbiter (tangential speed up to ~2.4) makes it non-contractive — it oscillates/diverges. Scan integer turns for first reachability, then bisect to the continuous crossing time.
- Don't solve the intercept from the planet center: the fleet spawns at p_r+0.1 (up to ~2.7u closer), which for slow fleets is multiple ticks of lead error on orbiters. Solve a second pass from the spawn point.
- Don't judge aiming by "hit the intended target" rate: on crowded maps ~30% of geometrically perfect shots are intercepted by other planets or the sun (physics, not error). Judge by geometric closest-approach: path must enter the target's radius.
- Don't store rollout FEATURES for PPO: fleet features alone are ~500MB/step at B=8192. Store raw EnvStates and recompute features per minibatch (3-4× smaller, exact).
- Don't feed all 1024 fleet slots to the transformer: attention over 1072 tokens costs ~37× more than the top-128 selection, and the exact incoming-fleet info is already aggregated into planet features.

---
## Session — June 2-4, 2026

### What we did
Pivoted from the heuristic agent to an RL approach. Built and fully validated a fast JAX simulator of Orbit Wars (the "Box 1" foundation for RL self-play), then spent the back half designing the RL model/encoder on paper. All new work lives in `rl_approach/`; the heuristic iter_*.py code is untouched.

### What changed in the code
New folder `rl_approach/`:
- `oracle.py` — drives the REAL kaggle_environments engine with deterministic/stress policies, records frame-by-frame ground-truth traces (now also returns seed + initial_planets).
- `sim_numpy.py` — reference dynamics in fixed-size arrays, full mechanics INCLUDING comets.
- `map_bank.py` — pre-bakes real maps + per-step comet SCHEDULE (seed-derived) into npz.
- `sim_jax.py` — vectorized, vmappable JAX sim with comets (last 4 planet slots reserved for the one live comet group).
- `parity_test.py` / `jax_parity_test.py` / `validate.py` — frame-by-frame checks vs the engine.
- `jax_bench.py` — SPS benchmark.
- `kaggle/` — 3 notebooks (build offline wheel+map kit; offline GPU train/bench; on-Kaggle validation) + INSTRUCTIONS.md.

### Current agent behavior
No change to the competition agent. The RL sim reproduces the engine: per-tick order launch→production→rotation/comet-paths→fleet move+swept collision→combat. MAX_P=48, MAX_F=1024, NUM_AGENTS=2, comet slots 44-47. Rotation uses step S=t-1 (measured).

### What works
- **Full-episode parity (incl. comets):** `validate.py 40` → 40/40 seeds, 18,386 frames, worst float64 error 1.4e-14 vs real engine.
- **Speed:** 150,104 env-steps/sec on Kaggle GPU (B=8192), comet-free; comets add negligible overhead.
- **float32 (training mode):** drift ≤8e-5 units, ~1 rare comet ship-count flip per 5k frames — harmless.
- Offline Kaggle kit confirmed working (Kaggle ships jax 0.7.2; our code runs on 0.7.2 and local 0.10.1).

### What's broken / not yet done
- JAX sim has NO termination/scoring/elimination logic yet (added with training loop).
- Action format = ONE launch per planet/turn (deliberate); multi-launch-per-planet not supported.
- No RL code yet: encoder, model, PPO loop all unbuilt — design only.
- Feature functions + intercept solver still need vectorized-JAX implementations.

### Next session priorities
1. Lock the v1 token feature set INCLUDING two temporal features: `game_phase`(=step/500) and `garrison_at_arrival`.
2. Build the minimal Flax model skeleton: entity transformer + target head (49 logits) + fraction head (4, trained only when fired) + value head, with source masking.
3. Write the vectorized-JAX feature pipeline (cheapest features first).
4. Minimal PPO loop targeting "beat a random agent" (signs of life: explained_variance>0.8, win-rate climbs).

### Don'ts (things we tried that didn't work)
- Don't bake the map bank or comet schedule in float32 when running the float64 parity check — geometry gets pre-rounded and parity fails at ~1e-6 (use fdtype=np.float64 for the check).
- Don't "silently drop" an infeasible chosen action in RL — it gives the policy no consequence to learn from; mask before sampling OR let it execute with real consequences.
- Don't copy the Lux-S3 winner's scale (ConvLSTM/IMPALA/multi-GPU/1.5B steps) — those fix fog-of-war + slow-env problems we don't have (we're fully observable + 150k SPS).

---
## Session — May 30, 2026

### What we did
Analysis-only session. Ran `/test` on four Kaggle game logs (log_29_3 through log_29_6) to diagnose why iter_8 keeps losing. No code was changed. Identified two distinct failure modes that explain all four losses.

### What changed in the code
Nothing — this was a pure analysis session.

### Current agent behavior
iter_8 unchanged from May 29 session. See that entry for full description.

### What works
- Analysis complete across logs 29_3, 29_4, 29_5, 29_6 — root causes confirmed by specific step numbers and ship counts.

### What's broken / not yet done
- **Root cause 1 — Garrison-during-transit not included.** `compute_intercept_fp` computes garrison as `target.ships + target.production * i + 1` using the candidate seed turn `i`, but uses the fixed-point converged turn `j` for sizing. If `j > i`, the garrison calc underestimates, and the fleet bounces. Evidence: log_29_4 waste 36.7%, log_29_6 waste 38.1% — 20 of 54 fleets bounced in log_29_6, 4 single bounces wasted 88, 55, 46, 45 ships each.
- **Root cause 2 — Launch cadence far too low.** ~50% of all steps had 15+ idle ships sitting on a planet with no launch. Opponents launched 4–6× more fleets. log_29_5: we led +7 planets at step 64 with 500+ ships, lost 7 planets in 4 steps because idle stockpiles let the opponent pre-stage a mass counter while we launched nothing.
- No defensive response to incoming enemy fleets (visible in the observation) — confirmed in log_29_3 (P16 fell with 3 attack fleets visible for 17 steps) and log_29_4 (P24 lost with fleet visible 7 steps).

### Next session priorities
1. Plan the two fixes: (a) correct garrison = `target.ships + target.production * j + 1` using converged `j` not seed `i`; (b) force-launch from any planet with >15 available ships every turn, not just min-j winner
2. Implement and run locally on a reconstructed observation
3. Submit iter_9 to Kaggle, capture 2+ logs, run `/test`

### Don'ts (things we tried that didn't work)
*(No new don'ts this session — analysis only.)*

---
## Session — May 29, 2026

### What we did
Wrote iter_7 implementing persistent `_UNDER_ATTACK` registry, per-source phase logic, and fixed-point intercept solver. Submitted to Kaggle, lost both games (log_29_1: -1 vs Aabhay, log_29_2: -1 vs SajayR), traced the cause to a dead-code phase rule, and shipped iter_8 with the rule removed.

### What changed in the code
- **iter_7.py (new)**: module-level `_UNDER_ATTACK = {target_id: arrival_turn}` pruned each turn by `turn_offset > arrival_turn`. New `compute_phase(src,...)` decides expansion vs attack from 3-nearest + 2-nearest-orbiting-within-40. New `compute_intercept_fp(...)` replaces `compute_intercept_arrays`: per-i fixed-point iteration (max 4 rounds) converging `(j, fleet)` from speed feedback; returns candidates sorted by arrival time `j` ascending. `solve_attack` rewritten to walk fastest-j candidates and return first verified. `agent()` source sort = production desc; each source picks min-j target across its phase-allowed set; on launch records `_UNDER_ATTACK[tgt.id] = turn_offset + j`.
- **iter_8.py (new)**: deleted `compute_phase()` entirely; replaced gated target selection with `targets = neutrals + enemies` (one line). All other iter_7 logic kept.

### Current agent behavior
On each turn iter_8 parses obs, derives turn_offset, prunes `_UNDER_ATTACK` of arrived fleets, sorts sources by production desc, then for each source: builds candidate list `neutrals + enemies` (minus `_UNDER_ATTACK`), runs `solve_attack` on every target, picks the one with minimum converged arrival time `j` that fits available ships and verifies, fires, records `_UNDER_ATTACK[tgt.id] = turn_offset + j`. Constants: MIN_GARRISON=3, MAX_FLEET_SIZE=200, INTERCEPT_HORIZON=80, SPAWN_EPS=0.5.

### What works
- `_UNDER_ATTACK` persistence eliminates iter_6's 1-ship-fleet spam (no angle matching at all)
- Fixed-point solver converges on every (src,tgt) tested at step 120 of log_29_2 (15–80 candidates per pair)
- iter_8 verified on log_29_2 step 120: 3 of 5 stuck sources find feasible enemy targets where iter_7 found 0
- iter_7 still expanded fast early game (peak 21 planets in log_29_1, 8 in log_29_2)

### What's broken / not yet done
- iter_8 untested on Kaggle — only verified on one reconstructed observation
- ~60% bounce rate observed in iter_7 (log_29_1 sent ships exactly equal to garrison; enemy production during transit beat the fleet). Likely persists in iter_8.
- Sources with <40 available ships still find nothing feasible in mid-game enemy clusters (SRC 2, 3 at step 120) — not a bug, but means small planets accumulate idle ships

### Next session priorities
1. Submit iter_8 to Kaggle, capture 2+ game logs, run `/test`
2. If volume gap closed but bounce rate still high: add garrison margin (e.g. `+ production*(j+2) + 2`) in `compute_intercept_fp`
3. Consider re-introducing a strategic preference (target production, not just min-j) once basics are stable

### Don'ts (things we tried that didn't work)
- **Don't add a "phase" gate that filters target sets by neighborhood ownership.** `compute_phase` in iter_7 required `nearest3 all owned by me`, which never happens in 20–36 planet maps with orbital-band layouts (traced: 564/564 decisions returned "expansion" across log_29_2). Combined with expansion-excludes-enemies, this is a permanent embargo. The expansion-vs-attack distinction is meaningless when "expand or fight" should both reduce to "pick the minimum-j capturable target."
- **Don't restrict any source's target set without a fallback.** If a rule excludes enemies and all neutrals are unaffordable, the source freezes for the rest of the game. Idle-ship growth is silent — there's no error, just zero launches.

### What changed in the code
- **iter_5.py (new)**: Removed all strategic layers (ROI scoring, coordinated attacks, defense, reinforcement, pressure) and the broken `_STATE` dict. Agent now does two phases: Phase 1 captures neutrals sorted by ship count ascending; Phase 2 attacks enemies sorted by ships ascending. One fleet per source planet per turn. Fixed the NameError where `threatened.get()` was called before `threatened` was defined.
- **iter_6.py (new)**: Added `COMMIT_ANGLE_TOL = 0.35` constant. Added `build_committed(my_fleets_raw, planets, player)` — scans all friendly in-flight fleets, matches each fleet's heading to the nearest non-own planet by current-position angle, accumulates ships per target. In `agent()`: calls `build_committed` before the phase loops; both phases skip targets where `committed[id] >= ships + 1`; updates `committed` after each launch so later sources in the same turn see it claimed.

### Current agent behavior
On each turn, iter_6 parses the observation, derives turn_offset from orbiting planet angles, builds a committed map of in-flight friendly fleets, then runs two phases. Phase 1: sources (sorted by available ships desc) try to capture neutrals (sorted by ships asc), skipping already-committed targets, calling solve_attack for each (source, target) pair, emitting the minimum-cost fleet that fits within available ships. Phase 2: same pattern for enemies. Constants: MIN_GARRISON=3, INTERCEPT_HORIZON=80, MAX_FLEET_SIZE=200, SPAWN_EPS=0.5, COMMIT_ANGLE_TOL=0.35.

### What works
- Intercept solver accuracy: 94–96% hit rate across games 1–3 (confirmed by fleet-disappearance + ownership-change tracking in game logs)
- Committed tracking for static planets: correctly prevents same planet being targeted twice per turn and cross-turn re-firing at static targets (verified at step 15 of game 2)
- Turn offset derivation: verified consistent across all three games
- Two-phase structure: agent runs without crashing, every fleet has a valid heading

### What's broken / not yet done
- **Committed tracking fails for orbiting targets**: `build_committed()` compares fleet heading to CURRENT planet position. For orbiting targets, the fleet aims at the planet's FUTURE position. Angle from fleet to current position can be 0.75 rad off while the heading is exactly correct — well outside COMMIT_ANGLE_TOL (0.35). Result: planet 26 fired 12 consecutive 1-ship fleets at planet 13 (0 ships, 51-turn travel time) because each in-flight fleet was invisible to the committed check. Only 1 fleet needed; 11 were waste.
- **Long transit times invite mid-flight capture**: solve_attack happily picks 50+ turn flights for 0-garrison orbiting targets. Enemy can capture the target long before arrival. ~50% of game 3 fleets bounced (planet changed owner en route or was defended by then).
- **Volume gap**: enemy fired 444 fleets in game 3 vs our 98 (4.5:1). Structural problem that targeting accuracy alone won't fix.

### Next session priorities
1. Fix committed tracking for orbiting targets — replace angle-to-current-position with **persistent per-game state**: module-level dict `_COMMITTED = {target_id: arrival_turn}`. Each turn: expire entries past arrival, skip if target_id in dict, add after launch. Avoids orbital angle math entirely.
2. Add max-travel-time cap (e.g., 25 turns) in solve_attack or as a pre-filter — prevents 50-turn speculative shots that the enemy will intercept before arrival.
3. Submit the fixed iter_7 and run `/test` on the resulting log.

### Don'ts (things we tried that didn't work)
- **Don't use angle-to-current-position to identify in-flight fleet targets for orbiting planets.** Fleets aim at future positions; the angle to the planet's current position can be 0.75 rad off from the fleet heading even when the shot is perfect. The 0.35 rad tolerance is too tight to catch these. Use persistent launch records instead.
- **Don't analyze fleet underpowering by matching fleet angles to current planet positions in game log analysis.** This mis-identifies the target for orbiting cases, inflating the "underpowered" count. The correct approach is future-position angle matching (narrow tolerance ~0.02 rad across all turns) or ownership-change tracking from the arrival window.

---
## Session — May 28, 2026 (earlier)

### What we did
Rebuilt the intercept system from scratch. Replaced Newton-Raphson solver with array-based intercept scan. Analyzed game log 77632907 to find why the old agent had a 100% miss rate. Found and fixed 4 bugs: turn offset off-by-two, narrow verify window, arc angle wrapping, and arc normalization.

### What changed in the code
- **Removed**: `_STATE["turn"]` counter and all references. It drifted because observation at step N shows positions at t=N-1, not t=N, causing a +2 error on every prediction.
- **Added**: `derive_turn_offset()` — derives current game turn by matching an orbiting planet's observed angle to its initial angle. O(1) trig, always exact. Verified: step 8 → t=7, step 50 → t=49.
- **Replaced**: `solve_intercept()` (Newton-Raphson) → `compute_intercept_arrays()` + `solve_attack()`. New system builds two arrays over turns 1..80: `angle[i] = atan2(projected_target - source)` and `fleet[i] = max(intercept_ships[i], base_ships[i])`. Finds the cheapest feasible turn, verifies with segment geometry before emitting.
- **Fixed**: `arc_to_point_dist()` — old code used `lo <= af <= hi` which breaks when angles cross pi/-pi boundary. New code normalizes with `atan2(sin, cos)` and uses signed arc span.
- **Widened**: `verify_hit()` window from [arrival-2, arrival+2) to [arrival-3, arrival+4). Prevents valid shots from being rejected by integer rounding.
- **Added**: `speed_to_ships()` — inverse of `fleet_speed()`, used to compute minimum ships needed for a given intercept speed.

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
