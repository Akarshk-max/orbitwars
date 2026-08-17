# Final-Day Runbook — 4v4 Agent + Run-2 Phase-2 (parallel)

> Written end of **Jun 14, 2026** as a clean-start runbook for tomorrow.
> Mindset: best RL team in the world — ship fast, decide on data, never
> fool ourselves. Compute is NOT the constraint; **attribution is**, so run
> variants in parallel seeds and pre-register every gate.

## TL;DR — two parallel tracks
1. **Track A — Run-2 Phase-2:** resume `ckpt_000880.pkl`, raise entropy hard,
   new 8-predator pool, ~9h → ~700M steps. Launch FIRST, gate early, ride or kill.
2. **Track B — 4v4 agent:** build features + arch + 4p training loop in the
   morning, launch by midday, babysit through evening. Day-1 target = a
   *learning signal*, not a champion.

Why Track B matters most: the LB is ~50/50 2p/4p, and run-2's 1v1 brain plays
the 4p half **zero-shot**. A 4p-native agent unlocks half the ladder that no
amount of 2p polish can reach. The sim foundation is already 4p-capable, so a
v1 is a one-day ship.

---

# TRACK A — Run-2 Phase-2 (launch at T0, ~30 min of setup)

### What it is
Continuation of run-2 (warm-start is valid here — **no feature change this run**,
so `proj_p` input dim is unchanged). The coupled package we agreed ships
together: **raised entropy + the new 8-predator pool**. Terminal reward fixed;
do NOT also touch shaping (one package, attributable).

### The decisive entropy call
Run-2 collapsed at entropy ~0.15 (10× too low) → narrow no-defense meta. To
**escape the collapsed basin** on a warm-start, force exploration with a high
**constant** target (bluntest, most reliable tool):
```
--ent-target 1.3        # constant target ~1.3 nats; overrides the hi/lo cosine
--ent-eta 0.03          # controller gain (default ok)
```
Rationale: a warm net is confident; a *price* (fixed coeff) won't move it — a
*level* controller will. Watch `entropy` in metrics: it should climb off 0.15
toward ~1.3 within the first ~20–40M steps. If it does NOT rise, the controller
isn't biting → raise `--ent-eta` to 0.05.

### Resume command (Kaggle GPU notebook 02, or local GPU)
```
python train.py \
  --resume ckpt_000880.pkl \
  --updates <upd0 + ADD> \
  --ent-target 1.3 \
  --scripted-frac 0.2 \
  --bank map_bank.npz --eval-bank map_bank_eval.npz \
  --eval-every 20 --ckpt-every 20 --ckpt-keep 5 \
  --metrics metrics_phase2.jsonl --ckpt ckpt_phase2.pkl
```
- `--scripted-frac 0.2` now samples uniformly over the **8** predators
  (code already updated: `integers(8)`, names rush/turtle/floor/sniper/
  vulture/hoarder/comet/expander).
- **Steps math:** steps/update = `B*T` = 2048*128 = **262,144**. To add ~360M
  steps: `ADD = 360e6 / 262144 ≈ 1373` updates → set `--updates = upd0 + 1373`
  (resume prints `upd0`). Adjust if B/T differ.
- Pool auto-seeds from the resumed `ck["pool"]`; seat randomization already on.

### Pre-registered GATE (early, ~first eval after resume)
Look at `eval_vs_rush` / anchor win-rate **split by seat**:
- **Curve MOVING up** (and entropy rising off 0.15) → undertrained/over-committed,
  the design is sound → **ride to ~700M**.
- **Curve FLAT** after entropy has risen → it's a **design wall**, not steps →
  **kill it**, repurpose the compute to a Track-B variant. Do not sentimentally
  finish a dead run.

### Evening exit gate (strict upgrade or don't ship)
Submit the Phase-2 ckpt ONLY if it is a strict upgrade over run-2:
- beats run-2 anchors on **both seats** (no mirror skew), AND
- handles the new predators better — **specifically does defense improve?**
  (run-2 lost 40/46 threatened planets; we want that lost-planet rate to drop,
  driven by sniper/vulture pressure). Use `anchor_eval.py` + a lost-planet
  count from a replay.

---

# TRACK B — 4v4 Agent (build AM, launch midday)

## What's already done for us (verified Jun 14)
- `map_bank.make_map(seed, num_agents=4)` — 4 homes, one per quadrant. ✅
- `sim_jax.step` combat loops over owners (multi-owner aware). ✅
- `outcome()` scores loop over `NUM_AGENTS`. ✅
- Projection is `PROJ_A=4` (4p-correct combat forecast). ✅

## Three small sim flips (do FIRST, ~40 min)
1. `sim_jax.NUM_AGENTS = 2 → 4`. (Safe for 2p too: owners 2/3 never exist,
   contrib 0.) **Verify** the combat survivor logic (`largest vs 2nd-largest,
   difference survives, tie → all die`) generalizes to 4 owner-groups — it
   should, but smoke it.
2. `outcome()` winner: replace `scores[0] vs scores[1]` with **argmax + tie**
   (winner = argmax score; tie if top two equal). Return per-seat placement
   rank too (for reward).
3. `map_bank`: `build_bank(n_maps=2048, num_agents=4, out_path="map_bank_4p.npz")`
   + a held-out `map_bank_4p_eval.npz` (disjoint seeds).
- **Parity smoke:** play one 4p game in `sim_jax` vs the real `kaggle_environments`
  4p engine (4 scripted bots) → assert state matches (we have this pattern in
  `validate.py`).

## Feature design — `features_4p.py` (v1, the key intellectual work)

**Core idea: canonical opponent ordering.** Tag every non-mine planet/fleet by
its owner's *current ship-share rank* (leader / 2nd / 3rd), NOT by raw player id.
This makes the policy permutation-invariant to ids AND gives it "leader vs
weakest" semantics — the foundation of coalition / kingmaker play. Reuse the
PROJ_A=4 projection verbatim.

**Planet features (27 = 22 entity + 5 globals; was 22):**

| idx | feature | note |
|----:|---------|------|
| 0–8 | is_mine, is_enemy(any opp), is_neutral, ships_norm, prod/5, x, y, is_rot, orb_r | unchanged |
| 9 | in_my | incoming mine |
| 10 | **in_leader** | incoming from current leader (was in_en) |
| 11 | **in_rest** | incoming from non-leader opponents (NEW split) |
| 12 | t_my | |
| 13 | **t_leader** | (was t_en) |
| 14 | **t_rest** | (NEW) |
| 15–19 | will_lose, will_gain, t_change, dip, at_horizon | projection block, unchanged |
| 20 | **owner_share** | ship-share of THIS planet's owner (0 if neutral) — NEW |
| 21 | **is_leader_owned** | NEW |
| 22 | step/500 | global |
| 23 | **my_share − 0.25** | 4p baseline share = 0.25 (replaces 2p's −0.5) |
| 24 | **leader_share − 0.25** | global |
| 25 | **my_rank/3** | 0=leader … 1=last |
| 26 | (av−mid)/half | global |

**Fleet features (~17 = 12 + 5 globals):** split `f_is_enemy` →
`f_is_leader` / `f_is_rest`; append the same 5 globals.

**Edge tensor:** unchanged (pair physics is owner-agnostic).

## Architecture — reuse the trunk, change only I/O
The entity transformer is already permutation-invariant over planets/fleets —
the right inductive bias for multi-agent. **Keep the L=3 trunk + pointer/fraction
heads verbatim.** Only changes:
- `proj_p`: 22→D becomes **27→D**; `proj_f` grows to 17→D.
- **Value head:** same MLP, but it now regresses the **4p placement return**
  (no longer 2-player zero-sum). No structural change, just different target.

## Reward — `train_4p.py`
- **Terminal (placement):** rank r ∈ {0,1,2,3} → reward `1 − 2r/3`
  (+1 / +⅓ / −⅓ / −1). Denser than win/lose; teaches *don't-die-then-climb*.
- **Shaping (potential, policy-invariant):**
  φ = `my_share − max(other_share)` → pushes suppression of the **leader**
  (emergent kingmaking). `r += shape_l·(γ·φ' − φ)`, γ=0.999, λ=0.95, shape_l=0.1.

## Self-play structure
- **All 4 seats = the learner** (shared params) → **4 trajectories per game**,
  max signal. Seat-randomize over {0,1,2,3} (homes one-per-quadrant).
- Periodically swap 1–2 seats for **pool snapshots** or the **8 predators**
  for diversity (predators are already 4p-safe — they use `owner==me` /
  `owner!=me`, which is correct with `me ∈ 0..3`).

## Build order (file by file)
1. `sim_jax` flips + `map_bank_4p` (above). *(~40 min)*
2. `actions.merge_4p`: merge 4 (target, frac) action sets into per-planet
   (angle, ships) — each planet acts for its owner. Generalize the existing
   2-set `merge`. *(~30 min)*
3. `features_4p.py` extractor + `vmap` smoke (shapes/dtypes/fires). *(~2h)*
4. `train_4p.py`: clone `train.py`, generalize rollout to 4 action sources,
   placement reward + per-opponent φ, 4-learner self-play + predator swap-in,
   4p eval anchors (vs_random4p, vs_rush4p, vs_floor4p). *(~2h)*
5. Smokes: 4p vmap rollout runs; 4p engine parity; entropy not NaN. Launch.

## Pre-registered GATE — 4v4 day-1 success (NOT "beats LB")
- runs 4p games **clean** (no NaN/errors, eliminations handled), AND
- **placement beats** random + scripted baselines, AND
- **entropy stays > ~1** (no collapse), AND
- **seat spread balanced** across all 4 seats (no quadrant bias).

---

# HOUR-BY-HOUR (final day)

| Time | Track A (compute slice 1) | Track B (dev box → slice 2) |
|------|---------------------------|------------------------------|
| T0 (30m) | **Launch Phase-2** (resume, ent 1.3, 8-pool) | — |
| AM | runs | sim flips + map_bank_4p + merge_4p |
| Late AM | first **eval GATE** → ride/kill | features_4p + smoke |
| Midday | runs | **Launch 4v4** (2–3 parallel seeds) |
| PM | babysit; rollback on collapse | babysit 4p bugs; features v1→v1.1 if clear failure |
| Eve | **strict-upgrade gate** → build+submit | first-ckpt **day-1 gate** |
| Close | `/wrapup` both into devlog | decide submission strategy |

---

# GUARDRAILS (decisive ≠ reckless)
- **Pre-register the gate before launching any run.** No moving goalposts.
- **Parallel seeds for attribution:** compute is free → run 2–3 seeds/variants
  of each and let data decide (beats RL seed-noise; Henderson 2018).
- **One package per run:** Phase-2 = entropy+8-pool (don't also touch shaping).
  4v4 = features-v1+placement-reward (don't gold-plate features before v1 data).
- **Keep terminal reward fixed**; only ever schedule shaping/entropy.
- **Entropy is the canary:** collapse toward 0 → intervene, don't add steps.
- **Rollback ready:** `--ckpt-keep 5` numbered history; revert on a collapse.

# OPEN DECISIONS / CONTINGENCIES
- ProducerLite JAX port still deferred (eval-pool torch clone done). If Track B
  finishes early, the highest-value extra is **one learned exploiter** vs the
  champion (the non-saturating teacher) — not the ProducerLite port.
- Shaping anneal is NOT in code (shape_l fixed). If we want it later, ~5 lines.
- 2p and 4p may ship as **two submissions** (or a single agent that branches on
  `player_count` — the obs carries it). Decide in the evening from 4v4 results.

# FIRST 3 COMMANDS TOMORROW MORNING
```
# 1. launch Phase-2 (fill in upd0 from a dry resume print)
python train.py --resume ckpt_000880.pkl --ent-target 1.3 --scripted-frac 0.2 \
  --updates <upd0+1373> --metrics metrics_phase2.jsonl --ckpt ckpt_phase2.pkl

# 2. build the 4p map bank (already supported)
python -c "import map_bank; map_bank.build_bank(2048, num_agents=4, out_path='map_bank_4p.npz'); map_bank.build_bank(256, num_agents=4, seed0=900000, out_path='map_bank_4p_eval.npz')"

# 3. flip the sim to 4p, then smoke
#    edit sim_jax.NUM_AGENTS=4 + argmax outcome, then:
python _predator_smoke.py   # sanity that nothing 2p broke
```
