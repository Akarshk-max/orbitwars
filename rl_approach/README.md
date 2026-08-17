# Orbit Wars — Fast Simulator (JAX) for RL

Goal: a fast, parallel re-implementation of the Orbit Wars engine so we can run
RL self-play (hundreds of millions of steps). This folder is **Box 1** of the RL
plan: the simulator only. Training (policy, PPO) comes later.

## The golden rule
The fast sim must behave **identically** to Kaggle's real engine. Every change
is checked frame-by-frame against it. Ground truth = `kaggle_environments`'s
`orbit_wars.py`.

## Files (build order)
| File | Role |
|---|---|
| `oracle.py` | Drives the REAL engine with deterministic actions, records ground-truth traces. The "answer key". |
| `sim_numpy.py` | Reference dynamics in fixed-size numpy arrays. Loop-based, clear, **correctness oracle** for the JAX port. |
| `parity_test.py` | numpy sim vs real engine, frame-by-frame. PASS = numpy dynamics are faithful. |
| `map_bank.py` | M1: pre-bakes REAL maps (engine's own `generate_planets`) into padded arrays `map_bank.npz`. JAX never generates maps. |
| `sim_jax.py` | M3: fully vectorized JAX dynamics. `vmap`-able across thousands of games. THE fast sim. |
| `jax_parity_test.py` | JAX sim (float64) vs numpy oracle. PASS = JAX logic is correct. |
| `jax_bench.py` | float32, B parallel games, measures env-steps/sec (SPS). |

## How to verify everything (local, CPU)
```bash
cd rl_approach
python parity_test.py        # numpy == engine   (steps 0..48)
python map_bank.py           # builds map_bank.npz, checks repro vs engine
python jax_parity_test.py    # JAX == engine     (float64)
python jax_bench.py --B 2048 --T 256   # SPS (CPU number is a floor)
```

## Status (as of this session)
- ✅ Dynamics parity (FULL EPISODE, incl. comets): numpy AND jax match the engine
  exactly for entire games (up to 499 steps), 6 random seeds, with heavy
  combat/capture and all comet groups (spawn/move/expire).
- ✅ Maps + comet schedule: baked on CPU, reproduce the engine exactly.
- ✅ Speed: GPU measured at **150,104 env-steps/sec** (comet-free, B=8192) on
  Kaggle GPU; ~15x the forum's ~10k bar (theirs incl. policy). Comets add
  negligible overhead.
- ✅ **Box 1 (fast simulator) COMPLETE.**

## Comet design (how it works)
Comet paths are seed-derived, so map_bank pre-bakes a per-step SCHEDULE
(cs_spawn/cs_birth/cs_move/cs_sx/cs_sy/cs_check/cs_expire, shape (T, 4)) using the
engine's own `generate_comet_paths`. sim_jax reserves the last 4 planet slots
(slots 44-47) for the one live comet group and plays the schedule into them,
indexed by the env's step counter (works under vmap). Comets don't rotate; they
appear mid-tick on first placement (no collision that tick) and expire (with
garrison) when the path ends.

## Not done yet
- ⏳ Re-measure GPU SPS WITH comets (run `jax_bench.py` on Kaggle GPU again).
- ⏳ Possible optimization: per-tick fleet-compaction `argsort` may bottleneck GPU.
- ⏳ RL layers: observation encoder, policy (entity transformer), PPO self-play.

## Key engine facts baked in (don't relearn these)
- Planet rotation for the tick producing state `step=t` uses `S=t-1` (the step
  BEFORE increment). Measured, not guessed.
- Rotation is recomputed from INITIAL angle/orbital-radius every tick, never
  integrated. We freeze `p_init_a`/`p_orb_r` at reset.
- Per-tick order: launch → production → planet paths → fleet move+swept collision
  → apply planet move → drop dead fleets → combat. Launch is BEFORE production;
  fleets launched this tick also move/collide this tick.
- Combat: sum ships per owner on a planet; largest minus second-largest survives;
  exact tie → 0 survivors; surplus vs garrison flips ownership if it exceeds it.
- Fleet ids are internal — JAX drops them. Compare fleets by content, not id.
- Map gen is CPU-only (rejection sampling); float32 for training, float64 only
  for the parity check (so geometry isn't pre-rounded).

## Config / sizes
`MAX_P=48` planet slots, `MAX_F=1024` fleet slots, `NUM_AGENTS=2` (2-player
default). `map_bank.MAX_P` and `sim_jax.MAX_P` must stay equal.

## 4-player (4v4) maps + sim
The engine generates maps **identically** for 2p and 4p — same RNG order, same
`generate_planets`. The ONLY difference is home assignment: 2p sets owners
`{0,3}` on the chosen symmetric group, 4p sets owners `{0,1,2,3}`. So a seed's
planet geometry is the same in both modes; only ownership differs. Combat in
`sim_jax.step` already generalises over `NUM_AGENTS` (argmax/sort over owner
columns); `outcome`'s winner is generic too (unique top scorer w/ max>0, else
tie). The one thing 4p combat needs is enough owner columns, so 4p code must run
with `NUM_AGENTS=4` (else owners 2,3 are ignored).

| File | Role |
|---|---|
| `jax_parity_test_4p.py` | **The 4v4 golden-rule proof.** Sets `SJ.NUM_AGENTS=4`, drives the real 4-player engine, checks map repro + full-episode dynamics (planets+fleets+comets) frame-exact. PASS = fast sim == Kaggle 4v4. |
| `build_bank_4p.py` | Builds the diverse 4p training bank (`map_bank_4p.npz`). Spot-checks seeds vs the engine before baking. CLI: `--n --seed0 --out --T`. |

Verify + build:
```bash
python jax_parity_test_4p.py             # 4p == engine, full episode, 6 seeds
python build_bank_4p.py --n 2048         # diverse 4p bank (~0.9s/map, comet-bound)
```

**Why NOT flip the global `NUM_AGENTS`:** `features.py` builds `NUM_AGENTS` obs
channels and `train.py` reward uses `winner == 1 - seat` (2p-only) — flipping
silently corrupts the 2p model/reward. The 4p test sets it module-locally; the
eventual 4p trainer sets it + uses a 4p reward.

**Seat diversity:** maps are seat-AGNOSTIC (the four homes are 90° rotations of
one group), so one map serves all four seats. The learner must rotate which
owner (0/1/2/3) it controls per env — a trainer-side choice, not a baked one
(see the seat-asymmetry note: spin is always CCW so seats are non-equivalent).
**Playground diversity** = the seed range (distinct seeds → 16–36 planets,
different layouts, spin rates, comet schedules).
