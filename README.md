# Orbit Wars — Multi-Agent Reinforcement Learning for a Real-Time Strategy Game

Kaggle competition agent. **Final placement: 38th of 4,404.**

A PPO self-play agent for a 500-turn, continuous-space RTS, built end-to-end:
a frame-exact GPU reimplementation of the game engine, a custom PPO trainer
written in raw JAX with no RL framework, a 165,841-parameter entity transformer,
and a single-file pure-NumPy inference agent.

> Game rules and the observation/action specification: [`GAME_SPEC.md`](GAME_SPEC.md)
> Full technical reconstruction with evidence: [`PROJECT_DOSSIER.md`](PROJECT_DOSSIER.md)
> Session-by-session engineering log: [`devlog.md`](devlog.md)

---

## The game

Two or four players compete on a 100×100 continuous board with a sun at the
centre. Planets orbit the sun; comets fly through on elliptical paths; fleets
travel in straight lines at a speed that depends nonlinearly on fleet size.
Fleets die if they cross the sun or leave the board. Games last 500 turns and
the player with the most total ships wins.

Each turn an agent returns a list of `[from_planet_id, direction_angle, num_ships]`.
There is no "attack planet X" action — you fire into empty space at an angle, and
hitting a moving target is a physics problem you have to solve yourself.

## Results

All evaluations run in the real Kaggle engine, seat-balanced.

| Matchup | Run 1 | Run 2 | Phase 2 | Phase 3 (shipped) |
|---|---|---|---|---|
| vs. strongest public agent | 1W–9L | 9W–11L | 16W–4L | **19W–1L** |
| vs. own heuristic agent (`iter_9`) | 28W–2L | 20W–0L | 20W–0L | — |
| vs. 8-predator scripted panel | — | — | 96–0 | **96–0** |
| vs. previous champion | — | — | 27W–3L | **20W–4L** |

| Metric | Value |
|---|---|
| Simulator throughput | **150,104 env-steps/sec** (single GPU, B=8192) |
| Training throughput | 12,671 env-steps/sec end-to-end (median) |
| Total training | **1,550,473,216 environment steps / 7,961,639 games** |
| Policy parameters | **165,841** |
| Engine parity | frame-exact over full 500-turn episodes, worst error ~1e-14 |
| Aiming accuracy | **0 geometric misses / 828 launches** |
| Invalid actions emitted | **0**, across every training run |
| Inference-port parity | 1.4e-5 max logit deviation, argmax identical |

## Architecture

The central design decision is a strict separation between a learned strategic
policy and a deterministic physics layer:

```
EnvState
   │
   ├─ features.py ......... all physics precomputed: distances, orbital
   │                        projection, travel times, capture costs, an 8-turn
   │                        forward combat rollout
   │                          → 48 planet tokens × 22 feats
   │                            128 fleet tokens × 15 feats
   │                            48×48×4 pair-physics edge tensor
   │
   ├─ model.py ............ 3-layer pre-LN entity transformer (D=64, 4 heads)
   │                        pointer head: logit(i→j) = q_i·k_j/√D + w_e·E[i,j]
   │                          → per-planet (target, fraction-of-garrison)
   │
   ├─ actions.py .......... deterministic aiming: vectorized reachability scan
   │                        over 200 turns + 12-step bisection to the continuous
   │                        crossing time, with spawn-point correction
   │                          → (launch angle, ship count)
   │
   └─ sim_jax.py .......... vmapped engine, 2048 games in parallel
```

**The network never computes a distance or an angle.** It decides *which planet
to attack and with what fraction of the garrison*; a solver converts that intent
into a heading. Both boundaries are unit-tested against the real engine.

### Action masking

Illegal sources are masked **before** log-softmax, so a forced-HOLD row
contributes exactly zero log-probability and zero entropy — and therefore zero
gradient. The fraction head's log-prob and entropy are excluded whenever the
sampled target is HOLD. Verified by an invalid-action counter that read 0 for
every update of every run.

Sun-blocked shots are deliberately *not* masked — they fly and die, and the
policy learns from the consequence.

## Repository layout

```
├── GAME_SPEC.md               game rules, observation & action format
├── PROJECT_DOSSIER.md         full technical reconstruction + evidence
├── devlog.md                  session-by-session engineering log
│
├── main.py, iter_5..9.py      heuristic agent lineage (pre-RL)
├── agent_logs/                real game logs + the analysis scripts
│
└── rl_approach/
    ├── oracle.py              drives the real engine, records ground truth
    ├── sim_numpy.py           readable reference dynamics
    ├── sim_jax.py             vectorized production simulator
    ├── parity_test.py         numpy == engine
    ├── jax_parity_test.py     JAX == engine, full episodes incl. comets
    ├── validate.py            40+ seeds, adversarial policy, f64 + f32 drift
    │
    ├── features.py            physics → tokens + edge tensor
    ├── model.py               entity transformer, pointer + fraction + value
    ├── actions.py             (target, fraction) → (angle, ships)
    ├── train.py               PPO self-play, hand-written Adam/GAE/entropy ctrl
    │
    ├── features_np.py         numpy twins of the above, for inference
    ├── np_agent.py
    ├── build_submission.py    inlines everything into one self-contained file
    ├── submission/main.py     the shipped agent (no JAX, no dependencies)
    │
    ├── model_4p.py            4-player two-stream architecture (see below)
    ├── features_4p.py
    ├── train_4p.py
    ├── jax_parity_test_4p.py  4-player frame-exact parity
    │
    ├── run_2_outputs/         trained checkpoints + full metrics logs
    ├── eval_pool/             benchmark opponent (third-party, see Credits)
    └── kaggle/                offline-GPU notebook pipeline
```

## Training

PPO written from scratch in JAX — no RL library, no Flax/Haiku/Optax; even Adam
is hand-implemented.

| | |
|---|---|
| Batch × rollout | 2048 envs × 128 steps = 262,144 steps/update |
| γ / GAE λ / clip | 0.999 / 0.95 / 0.2 |
| Optimizer | Adam 3e-4, global grad-norm clip 0.5 |
| Reward | terminal ±1 + potential-based shaping on ship share (Ng et al. 1999) |
| Opponents | 20% scripted predators · 40% historical pool (20 snapshots) · 40% mirror |
| Evaluation | held-out map bank (64 maps, disjoint seed range) |

Two failure modes were diagnosed and fixed, neither visible in aggregate curves:

**Entropy collapse.** A fixed entropy coefficient sets a *price*, not a *level* —
a confident policy simply pays it, and run 1 collapsed to entropy 0.12.
Replaced with a SAC-style multiplicative target controller:
`ent_coef ← clip(ent_coef · exp(η·(target − entropy)), 1e-4, 0.05)`.
Entropy recovered to a 1.2–1.8 band and passive turns fell from 94% to 55%.

**Seat asymmetry.** Board rotation is always counter-clockwise, so the two
starting positions are *not* mirror-equivalent. Run 1 trained one seat only and
won ~15% of games from the other. Randomizing the learner's seat per episode
brought both seats to parity.

## The interception solver

Five generations, each replacing a specific measured failure:

| Ver | Method | Fixed |
|---|---|---|
| v0 | Newton–Raphson | *(removed — wrong basin on oscillating distance)* |
| v1 | Damped fixed point (0.6/0.4) | divergence |
| v2 | Integer-turn array scan | continuous-vs-integer mismatch; circular ship↔speed dependency |
| v3 | 2-pass fixed point + adaptive horizon | wasted scanning; transit-time reinforcements |
| v4 | Vectorized scan + 12-step bisection | non-contraction for fast orbiters; sub-tick aiming; batch parallelism |

The core difficulty is a circular dependency — ships → speed → travel time →
garrison at arrival → ships needed — against a target moving on an arc. v2
dissolves it by enumerating over integer arrival turns instead of solving for
them. v4 removes it architecturally: the policy fixes the ship count first, so
speed is known before the solve begins.

## 4-player agent

**Designed, implemented, and parity-validated — but never trained.** The
checkpoints in this lineage represent 128 environment steps of CPU smoke tests.
The shipped submission plays 4-player games with the 2-player model, zero-shot.

The architecture is a genuine redesign: a 7.5M-parameter dual-stream
edge-conditioned transformer with separate source-centric *navigation* and
destination-centric *battle* attention fused by a learned per-planet gate,
rank-based canonical opponent ordering (never raw player id, so coalition and
kingmaker behaviour is representable), a 32-quantile distributional critic, and
a Beta-distributed continuous sizing head.

## Reproducing

```bash
cd rl_approach

python parity_test.py                    # numpy == engine
python map_bank.py                       # bake map banks (not tracked; regenerable)
python jax_parity_test.py                # JAX == engine, full episodes
python validate.py 40                    # 40 seeds, adversarial policy
python jax_bench.py --B 8192 --T 256     # throughput

# training (GPU)
python train.py --B 2048 --T 128 --updates 2000

# rebuild the submission from a checkpoint
python build_submission.py --ckpt run_2_outputs/run2_phase_3_outputs/ckpt_phase3_004607.pkl
python test_submission.py
```

Kaggle competition GPU notebooks have no internet access. `kaggle/` contains a
two-stage offline pipeline: a CPU notebook with internet downloads the CUDA JAX
wheels and bakes the map banks into a dataset, and the offline GPU notebook
installs from those local wheels. See [`kaggle/INSTRUCTIONS.md`](rl_approach/kaggle/INSTRUCTIONS.md).

## Not tracked in this repo

Excluded to stay within GitHub's limits; all regenerable:

- `map_bank*.npz` — pre-baked maps. `map_bank_4p.npz` is 132 MB, over GitHub's
  hard 100 MB per-file limit. Rebuild with `map_bank.py` / `build_bank_4p.py`.
- `*.zip` — code bundles uploaded to Kaggle as datasets; every one duplicates
  source already tracked here.
- `rl_approach/ckpt_4p*.pkl` — untrained 4-player smoke checkpoints.

The trained 2-player checkpoints in `rl_approach/run_2_outputs/` **are** tracked.

## Credits

`rl_approach/eval_pool/producerlite_exp48/` is **not my work** — it is another
competitor's publicly published agent, extracted from a public Kaggle notebook
and used here purely as a benchmark opponent. It is the strongest external
baseline the agent was measured against.

## Tech stack

Python · JAX (`jit`, `vmap`, `lax.scan`, `value_and_grad`) · NumPy ·
`kaggle_environments` · CUDA 12

No PyTorch, TensorFlow, Flax, Optax, or RL libraries in this codebase. The
transformer, PPO, Adam, GAE, entropy controller, simulator, feature extractor,
and inference engine are all hand-written.
