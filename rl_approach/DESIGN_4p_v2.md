# Orbit Wars — 4v4 Agent Design Proposal (v2)

**Supersedes `features_4p_DESIGN.md` (v1).** This is a full redesign, not a patch.
The organizing idea: present every region's resolved future as **fact**, and let
the network supply **all** judgement — including which regions matter and whether
to coordinate.

---

## 0. The load-bearing constraint — the fact/opinion boundary

Everything below rests on one distinction. Get it wrong and the whole design
quietly collapses back into "we hard-coded our opinions."

**"What's going to happen at that corner" is not fully determined by physics.**
The combat rule is a fact. Orbital motion is a fact. But the garrison at planet
*X* in 12 turns depends on whether someone *launches* at it — and a launch is a
decision, not a law of motion. So a forward projection is a fact **only** under a
specific condition. There are exactly three kinds:

1. **Committed-state projection — fact.** Roll the current board forward:
   existing garrisons + fleets *already in flight* + production + orbital motion,
   under the exact engine combat rule, assuming **no new launches**. This is not a
   prediction about anyone's strategy. It is "the fully resolved consequence of
   what is already committed on the board." Opinion-free.
2. **Counterfactual projection — conditional fact.** "*If* a fleet marched *i→j*
   now, when does it arrive and what does it meet?" Honest because it is an
   *if-then*, not a claim the march happens. This is the relational tensor
   (Operator B).
3. **Opponent-policy projection — opinion. Forbidden.** "Player 2 will probably
   hit my weak flank." Requires modeling their strategy. This never goes in a
   feature.

**The rule:** features carry only kinds (1) and (2). The network owns everything
that needs kind (3).

**The guard — defend this like the sun.** The seductive failure mode is making
the projection "smarter" by assuming behaviour — e.g. *"assume each owner
reinforces its weakest planet."* In that one line the projection silently becomes
an opinion and poisons every feature derived from it. The committed-state
projector must stay strictly do-nothing. No assumed launches, ever.

**One honesty note that sounds like a problem and isn't:** a far-future
projection isn't *wrong*, it's *incomplete* — more uncommitted launches will have
intervened. So horizon length is a **usefulness** tradeoff (near-term is sharp and
actionable; far-term is coarse), **not** a fact/opinion tradeoff. You never lie by
projecting further; you just learn less. This is why Operator A feeds a *curve*,
dense near now and coarse far out, rather than a single horizon number.

---

## 1. The shape of the redesign

Two factual operators feed one judgement layer.

```
   ┌─────────────────────────────────────────────────────────────┐
   │  OPERATOR A — temporal resolution (per entity)               │
   │  committed-state trajectory: who holds each corner, how       │
   │  strong, what garrison — sampled over time. FACT.            │
   ├─────────────────────────────────────────────────────────────┤
   │  OPERATOR B — spatial-interaction resolution (per pair)      │
   │  conditional march facts: if i marches on j, the orbit-aware  │
   │  cost and the outcome it meets. CONDITIONAL FACT.            │
   ├─────────────────────────────────────────────────────────────┤
   │  JUDGEMENT LAYER — the network                               │
   │  owns every conclusion: which corners matter, who the threat │
   │  is, whether to coordinate, when to wait. LEARNED.          │
   └─────────────────────────────────────────────────────────────┘
```

**The clean statement of the whole design:**

> Present every corner's committed-state trajectory and every pair's conditional
> outcome as resolved facts. Let the network supply all judgement, including which
> corners matter and whether to coordinate.

This is the existing doctrine — *"features reflect states, heuristics solve
states, let coordination emerge"* — finally made systematic, instead of applied in
some boxes and violated in others.

---

## 2. What this prunes — and why pruning is the point

| removed / demoted | why it violated the boundary |
|---|---|
| `in_my` / `in_leader` / `in_rest` (raw incoming sums) | **Cut.** Double-count colliding rivals — in 4p two attackers on one planet *annihilate*, they don't add. The committed-state trajectory resolves that collision correctly. |
| `dip`, `at_horizon`, `t_change`, `will_lose`, `will_gain` | **Cut.** A summary statistic is a micro-opinion: `dip` asserts "the minimum matters," `at_horizon` asserts "the endpoint matters." The *curve itself* is the fact. |
| `affordable` (boolean) | **Cut.** Bakes the decision threshold into the feature. The raw signed `capture_margin` is the fact. |
| `t_reach_any` / `t_reach_leader` (min-reductions) | **Cut.** Min-reduction collapses a many-source relationship to one scalar. All-pairs facts (Operator B) carry it without the collapse. |
| `is_leader_owned`, fleet `is_leader`/`is_rest`, leader/rest threat splits | **Demoted.** `owner_share` is a fact; the trajectory shows which owner takes each corner when. "The leader is the threat" is judgement. (Aggregate `leader_share`/`my_rank` survive as global *facts*.) |
| target-centric allocation head | **Cut.** Hard-coded "coordinate, target-first, to capture" and foreclosed feints/repositioning/non-capture launches. Replaced by the expressive head (§5). |

---

## 3. Operator A — the committed-state trajectory (the spine)

### 3.1 Already built
`garrison_projection` (features.py) is *exactly* the right temporal operator:
do-nothing, honors in-flight fleets via `f_target`/`f_arrival`, applies the exact
engine combat rule, returns full `o_traj`/`s_traj`. Make it the **spine**, strip
the editorializing wrappers.

### 3.2 Strict definition (must not drift)
Per planet, roll forward under: production tick → resolve in-flight fleet arrivals
with the real combat rule (top-1 minus top-2 survives → garrison fight → flip) →
orbital motion. **No new launches.** Output per planet: owner + garrison at each
future turn.

### 3.3 What gets fed — a sampled curve, not a verdict
Sample at **t = 0, 1, 2, 4, 8, 16** (geometric). Per slice:
- `ships_norm(t)` — projected garrison
- `is_mine(t)` — I hold it
- `is_other(t)` — a rival holds it (neutral = neither bit)
- `owner_share(t)` — ship-share of whoever holds it (reduction over `s_traj`/`o_traj`)

### 3.4 Planet token — 33 entity + 8 global = 41
| group | features |
|---|---|
| static facts (9) | x, y, dist_sun, is_orbiting, orb_cos, orb_sin, prod, is_comet, expiry_norm |
| trajectory spine (24) | for t ∈ {0,1,2,4,8,16}: ships_norm(t), is_mine(t), is_other(t), owner_share(t) |

Current ownership/ships are the *t=0* slice — no separate "situation" block.

### 3.5 Fleet token — 11 entity + 8 global = 19
| group | features |
|---|---|
| where / heading (4) | x, y, cos_h, sin_h |
| committed outcome (4) | t_impact, tgt_mine, tgt_other, will_die_sun |
| whose (3) | ships_norm, is_mine, owner_share |

### 3.6 Globals — 8
`game_phase, my_share−0.25, prod_share−0.25, leader_share−0.25, my_rank/3,
ang_vel_norm, alive_frac=(alive−1)/3, next_comet_norm`. All aggregate facts.

### 3.7 Normalization
Every squash (`log1p(500)`, `tanh` scales) is 1v1-tuned. Dump histograms of raw
ship counts, ETAs, garrisons from real 4p games and re-fit before trusting them.

---

## 4. Operator B — the relational tensor (conditional march facts)

All-pairs `48 × 48`, FROM-axis = every planet (interaction is owner-independent
geometry; who benefits is read off the endpoint tokens).

### 4.1 Six channels
Geometry (owner-free, once):
| ch | feature | how | why |
|----|---------|-----|-----|
| R0 | `travel_now` | `tanh(t_ij / 40)`, orbit-aware ETA launching now | cost today |
| R1 | `travel_best` | `tanh(min_τ t_ij(τ) / 40)`, τ∈{0,4,8,12,16,24,32} | best this march gets — orbital optionality |
| R2 | `window_open` | `tanh(argmin_τ / 16)` | turns until that best window (0⇒now) |
| R3 | `sun_blocked` | i→intercept(j) segment within sun radius | route fatal — forbid |

Interaction (ownership read from tokens):
| ch | feature | how | why |
|----|---------|-----|-----|
| R4 | `capture_margin` | `signed_norm(ships_i − defenders_at_arrival_j @ t_ij)` | **continuous, signed**. No threshold baked in. |
| R5 | `reinforce_race` | `tanh((t_ij − t_reinforce_j)/20)`, sentinel if j neutral | does an attack from i beat j's nearest reinforcement |

### 4.2 Continuous, never thresholded
`capture_margin` is raw signed, not an `affordable` bit. The worth-it boundary is
a *decision* — stays in the policy (place it differently when ahead vs desperate).

### 4.3 No separate action tensor
The v1 me-centric `48×48×4` menu is just the **mine-rows** of this tensor
(`R[i,:]` for `i` I own). Action head attends to those rows directly.

### 4.4 Contested regions emerge
"How contested is corner j" = a tensor *column* (all sources reaching j + margins).
Attention assembles it; you draw nothing.

---

## 5. The judgement layer — the network owns every conclusion

### 5.1 Embedding
Planet `(≤48, 41)` and fleet `(≤1024, 19)` → linear → `d_model = 256`, plus type
embedding (planet/fleet/comet). Single token stream N ≤ 1072.

### 5.2 Edge bias (relational injection)
Relational `48×48×6` → 2-layer MLP → `48×48×8` (one bias/head), added to
planet↔planet attention logits at **every** layer (Graphormer-style):
`attn[i,j] = (Q_i·K_j)/√d + b_h(R_ij)`. Plus a tiny `[t_impact, tgt_match]` edge
bias linking each fleet to its target planet.

### 5.3 Depth
**L = 5**, pre-norm, 4× FFN. Multi-front geometry is 2–3 hop; 3 layers is thin.

### 5.4 Action head — expressive, not prescriptive
The late-game freeze is **not** an action-expressibility problem (the engine
accepts a *list* of launches/turn — multi-source fire is legal). It was a
**credit-assignment / value** problem: the solo-capture cost model made each
isolated launch look unaffordable, so each planet, deciding alone, passed.

Fix is *capability + reason to act*, never a coordination prior:
- **Autoregressive joint launches.** Each launch conditions on launches already
  chosen this turn (re-embed running commitment) — ability to agree on a target
  across planets, and equally to feint/reposition/split/pass.
- **Sizing** via `Beta(α, β)` per launch (or folded into the AR head).

Give ability + dense reason; let it *discover* co-firing. If the freeze persists
afterward, you have evidence the capability exists and is unused → investigate why.

### 5.5 Value head
Distributional **quantile** critic (~32 quantiles) over placement return. 4p
placement is high-variance (kingmaker swings, eliminations); distributional learns
far better than scalar MSE — and a good critic is what makes the joint payoff of
co-firing visible.

### 5.6 Reward — dense, provably non-biasing
Potential-based shaping (Ng et al. 1999) under terminal placement:
`φ(s) = w1·my_share(s) + w2·prod_share(s)`, `r_t = γ·φ(s') − φ(s)` (+ terminal
placement). Shaping provably leaves the optimal policy unchanged.

### 5.7 Auxiliary heads (train-only, never fed to policy)
Trajectory is now an *input* → don't re-predict it. Re-purpose aux to **opponent
next-launch prediction** — a representation regularizer that forces the trunk to
encode rival tendencies, keeping that (kind-3) signal out of the policy inputs.

### 5.8 Training
PPO + shaped reward; existing self-play + heuristic + checkpoint-pool mix;
**4-fold symmetry augmentation** every batch (reflect across both mirror axes,
relabel actions — 4× data free on a symmetric board); aux loss ~0.1–0.3, annealed.

---

## 6. Two places not to overswing
- **Don't hand-partition space into named regions.** Where you draw the boundary
  is an opinion. Keep facts per-entity (A) and per-pair (B); let attention cluster.
- **Don't mistake this for "raw observations, learn everything."** Still precompute
  the expensive physics (committed-state trajectory, intercept geometry, j-scan
  solver) outside the model — that's a **calculator**, not an opinion. The line is
  **physics yes, strategy no**, not *nothing precomputed*.

---

## 7. Build & proof order
1. **Reward shaping + prune.** Strip cut features (§2), add shaped reward. Verify
   value loss descends on 4p self-play. *Nothing downstream matters until the
   gradient is dense.*
2. **Operator A as the spine.** Replace incoming/forecast with the sampled
   committed-state trajectory.
   - **Committed-state guard test (non-negotiable):** assert the projector
     introduces zero new launches — every future garrison change traces to
     production, an in-flight fleet, or orbital sweep, never an invented launch.
   - Parity smoke: shapes `(48,41)`, `(1024,19)`; no NaN; masks fire. One 4p game
     vs the real engine (`validate.py` pattern).
3. **Operator B as edge bias.** `48×48×6`, geometry shared with the mine-row action
   menu. Continuous margins, no `affordable`.
4. **Expressive action head + distributional value.** Autoregressive joint
   launches; quantile critic.
   - **Validate against the losing logs:** does the 11–16-planet freeze lift
     *without* any coordination prior? If yes, the fix is confirmed. If no,
     investigate the value head before adding structure.
5. **Instrument before scaling.** Feature-ablation harness (zero a channel, measure
   placement delta) + behavioural probes (does it ever launch on a turn an edge
   dipped? does it ever co-fire?).

### Pre-registered v1 gate
4p games run clean · placement beats random + scripted · entropy > ~1 (no
collapse) · seat spread balanced across all four quadrants.

---

## 8. Open decisions
| decision | status | note |
|---|---|---|
| Trajectory sample points {0,1,2,4,8,16} | tunable | more near-term slices sharpen defense timing |
| Aux opponent-modeling weight | tunable | start low; never let it leak into the policy head |
| Horizon beyond 16 | gated | extend only if the value head shows it needs longer-range signal |

---

## Appendix — dimension summary (lock for `features_4p.py` / model)
```
PLANET token : 33 entity + 8 global = 41
   static (9)      : x, y, dist_sun, is_orbiting, orb_cos, orb_sin, prod, is_comet, expiry_norm
   trajectory (24) : {ships_norm, is_mine, is_other, owner_share} × t ∈ {0,1,2,4,8,16}
FLEET token  : 11 entity + 8 global = 19
   where (4) : x, y, cos_h, sin_h
   outcome(4): t_impact, tgt_mine, tgt_other, will_die_sun
   whose (3) : ships_norm, is_mine, owner_share
GLOBALS      : 8   (all aggregate facts)
RELATIONAL   : 48 × 48 × 6   (edge bias; mine-rows double as the action menu)
   geometry    : travel_now, travel_best, window_open, sun_blocked
   interaction : capture_margin (continuous, signed), reinforce_race
Network I/O  : proj_p → 41, proj_f → 19, value → quantile(placement)
Trunk        : L = 5, pre-norm, 4× FFN, per-head edge bias every layer
Action head  : autoregressive joint launches + Beta sizing
```

**The two-sentence test for any future feature:** Would two experts running
opposite strategies agree on this number? If yes, it's a fact — precompute it. If
it already encodes what to do, it's an opinion — the network must earn it from
reward.
