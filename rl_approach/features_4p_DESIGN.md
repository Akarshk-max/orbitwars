# 4v4 Feature Doctrine — the Commander's Sensor Suite

> The model is a commander in a tent. It never sees the battlefield directly —
> it sees **intelligence reports**. Every number below is one line of that
> report. If a decision needs a fact, the fact must be on a card or in the
> tensor; the network learns *judgement*, never *physics*.
>
> Three reports cross the commander's desk every turn:
>   1. **PLANET cards** — one per planet (≤48): the holdings.
>   2. **FLEET cards** — one per fleet in transit (≤1024): the moving armies.
>   3. **The 48×48 tensor** — the cost of every possible march A→B.
>
> Each card answers three questions: **WHERE** is it (space), **WHAT'S COMING**
> (time), **WHOSE & HOW DANGEROUS** (situation). The 4v4 jump is entirely in
> that third question: there are now three rivals, not one.

---

## The doctrine: rank, not name

The single idea the whole design turns on. We never tell the commander
"this is Player 2's planet." We tell him **"this is the LEADER's planet"** —
labelling every rival by its current **ship-share rank**, recomputed each turn:

```
   leader   = the rival with the most ships  → the threat to suppress
   the rest = everyone else                  → rivals / prey / allies
```

Two payoffs:
- **Permutation invariance** — the commander doesn't care *which* numbered
  player leads; "leader" always means the same thing, so every game teaches
  the same lesson (no re-learning the concept 3×).
- **Strategy for free** — "suppress the leader" is the spine of coalition play,
  and it's now written directly into the input.

v1 uses a **2-way split (leader / rest)** plus a **continuous owner-strength**
number, which lets the commander tell 2nd from 3rd without paying for three
sparse channels. A full leader/2nd/3rd split is the documented v1.1 lever.

---

## REPORT 1 — the PLANET card (24 features + 6 globals = 30)

```
  ┌───────────────────────── PLANET CARD ─────────────────────────┐
  │                                                                │
  │  🛰 WHERE (space — owner-agnostic, unchanged from 1v1)         │
  │     0  x            position on the board                      │
  │     1  y                                                       │
  │     2  dist_sun     how close to the deadly sun               │
  │     3  is_orbiting  is it spinning (so it MOVES while you fly) │
  │                                                                │
  │  👁 WHOSE & HOW STRONG (situation — the 4v4 heart)            │
  │     4  is_mine                                                 │
  │     5  is_enemy     any rival (kept for a quick "not mine")    │
  │     6  is_neutral                                              │
  │     7  ships        garrison size                              │
  │     8  prod         build rate                                 │
  │     9  owner_share  ◄NEW how strong is THIS owner overall      │
  │    10  is_leader_owned ◄NEW does the LEADER hold it            │
  │                                                                │
  │  ⏱ WHAT'S COMING (time — threats, split by rank)             │
  │    11  in_my        my ships inbound                           │
  │    12  in_leader    ◄NEW ships inbound from the LEADER         │
  │    13  in_rest      ◄NEW ships inbound from the others         │
  │    14  t_my         when my soonest fleet lands                │
  │    15  t_leader     ◄NEW when the leader's soonest lands       │
  │    16  t_rest       ◄NEW when the others' soonest lands        │
  │                                                                │
  │  ⏱ HOW EXPOSED (reachability — the cheap threat-geometry)    │
  │    17  t_reach_any    ◄NEW soonest ANY rival COULD reach here  │
  │    18  t_reach_leader ◄NEW soonest the LEADER could reach here │
  │         (covers not-yet-launched threats — a stack parked      │
  │          one jump from my weak planet. Free: it's a reduction  │
  │          over the travel-time matrix we already compute.)      │
  │                                                                │
  │  🔮 THE DO-NOTHING FORECAST (time — unchanged, already 4-owner)│
  │    19  will_lose    if I sit still, do I lose it?              │
  │    20  will_gain    …or gain it?                               │
  │    21  t_change     when does that flip happen                 │
  │    22  dip          how low its garrison sags meanwhile        │
  │    23  at_horizon   ships it ends with in 16 turns             │
  │                                                                │
  └────────────────────────────────────────────────────────────────┘
```

**Why these and not more.** Space and the forecast carry over from the run-2
1v1 agent essentially verbatim — the forecast block already simulates 3+ owners
fighting over a contested planet (`garrison_projection`'s argmax/sort branch),
it just needs `NUM_AGENTS=4` switched on. The *only* new intelligence is in the
two situation lines (who owns it, is it the leader) and the rank-split threat
lines. `t_reach_*` is the v1 stand-in for a full per-opponent threat tensor —
same question ("can a rival hit this soon?"), 1/48th the cost.

---

## REPORT 2 — the FLEET card (12 features + 6 globals = 18)

```
  ┌────────────────────────── FLEET CARD ─────────────────────────┐
  │                                                                │
  │  🛰 WHERE        0 x   1 y   2 cos   3 sin (heading)           │
  │                                                                │
  │  ⏱ WHAT'S COMING                                              │
  │     4  t_impact    turns until it lands                        │
  │     5  tgt_mine    aimed at MY planet                          │
  │     6  tgt_other   aimed at someone else's                     │
  │     7  will_die    burns up in the sun en route                │
  │                                                                │
  │  👁 WHOSE                                                      │
  │     8  ships       army size                                   │
  │     9  is_mine                                                 │
  │    10  is_leader   ◄NEW the LEADER's army (priority intercept) │
  │    11  is_rest     ◄NEW someone else's                         │
  │                                                                │
  └────────────────────────────────────────────────────────────────┘
```

A fleet that is the **leader's** and aimed at **my** planet is the single most
urgent object on the board. The card now states both facts plainly so the
commander can triage interceptions.

---

## STAMPED ON EVERY CARD — the 6 GLOBALS (the war room board)

```
  ┌──────────────── GLOBALS (identical on every card) ─────────────┐
  │  0  game_phase        how late it is (0→1)                      │
  │  1  my_share − 0.25   am I above/below my fair 4-way share      │
  │  2  leader_share−0.25 ◄NEW how dominant is the leader (runaway  │
  │                        detector → the gang-up trigger)          │
  │  3  my_rank / 3       ◄NEW am I 1st…4th (0=leader … 1=last)     │
  │  4  prod_share − 0.25 the income race                          │
  │  5  ang_vel_norm      how fast the map spins (physics)          │
  └────────────────────────────────────────────────────────────────┘
```

`leader_share` and `my_share` together answer "how far behind the leader am I"
— the exact pressure that should provoke suppression.

---

## REPORT 3 — the 48×48 MARCH-COST TENSOR

Every planet card describes a holding *alone*. The commander's actual job is
**"march ships from A to B"** — a *relationship* between two planets. That lives
in the tensor: row = a planet I might launch **from**, column = where I aim.

```
              TO  p0  p1  p2  ...  p47
            ┌──────────────────────────┐
   FROM p0  │ ──  ✦   ✦   ...   ✦      │   each ✦ = 4 numbers about
        p1  │ ✦   ──  ✦   ...   ✦      │   that one march:
        p2  │ ✦   ✦   ──  ...   ✦      │
        ...                              │     • travel_turns (orbit-aware)
        p47 │ ✦   ✦   ✦   ...   ──     │     • defenders_at_arrival
            └──────────────────────────┘     • affordable (my ships ≥ def?)
              diagonal blank = no self-march  • sun_blocked
```

The model collapses those 4 numbers into **one nudge** per cell — *"this march
is wise / foolish"* — added to its attack-target score (`model.py:128`).

**Why it stays a SINGLE tensor in 4v4 (not 3×48×48):**
- Its purpose is to **choose MY move**, so its FROM-axis must be MY planets. A
  rival's launch matrix can't feed the action head — the policy never launches
  from a rival's planet.
- `defenders_at_arrival` already reads the **4-owner** forecast, so this tensor
  is *already* 4v4-correct.
- Leader-awareness about the *target* still reaches the action: the target's
  own card carries `is_leader_owned`, and the action head reads that card.
- The rival-threat geometry a 3× tensor would add is delivered far more cheaply
  by the `t_reach_any` / `t_reach_leader` planet features above — a reduction
  over the same travel-time matrix this tensor already builds.

**The documented v2 (gated on data):** if v1 shows the agent getting snowballed
because it's blind to multi-front geometry, add a **3×48×48 threat tensor** —
one march-cost view per rival rank — wired into the *trunk* (not the action
head) as relational context. The geometry is owner-independent, so the three
views *share* the expensive distance/sun math; only the defender channel
differs. That sharing is what makes the upgrade affordable. **Do not build it
until v1 data demands it.**

---

## DIMENSION SUMMARY (lock these for `features_4p.py`)

```
   PLANET token : 24 entity + 6 global = 30      (was 22)
   FLEET  token : 12 entity + 6 global = 18      (was 15)
   GLOBALS      : 6                              (was 4)
   EDGE tensor  : 48 × 48 × 4                    (unchanged shape & channels)
```

Network I/O change is minimal: `proj_p` 22→30, `proj_f` 15→18, value head
re-targeted to the 4p placement return (no structural change). Trunk (L=3
permutation-invariant transformer + pointer/fraction heads) is kept verbatim —
it's already the right inductive bias for multi-agent.

---

## BUILD & PROOF ORDER

1. Flip `sim_jax.NUM_AGENTS = 4`; generalize `outcome()` winner to argmax+tie
   and return per-seat placement rank.
2. `features_4p.py`: implement the tables above. Reuse `garrison_projection`,
   `_incoming` (split me/leader/rest by recomputing rank), and the travel-time
   matrix from `edge_features` (reduce it for `t_reach_*`).
3. **Parity smoke** (non-negotiable): vmap-extract one 4p state, assert shapes
   `(48,30)`, `(1024,18)`, `(48,48,4)`, no NaN, masks fire. Then play one 4p
   game in `sim_jax` vs the real `kaggle_environments` 4p engine and assert the
   state matches (the `validate.py` pattern).

## PRE-REGISTERED v1 GATE (success = a learning signal, not a champion)

- 4p games run **clean** (no NaN, eliminations handled), AND
- placement **beats** random + scripted baselines, AND
- entropy stays **> ~1** (no collapse), AND
- seat spread **balanced** across all 4 quadrants (no positional bias).

If the agent under-defends the leader's pushes, escalate the enemy split to
leader/2nd/3rd (v1.1) **before** reaching for the 3×48×48 tensor.

---

## STRESS TEST (Jun 15) — does it pre-chew the math?

Ran the suite against 11 battlefield conditions. The tactical/forecast/economy
core is **fully pre-chewed** — in the attack/defend/route/expand loop the model
does judgement only, never trig/algebra/coordinate-geometry. Four leaks found:

**BAKE IN NOW (free correctness — no new dims):**
1. **Rank stability.** Compute rank over *alive* players only; break
   ship-share ties by **fixed player id** so the `leader` label can't flicker
   turn-to-turn (a flickering label scrambles is_leader/in_leader/t_reach_leader
   and confuses the policy). One-line tiebreak in the ranking step.

**SMALL v1.1 LEVERS (1 dim each, add if data asks):**
2. **Fleet target identity.** Fleet cards say *whose* the army is but target is
   only mine/other. Add `f_tgt_leader` (1 bit) so "2nd is attacking the leader,
   stay out" is directly visible instead of inferred from the forecast.

**MEASURE, THEN DECIDE:**
3. **Orbital timing optionality (the biggest leak).** The edge tensor is a
   *launch-NOW* snapshot — it cannot show that waiting K turns shortens a march
   as a planet swings near. To exploit windows the model must internally project
   orbital positions (= the trig we removed) or play myopically. v1 accepts
   myopic re-decision each turn (it's a repeated game — launch when the edge
   dips). **Gate:** if replays show the agent never timing orbital windows, add
   a per-planet `t_closest_approach` (turns until a planet's orbit brings it
   nearest my nearest planet) or `min_edge_travel_over_next_K`. Cheap-ish
   reduction over future positions; don't pay for it until proven needed.
4. **Raw-incoming vs forecast conflict.** `in_leader+in_rest` over-counts when
   rivals collide on one planet (they fight; few survive). The forecast
   (`dip`/`at_horizon`) is the truth. No change — but expect the model to need
   training time to weight the forecast over the raw sums; watch for it
   over-reacting to raw incoming early in training.

**Approximation inherited from 1v1 (accepted):** edge `travel_turns` assumes a
capture-sized fleet, so ETA shifts if the model sends a very different count.
The 1v1 agent was strong despite this; not worth fixing.
