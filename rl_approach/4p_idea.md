# Orbit Wars — 4p Agent Design Proposal (v3)

**Supersedes v2.** This is not a redesign — it is v2 *pruned and corrected* by a long adversarial review. The organizing idea is unchanged (facts in, judgement learned); what changed is that the review caught the design carrying **three** representations of inbound conflict while believing it carried two, and dismantled two feature justifications that didn't survive contact with the engine rules.

The new one-line statement:

> Carry the conflict at each planet at exactly two levels — the **resolved answer** (committed-state trajectory) and the **raw structure** (fleet tokens, made salient at their destination). Add the one fact that is information-theoretically absent (same-owner). Ablation-gate everything that merely *might* be complementary.

---

## 0. What changed since v2 — the verdict table

Every row below is a decision the design conversation actually resolved, with the reason it resolved that way.

| change | verdict | reason |
|---|---|---|
| **same-owner edge channel** (3-way) | **ADD** | `is_other` collapses three rivals to one bit; two distinct rivals both read `is_other=1`. "Same rival" is **unrecoverable** from the tokens at any depth/width — not expensive, *absent*. Not reconstructable from `owner_share` either (two rivals can hold equal share). Least removable piece in the whole design. |
| **fleet-inclusive `owner_share`** | **ADD (with care)** | A rival whose army is in transit reads *weak* because `owner_share(t)` counted only planet garrisons. This is *why* attacks look invisible until they land. Fix the totals to include not-yet-landed fleets — but do it at the right horizon (§2.3) to avoid double-counting. |
| **fleet tokens → destination-anchored** | **ADD (structural)** | A fleet is a committed transfer; making it salient at its target lets a planet absorb its inbound fleets **with source identity intact** (100+80+60 stays three tokens, never collapses to 240). This is the co-fire signal on the critical path. |
| **destination bias** | **ADD** | `destination_idx` is an index into a *permutation-invariant bag* — a dangling pointer with no addressing. The **bias** is what actually creates the fleet→planet relation. Load-bearing. |
| **denser near-term trajectory** {0,1,2,3,4,8,16} | **ADD** | Sharpens defensive timing (a fleet landing at t=3 was invisible between the old slices 2 and 4) without surrendering the t=16 placement horizon. |
| **change-flag** (owner-flip marker) | **REJECT** | It's the `t_change` v2 already cut on principle. Under dense sampling the network recovers every flip by diffing neighbors. Reintroducing it needs an ablation it hasn't earned. |
| **`origin_idx` on fleets** | **REMOVE** | **No recall exists.** If A launches 100 then A falls, the 100 still arrive — A's fragility is irrelevant to the committed fleet. Every "origin matters" scenario is really a *counterfactual about A* (Operator B's job) or *A's depletion* (already on A's t=0 token). Inert. |
| **outgoing context embedding** | **REMOVE** | Incoming and outgoing are **not symmetric**. Incoming solves a real scatter problem (many sources spread across many tokens). Outgoing has no scatter — X's options are its own garrison + one Operator B row the action head already reads. Nothing to gather. |
| **incoming context embedding** | **ABLATION-GATED** | Its only defensible unique value is *layer-0 latency* (it makes the warzone obvious before self-pooling completes ~layer 1–2). Its informational columns are all owned elsewhere (§6). Ships **only if** the 2×2 ablation (§9) shows it owns territory trajectory ∪ tokens don't. |
| dense from-to / transfer / conflict tokens | **REJECT** | Four names for one mistake: committed traffic forced into a planet×planet grid. Source endpoint goes stale at launch; structure is ~99% empty; duplicates objects that are already tokens. |

---

## 1. The representation philosophy — corrected

v2 believed it had a clean two-level hierarchy: **summary + structure**. It actually had **three** levels stacked on the same inbound battle:

```
   committed-state trajectory   →  the RESOLVED answer  (who holds X, how strong, over time)
   incoming context embedding   →  the SUMMARY          (high pressure, N owners, earliest ETA)
   fleet tokens                 →  the RAW structure    (100 from A, 80 from B, 60 from C)
```

The **genuine** complementary pair is the *outer two*:

- **Trajectory = resolved answer.** Owns "what the state will be." Destroys source structure (annihilation resolves to no-change) and force-spent information.
- **Fleet tokens = raw inputs.** Own source identity and the hidden-battle case (un-annihilated fleets stay visible as tokens even when the trajectory shows no net change). Don't own the resolved outcome.

Each of those owns a column the other lacks. The **incoming embedding sits between them** — coarser than the tokens, less decision-relevant than the trajectory. It owns no column outright; it only *arrives earlier*. That is a real but narrow benefit and an **empirical** question.

**The discipline this encodes:** stop assuming every well-reasoned representation is non-redundant. A feature that is "obviously a different abstraction level" is a *hypothesis* until an ablation makes it a result.

---

## 2. The PLANET token — 44 (38 entity + 8 global)

### 2.1 Static facts (8) — unchanged from v2

`x, y, dist_sun, is_orbiting, orb_cos, orb_sin, prod, expiry_norm`

(`expiry_norm` still a placeholder 0 until wired from the comet schedule.)

### 2.2 Trajectory spine (28) — denser near-term

Sample the committed-state projection at **t ∈ {0, 1, 2, 3, 4, 8, 16}** (7 points). Per slice, 4 numbers:

| feature | calc | meaning |
|---|---|---|
| `ships_norm(t)` | `log(1 + s_traj[t,p]) / log(501)` | projected garrison |
| `is_mine(t)` | `o_traj[t,p] == me` | I hold it at t |
| `is_other(t)` | `o_traj[t,p] ∉ {me, −1}` | a rival holds it (both bits 0 ⇒ neutral) |
| `owner_share(t)` | §2.3 | board-wide strength of whoever holds it at t |

`t=0` is the current-state slice — no separate "situation" block. The added `t=3` is the only change from v2's sampling; the change-flag is **not** included.

### 2.3 Fleet-inclusive `owner_share(t)` — the correct definition

The fix is to make strength count force in transit **without double-counting it once it lands.** For each owner and each slice t:

```
owner_total(t) = Σ s_traj[t, p]  over planets p that owner holds at t        (landed force)
               + Σ f_ships        over that owner's fleets with f_arrival > t  (still-airborne force)
owner_share(t) = owner_total(t) / Σ_all owners
```

A fleet that has already landed by slice t is in `s_traj` and must **not** be re-added — hence the `f_arrival > t` gate. This makes a rival massing in transit read strong at t=0 (their fleets are airborne) and avoids inflating later slices.

> **Probe target (§8):** fleet-inclusive `owner_share` now puts a single airborne fleet into its owner's share *and* its own fleet token *and* (post-landing) the destination trajectory. The network must learn not to sum the same ships seen from three angles.

---

## 3. The FLEET token — 19 (11 entity + 8 global), destination-anchored

The feature vector is **v2's, unchanged** — the destination-anchoring is *structural* (it lives in the bias, §5), not new scalar columns, and `origin_idx` is **removed**.

| group | features |
|---|---|
| where / heading (4) | `x, y, cos_h, sin_h` |
| committed outcome (4) | `t_impact, tgt_mine, tgt_other, will_die_sun` |
| whose (3) | `ships_norm, is_mine, owner_share` |

Notes:

- **`origin_idx`: gone.** Justification dismantled in §0. The fleet's origin is not a property of the committed fleet; A's depletion lives on A's own token.
- **`destination` is used structurally, not as a fed scalar.** It defines *which planet the destination bias attaches to* (§5). Do not feed the raw index as a numeric input — in a permutation-invariant bag it is an unaddressable pointer and carries ~nothing on its own.
- **Correctness landmine:** the destination used for the bias must be the projector's **resolved arrival site**, not the naive launch-time straight-line target. A fleet can clip an *orbiting* planet mid-flight and fight *there* (README turn-order step 6). If you anchor the bias to the intended target, it will glue attention to a planet the fleet never reaches. Stamp and use the resolved site.

---

## 4. Operator B — the counterfactual interaction map, 48×48×7

Unchanged from v2's six channels, **plus** the same-owner channel. This remains the hypothetical "if i marched on j" representation and the action menu (mine-rows).

| ch | feature | kind |
|---|---|---|
| R0 | `travel_now` | geometry — orbit-aware ETA launching now |
| R1 | `travel_best` | geometry — best ETA over launch delays τ |
| R2 | `window_open` | geometry — turns until that best window |
| R3 | `sun_blocked` | geometry — route fatal (segment within sun radius) |
| R4 | `capture_margin` | interaction — continuous signed `ships_i − defenders_at_arrival_j`, no threshold baked in |
| R5 | `reinforce_race` | interaction — do I beat j's nearest reinforcement |
| **R7** | **`same_owner`** | **relation — 3-way: both-mine / same-rival / different-owner** |

`same_owner` is seat-invariant (no named id, survives the 4-fold symmetry augmentation), passes the two-sentence test cleanly (two opposite strategists agree on it), and lets attention assemble "this whole bloc is one enemy" from a column the way contestedness already emerges. Start 3-way; only split finer if a probe shows the trunk failing to separate blocs.

Diagonal zeroed; pairs involving inactive/comet planets zeroed (comets non-targetable in v1).

---

## 5. The destination bias — the fleet→planet relation

For fleet F whose resolved destination is planet P:

```
attn(F, P) = (Q_F · K_P)/√d  +  b(e_FP)
```

where the bias `b` is a MLP over a 2-feature edge `e_FP = [t_impact, is_reinforce]`:

- `t_impact` — eta (turns until F lands at P), so the salience is time-aware.
- `is_reinforce` — `f_owner == owner(P)` (reinforcement vs attack), the thickened replacement for v2's `tgt_match`.

This is a **bias, not a graph edge** — the transformer stays free to ignore it; you are only making the converging-fleets relation cheap to discover. Once it fires, planet P's inbound fleets are one hop away and stay **distinct tokens**, so P reads `{100 from A, 80 from B, 60 from C}` as three things — source identity preserved, no summation. This is the structural mechanism that turns "Planet P" into "Conflict(P)" after one layer, with no new token type.

---

## 6. Incoming context embedding — ablation-gated (do not ship on theory)

If kept, it is a learned pooling of **committed inbound** force, concatenated onto the planet representation **before** projection (not a separate token):

```
planet_repr = [ static(9) , trajectory(28) , globals(8) , incoming_ctx(d_in) ]
```

Two non-negotiable constraints if you build it:

1. **Pool with a learned reduction (small attention-pool), never a hand-picked statistic.** Sum loses the source identity you fought to preserve; max privileges the largest. A hand-picked reduction smuggles a §2-style summary-opinion into a feature. The fleet tokens are the insurance that lets the pooled view be lossy.
2. **Incoming only — no outgoing.** Outgoing committed traffic is stale (it has left the planet) and outgoing counterfactual reach is already the Operator B row.

**Where it can only help, and why that's narrow:** its informational columns are all owned elsewhere —

| job | owned by |
|---|---|
| detect "X becoming a warzone" | trajectory (ownership flips over time) |
| resolved outcome | trajectory |
| source structure (100+80+60 vs 230+5+5) | fleet tokens |
| hidden battle (force spent, X "unchanged") | fleet tokens (un-annihilated fleets stay visible) |

The embedding owns *none* outright. Its one edge is **latency**: it makes the warzone legible at layer 0, before self-pooling via the bias completes ~layer 1–2. That is exactly the case worth measuring (a simultaneous-annihilation pressure event the trajectory shows as no-change but that cost a rival 200 ships) — and exactly the case the **fleet tokens also cover, only later**. So the question is purely: *is the early-layer head start worth `d_in` dims?* Answer it with §9, not with prose.

---

## 7. Model architecture — inherited from v2, unchanged by this pass

The feature review did not touch the trunk or heads; they carry forward as-is.

- **Embedding:** planet `(≤48, 45)` and fleet `(≤1024, 19)` → lineared seperately  → `d_model = 256`, plus a type embedding (planet / fleet ). One permutation-invariant stream.
- we arent touching comets right now .
- **Edge bias:** Operator B `48×48×7` → 2-layer MLP → per-head bias added to planet↔planet attention at every layer (Graphormer-style). Plus the fleet→destination bias (§5).
- **Trunk:** `L = 5`, pre-norm, 4× FFN.
- **Action head:** autoregressive joint launches (each launch conditions on those already chosen this turn) + `Beta(α,β)` sizing. Expressive, not prescriptive — the capability to co-fire without a coordination prior. Reads the mine-rows of Operator B directly as the action menu.
- **Value head:** distributional quantile critic (~32 quantiles) over placement return.
- **Reward:** potential-based shaping `φ(s) = w1·my_share + w2·prod_share`, `r_t = γφ(s′) − φ(s)` + terminal placement. Provably non-biasing.
- **Training:** PPO; self-play + heuristic + checkpoint-pool mix; 4-fold symmetry augmentation every batch; opponent-next-launch aux head (train-only, never fed to policy), weight ~0.1–0.3 annealed.

---

## 8. Hidden risks / probe targets

Three things this design created or carries that nobody should treat as free:

1. **Multiple-counting of airborne ships (new this version).** Fleet-inclusive `owner_share` (§2.3) means one in-flight fleet appears in its owner's share, its own token, and the post-landing trajectory simultaneously. Probe: does the value head over-estimate a side that is mostly in transit? If so, the network is summing across angles.
2. **Resolved-arrival-site correctness (§3).** If any fleet's bias is anchored to its intended rather than resolved target, the bias is confidently wrong for fleets that clip orbiting bodies. Add a guard test: assert each fleet's bias-destination equals the projector's resolved collision planet.
3. **The annihilation guard, still open from the earlier debug.** v2's guard test checks "projector introduces no new launches." It does **not** check simultaneous multi-attacker resolution (group-by-owner, top1−top2, exact-tie annihilation, order-independence). This path never executes in 1v1, so 1v1-correctness proves nothing here. Add the three-case guard (equal rivals cancel; unequal net to the difference then fight garrison; shuffle fleet order → identical state) and match the engine's combat function exactly for 3-way arrivals (the README only specifies top-2).

---

## 9. Build & proof order — with ablation gates

The meta-lesson governs the order: ship the cheap, isolated, information-theoretically-justified pieces first; gate the speculative one on evidence.

1. **Cheap + certain, no shape change to the trunk.**
   - Fleet-inclusive `owner_share` (§2.3) — verify no double-count via a unit test on a state with one airborne fleet across the t-slices.
   - `same_owner` 7th channel (§4).
   - Denser trajectory sampling {0,1,2,3,4,8,16}.
   - Verify value loss still descends on 4p self-play; parity smoke (shapes `(48,45)`, `(1024,19)`, no NaN, masks fire).

2. **The top lever — destination-anchored fleets.**
   - Fleet→destination bias (§5) on the **resolved** arrival site.
   - **Validate against the losing logs specifically:** does the 11–16-planet late-game freeze lift, and does the agent ever co-fire (multiple sources, one target, one window)? This is the behavior the whole structure exists to enable.

3. **The gated piece — incoming embedding.**
   - Run the **2×2 ablation**: {trajectory sampling: sparse vs dense} × {incoming embedding: off vs on}, with fleet tokens + destination bias **always on**.
   - Ship the embedding **only** if `tokens+bias+embedding` beats `tokens+bias` by more than noise on placement *and* on a targeted simultaneous-annihilation probe. If `tokens+bias` matches, the embedding is dead weight — cut it.

4. **Instrument before scaling.** Feature-ablation harness (zero a channel, measure placement delta) + behavioural probes: co-fire rate, orbital-timing launches (does it ever wait for `window_open`?), bloc-recognition (does `same_owner` change focus-fire targeting?).

### Pre-registered v3 gate
4p games run clean · placement beats random + scripted · entropy > ~1 · seat spread balanced across quadrants · **late-game freeze measurably reduced vs v2 baseline on the losing-log replays.**

---

## Appendix — dimension lock (for `features_4p.py` / `model.py`)

```
PLANET token : 37 entity + 8 global = 45
   static (9)      : x, y, dist_sun, is_orbiting, orb_cos, orb_sin, prod,
                     is_comet, expiry_norm
   trajectory (28) : {ships_norm, is_mine, is_other, owner_share}
                     × t ∈ {0,1,2,3,4,8,16}        # +t=3 vs v2; owner_share now fleet-inclusive
   [optional]      : + incoming_ctx(d_in)  IFF §9 step 3 ablation earns it

FLEET token  : 11 entity + 8 global = 19            # identical to v2; origin_idx REMOVED
   where (4)  : x, y, cos_h, sin_h
   outcome(4) : t_impact, tgt_mine, tgt_other, will_die_sun
   whose (3)  : ships_norm, is_mine, owner_share
   (destination used structurally for the bias, NOT a fed scalar)

GLOBALS      : 8   (unchanged)

OPERATOR B   : 48 × 48 × 7
   geometry    : travel_now, travel_best, window_open, sun_blocked
   interaction : capture_margin, reinforce_race
   relation    : same_owner (3-way)                # NEW

BIASES
   planet↔planet : OperatorB(7) → MLP → per-head, every layer
   fleet→dest    : [t_impact, is_reinforce] → MLP → bias on resolved-arrival edge   # NEW

REMOVED vs v2 : origin_idx, outgoing context embedding, change-flag, from-to matrix
GATED         : incoming context embedding (ship only on §9 ablation evidence)

Trunk        : L=5, pre-norm, 4× FFN, per-head edge bias every layer   (inherited)
Action head  : autoregressive joint launches + Beta sizing             (inherited)
Value head   : distributional quantile (placement)                     (inherited)
```

**The two-sentence test for any future feature, unchanged:** would two experts running opposite strategies agree on this number? If yes, it's a fact — precompute it. If it already encodes what to do, the network must earn it from reward. **New corollary from this pass:** and if it's a fact that's already represented elsewhere, *prove it's non-redundant with an ablation before you carry it.*