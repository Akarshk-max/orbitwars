# 4v4 v4 — Handoff (Jun 18 2026)

Status: **from-scratch feature/model redesign DONE, smoke-validated, zipped, GPU-launch-ready.**
No real training run has happened yet — CPU here is compile-bound. The zip is ready
to upload to Kaggle. Full plan: `~/.claude/plans/inherited-tinkering-graham.md`.

## What changed (v4 supersedes v3.1)

Axiom unchanged: **physics yes, strategy no** — features carry facts, the net judges.
Three v3.1 problems fixed:

1. **Globals were broadcast onto every token** + ego-centric (an enemy fleet carried
   "my_rank"). → ONE separate **global/CLS token** (model builds it from
   `global_features`, kept 7-dim, order load-bearing for `train_4p.phi_a` cols [1]/[2]);
   per-entity **owner_rank / owner_share / is-leader-owned** replace the broadcast
   (rank-not-name).
2. **Fleet token threw away its `f_from`/`f_target` pointers.** → NEW **fleet↔planet
   bias (Operator C)**: per *selected* fleet, two anchored edges — rich **target** edge
   at `f_target` + light **source** edge at `f_from` (counterattack pointer), **both
   attention directions**. 8 ch: `is_tgt, is_src, eta(target-only), ship_size,
   src↔tgt dist, relation×3 (fleet_mine/target_mine/reinforce)`. **NO capture-margin**
   — the landing outcome is already in the target planet's garrison trajectory.
3. **`travel_now` 2-pass didn't converge near orbital speed.** → 5-pass fixed point
   **+ a residual channel** that reports its own convergence (planet edge 7→8 ch).

**Locked dims:** PLANET **37** (7 static + 28 traj + 2 owner), FLEET **10** (thin:
raw x/y/cos/sin kept + ship_size@col4 + t_imp + owner_share/rank + is-mine + will-die),
GLOBAL token **7**, planet-edge **8**, fleet-edge **8**. Model still **4.17M** params.

## Files changed
- `features_4p.py` — full rewrite. `extract`/`extract_pe` now return **6** (`+gfeat`);
  new `_player_rank`, `fleet_edge_one`/`fleet_edge_sel`.
- `model_4p.py` — `N_TYPE=3` + `proj_g`; fleet-edge MLP `fe_w1`/`fe_w2` scattered into
  **both** fleet↔planet bias blocks; global token in value pool. New `apply` /
  `batched_apply` signature `(…, edge, gfeat, fedge)`.
- `train_4p.py` — `select_fleet_tokens` ranks by **col 4** (ship_size) + returns `idx`;
  `policy_logits` builds `fedge = F.fleet_edge_sel(state_b, me, fidx)` and passes
  `gfeat, fedge` to the model. (Single chokepoint; rollout/loss/vlast all route through it.)
- `gate_4p.py` — 6-tuple `extract_pe` unpack fix.
- Smokes updated: `features_4p_smoke.py` (+fleet-edge anchor probe), `model_4p_smoke.py`.

## Validation (all PASS, CPU)
- `python features_4p_smoke.py` — shapes 37/10/8, committed-state guard, 3-way combat,
  owner_share no-double-count, **fleet-edge anchored at target+source, zero w/ no fleets**.
- `python model_4p_smoke.py` — forward shapes, masks (comets+self NEG, HOLD valid), 4.17M.
- `python train_4p.py --B 8 --T 8 --updates 2 --n-mb 2 --eval-every 0 --ckpt-every 0
  --scripted-frac 0.5 --bank map_bank_4p_smoke.npz --eval-bank map_bank_4p_smoke.npz`
  → exit 0, **invalid 0**, ent 5.61→5.39, EV −0.26→0.30, no NaN, self-play + predator
  graphs both clean.

## The zip
**`orbit-wars-code-4p-v4.zip`** (12 MB) in `rl_approach/`. Flat-root contents:
`sim_jax features features_4p model model_4p train train_4p actions map_bank
build_bank_4p gate_4p` + `map_bank_4p.npz` (69 MB) + `map_bank_4p_eval.npz` (8.6 MB).
(`model.py` + `features.py` included — both real deps the old bundle was missing.)

## Run it on Kaggle
1. **Upload** `orbit-wars-code-4p-v4.zip` as a dataset (re-version `orbit-wars-code`).
   Kaggle auto-unzips → files land flat in `/kaggle/input/<name>/`.
2. **Offline kit** (one-time, INTERNET ON, CPU): reuse the existing
   `orbit-wars-offline-kit` (JAX CUDA wheels unchanged), or rebuild via
   `01_build_offline_kit.ipynb`.
3. **Train** (INTERNET OFF, GPU): attach offline kit + code dataset. After the offline
   `pip install --no-index` cell:
   ```python
   %cd /kaggle/working
   !cp /kaggle/input/orbit-wars-code/*.py .
   !cp /kaggle/input/orbit-wars-code/map_bank_4p*.npz .
   !python train_4p.py --B 1024 --T 96 --updates 999999 \
       --scripted-frac 0.25 --ent-target 1.3 \
       --bank map_bank_4p.npz --eval-bank map_bank_4p_eval.npz \
       --ckpt /kaggle/working/ckpt_4p.pkl \
       --metrics /kaggle/working/metrics_4p.jsonl --seed 1
   ```
   - Sessions 2+: copy prior `ckpt_4p.pkl` into `/kaggle/working`, add
     `--resume /kaggle/working/ckpt_4p.pkl`.
   - Sizing: start `--B 1024 --T 96`; 80–96 GB → `--B 2048 --T 128`; OOM → `--B 512 --T 64`.
4. **Watch:** `invalid` must stay **0**; `ev` → ~0.8+; `ent` tracks 1.3; seat `spread` small.
5. **Gate:** `!python gate_4p.py --ckpt /kaggle/working/ckpt_4p.pkl --bank map_bank_4p_eval.npz`
   PASS = clean · placement > 0 vs random & floor · entropy > 1 · seat spread < 0.10.

## Next / open
- First GPU run is the real test (entropy escape, defense, ProducerLite gate).
- **4p numpy inference port** (for submission, not training) must replicate the v4
  changes: col-4 fleet selection + `fleet_edge_sel`. Doesn't exist yet = future work.
- Stale: `kaggle/INSTRUCTIONS_4p.md` still says "v3.1 / dest-bias ON next" — superseded
  by this doc; the run command there is still valid.
