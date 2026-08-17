# Run-2 Phase-3 on Kaggle (continue Phase-2)

Same training package as Phase-2; session-1 resume and output names change.

**Phase-2 end state (local, verified):** update **2263**, **842,045,440** env steps,
entropy ~1.25, `ent_target` **1.8**, pool size 20.

## 0. Build the code dataset (once)

The Phase-3 zip is **byte-identical to `orbit-wars-code-phase2.zip`** for every file,
**plus** one extra checkpoint:

| File | Role |
|------|------|
| `ckpt_002263.pkl` | Phase-2 final — session-1 `--resume` **and** pool seed |
| `ckpt_000880.pkl` | Run-1 champion — `--seed-pool` |
| `ckpt_000890.pkl` | Run-2 Phase-1 — `--seed-pool` |

Also overlays local `train.py` (supports multiple `--seed-pool` paths).

From `rl_approach/`:

```bash
python build_phase3_dataset.py
```

Upload `orbit-wars-code-phase3.zip` to Kaggle → **Datasets → New Dataset**
(name: `orbit-wars-code-phase3`).

## 1. Offline kit (unchanged)

Use `01_build_offline_kit.ipynb` exactly as in `INSTRUCTIONS.md` if you do not
already have a committed offline-kit output attached.

## 2. Train Phase-3 (INTERNET OFF, GPU)

1. **Import** `05_train_phase3.ipynb`.
2. **Add Data:**
   - offline kit (notebook 1 output)
   - `orbit-wars-code-phase3` dataset
   - **Sessions 2+:** previous Phase-3 notebook output (`ckpt_phase3.pkl`)
3. Sidebar: **Internet OFF**, **Accelerator GPU**.
4. **Run All**.

Session 1 resumes `ckpt_002263.pkl`. Every session re-injects all three pool
opponents:

```
--seed-pool ckpt_000880.pkl ckpt_000890.pkl ckpt_002263.pkl
```

Outputs: `ckpt_phase3.pkl` + `metrics_phase3.jsonl` in `/kaggle/working`.

## 3. Steps budget (same as Phase-2)

`B=2048`, `T=128` → **262,144** steps/update → **~360M** steps/session (**1373** updates).

Session 1: `2263 + 1373 = 3636` (computed in notebook).

## 4. Hyperparams (Phase-2 + Option B entropy anneal)

| Flag | Value |
|------|-------|
| `--ent-target` | **1.8** (start value) |
| `--ent-anneal-to` | **1.3** (floor — Option B late anneal) |
| `--ent-anneal-warm` | **0** (ramp begins at step 0, no hold) |
| `--ent-anneal-end` | **400e6** (cosine 1.8→1.3 reached by 400M steps) |
| `--ent-eta` | 0.03 |
| `--scripted-frac` | **0.1** (down from 0.2 → more self-play + pool) |
| `--pool-frac` | 0.5 |
| `--B` / `--T` | 2048 / 128 |
| `--eval-every` | 20 |
| `--ckpt-every` | 20 |
| `--ckpt-keep` | 5 |
| `--seed-pool` | `ckpt_000880.pkl ckpt_000890.pkl ckpt_002263.pkl` |

**Option B entropy schedule (this final phase):** the entropy *target*
cosine-anneals **1.8 → 1.3** over the first **400M** steps (measured **from the
resume point**, not absolute env_steps). A 9 h session is ~360M steps, so it
ends ~**1.31**, just shy of the 1.3 floor. 1.3 is *above* Phase-2's achieved
~1.25, so this only relaxes exploration pressure slightly — far from the
0.15–0.18 zone that collapsed run-2's defense.

**Opponent mix:** `--scripted-frac 0.1` + `--pool-frac 0.5` →
~**45% mirror / 45% pool / 10% scripted** (was 40/40/20): more self-play **and**
more previous-checkpoint sparring. The remaining 10% scripted predators keep
defensive pressure on — don't drop them to 0.

⚠️ **Single-session design.** The anneal anchor = `env_steps` at resume, so it
restarts on every resume. Intended for **one ~360M-step (9 h) session** that
ends this phase. If you run a session 2, the hold-at-1.8 restarts; re-tune
`--ent-anneal-warm/-end` (or drop the flags) before doing so. Pick the strongest
checkpoint from the `--ckpt-keep 5` rolling history via `phase3_gate.py`.

## 5. Before the 9 h cap

**Save Version → Save & Run All (Commit).** Copy artifacts to
`run_2_outputs/run2_phase_3_outputs/` locally when done.

## 6. Gate (optional)

```bash
python phase3_gate.py
```

## Checkpoints — do not confuse

| File | Role |
|------|------|
| `ckpt_002263.pkl` | Session-1 `--resume` + pool seed |
| `ckpt_000890.pkl` | Pool seed only (run-2 Phase-1) |
| `ckpt_000880.pkl` | Pool seed only (run-1 champion) |
| `ckpt_phase3.pkl` | Session 2+ `--resume` |

Local source for `ckpt_002263.pkl`: `run_2_outputs/run2_phase_2_outputs/ckpt_phase2.pkl`.
