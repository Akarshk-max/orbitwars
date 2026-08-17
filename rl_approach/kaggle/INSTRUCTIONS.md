# Running the JAX sim on Kaggle — offline GPU

Kaggle GPU notebooks (especially competition ones) run with **no internet**, so
you can't `pip install` there. The fix: one notebook with internet downloads the
JAX wheels + bakes the maps and saves them as a dataset; the offline GPU notebook
attaches that dataset and installs from it. **Wheels must be downloaded on Kaggle
(Linux), not your Windows PC** — Windows wheels won't run on Kaggle.

**You do NOT need GPU + internet at the same time.** The downloader runs on a
plain **CPU** notebook with internet ON. Wheels are selected by OS + CPU arch +
Python version (identical across Kaggle's CPU and GPU images), never by GPU
presence — the CUDA wheels download fine on CPU and are only *used* by the GPU at
runtime in notebook 2.

## One-time: upload your code
1. Zip the `rl_approach/` folder (the `.py` files: `sim_jax.py`, `jax_bench.py`,
   `map_bank.py`, etc.).
2. Kaggle → **Datasets → New Dataset** → upload the zip. Name it e.g.
   `orbit-wars-code`. (You'll re-version this whenever you change the code.)

## Step 1 — Build the offline kit (INTERNET ON)
1. Kaggle → **Create → Notebook** → **File → Import Notebook** →
   `01_build_offline_kit.ipynb`.
2. Right sidebar:
   - **Internet: ON**
   - **Accelerator: None (CPU)** — GPU is NOT needed for downloading.
   - **Add Data**: your `orbit-wars-code` dataset (needed to bake the maps).
3. **Run All.** It downloads `jax[cuda12]` wheels (a few GB) and bakes
   `map_bank.npz` into `/kaggle/working/offline_kit/`.
4. **Save Version → Save & Run All (Commit).** Wait for it to finish.
   The committed output now holds the kit.

## Step 2 — Train / benchmark (INTERNET OFF, GPU)
1. **Import Notebook** → `02_train_offline.ipynb`.
2. Right sidebar:
   - **Internet: OFF**
   - **Accelerator: GPU**
   - **Add Data**:
     - **Your Work** → select notebook 1 (its output = the kit), **OR** the
       dataset you made from its output.
     - **Datasets** → your `orbit-wars-code` dataset.
3. **Run All.** It:
   - finds the wheels + `map_bank.npz` under `/kaggle/input/`,
   - `pip install --no-index` JAX from the local wheels (offline),
   - confirms JAX sees the GPU,
   - runs `jax_bench.py --B 8192 --T 256` → prints the real GPU SPS.

## What to look for
- `devices:` line should show a **cuda** device, not cpu.
- `env-steps/sec` is the number that matters. On GPU this should be far above the
  ~3.3k we saw on the laptop CPU.

## (Optional) Validate sim == engine on Kaggle
Confirms our JAX sim is an exact copy of Kaggle's engine, on Kaggle itself.
1. **Import Notebook** → `03_validate.ipynb`.
2. Right sidebar: **Accelerator = None (CPU)**, **Internet = ON** (no GPU/wheels
   needed — `kaggle_environments` + `jax` are already in the image).
3. **Add Data**: your `orbit-wars-code` dataset.
4. **Run All.** Look for `VERDICT: EXACT MATCH (float64)` and worst error ~`1e-14`.
   Runs 40 full games (a few minutes). Use `validate.py 100` for more.

## Notes / gotchas
- If `pip download` is slow/huge: Kaggle base images sometimes already include a
  GPU JAX. You can test by skipping the install cell and just `import jax`. But
  bundling wheels is the safe, version-controlled path.
- To pin a JAX version, edit `JAX_SPEC` in notebook 1 (e.g. `jax[cuda12]==0.4.38`).
  Notebook 2 then installs exactly the wheels present in the kit — deterministic.
- `MAX_P` in the map-baking cell (notebook 1) must equal `sim_jax.MAX_P` (48).
- Long training runs: Kaggle GPU sessions are time-limited (~9–12 h). For multi-
  day self-play, checkpoint weights to `/kaggle/working` and resume in a new
  session.

## Step 3 — PPO training across 9-hour sessions (INTERNET OFF, GPU)
Same setup as Step 2 (offline kit + code dataset attached, Internet OFF, GPU on).
In the notebook cell, after the offline pip install:

    %cd /kaggle/working
    !cp /kaggle/input/orbit-wars-code/*.py .
    !cp /kaggle/input/<kit>/offline_kit/map_bank.npz .
    # RUN 2 (seat randomization + entropy target controller + predators).
    # ckpt_000880.pkl (run-1 champion) must be in the code dataset or an
    # attached output so --seed-pool can find it.
    # session 1:
    !python train.py --B 3072 --T 128 --updates 999999 \
        --ckpt /kaggle/working/ckpt.pkl --metrics /kaggle/working/metrics.jsonl \
        --seed-pool /kaggle/input/orbit-wars-code/ckpt_000880.pkl --seed 1
    # sessions 2+: add  --resume /kaggle/working/ckpt.pkl  (from the attached
    # previous-session output, copied into /kaggle/working first)

Session chaining:
1. Let the session run; train.py checkpoints every --ckpt-every updates
   (atomic write, survives a killed kernel). "Save Version" before the 9h cap
   (or let Save & Run All commit at ~8.5h by capping --updates).
2. The committed output (ckpt.pkl + metrics.jsonl) becomes an input dataset
   for the next session: Add Data -> Your Work -> previous notebook output.
3. Next session: cp the previous ckpt.pkl into /kaggle/working, run with
   --resume. The global env-step counter drives the entropy schedule, so
   schedules continue seamlessly; the opponent pool rides in the checkpoint.

What to watch in metrics.jsonl / the per-update print (RUN 2):
  invalid MUST stay 0; fleets_max near 1024 means MAX_F pressure;
  ev (explained_variance) should climb toward ~0.8+;
  eval_vs_random AND eval_vs_random_s1 should hit ~1.0 early and STAY CLOSE
  TO EACH OTHER (seat randomization working — run 1's gap was 85/15);
  eval_vs_rush / eval_vs_rush_s1 are the real progress meters now: they
  start at 0.00 and should climb toward 1.0 — they do NOT saturate early;
  ent should track ent_target (flat 1.0 for the first 40M steps, cosine to
  0.15 by 240M); ec is the controller's price, clipped to [1e-4, 0.05];
  opp column cycles self/rush/turtle/floor_rush (predators ~20% of updates);
  win vs self-play opponents hovers near 0.5 BY DESIGN (scripted-predator
  updates may run higher once the agent learns to beat the predators).

Memory note: --B 2048 --T 128 stores rollout states ~9 GB + transients on the
GPU; on a 16 GB card use --B 1024 --T 64. On large (80-96 GB) accelerators
--B 4096 --T 128 is comfortable; raise until the first OOM, then back off.
