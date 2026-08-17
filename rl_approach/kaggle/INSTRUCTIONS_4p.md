# Running the 4v4 agent training on Kaggle GPU

Same offline pattern as the 2p run (`INSTRUCTIONS.md`): a CPU+internet notebook
bakes the **offline kit** (JAX CUDA wheels), and an offline GPU notebook installs
from it and trains. Only the code files, the map banks, and the launch command
differ. **This first run is the destination-bias-OFF baseline** (v3.1 §9 step 2);
the dest-bias ON arm is the next code change.

## 0. Files the code dataset must contain
Re-version your `orbit-wars-code` dataset to include (all in `rl_approach/`):

```
sim_jax.py  features.py  features_4p.py  model_4p.py  train_4p.py  actions.py
train.py            # train_4p imports scripted_actions from it (4p-safe predators)
map_bank.py  build_bank_4p.py  gate_4p.py
# prebuilt + engine-validated banks (already made locally — just upload them):
map_bank_4p.npz       # 2048 training maps (~69 MB)
map_bank_4p_eval.npz  # 256 disjoint eval maps (~8.6 MB)
```
(If you'd rather bake the banks on Kaggle instead of uploading: run
`python build_bank_4p.py --n 2048 --seed0 300000 --out map_bank_4p.npz` and
`python build_bank_4p.py --n 256 --seed0 900000 --out map_bank_4p_eval.npz`
in a CPU+internet notebook — they engine-spot-check themselves.)

## 1. Offline kit (INTERNET ON, CPU) — unchanged
Use the existing `01_build_offline_kit.ipynb` exactly as in `INSTRUCTIONS.md`. The
**JAX CUDA wheels are identical** for 2p/4p — no change. You do NOT need the 2p
`map_bank.npz` for this run, only the wheels (the 4p banks come from the code
dataset above). Save & Run All (Commit).

## 2. Train (INTERNET OFF, GPU)
Import `02_train_offline.ipynb` (or `04_train_phase2.ipynb`), attach the offline
kit + the `orbit-wars-code` dataset, **Internet OFF, Accelerator GPU**. After the
offline `pip install --no-index` cell, replace the run cell with:

```python
%cd /kaggle/working
!cp /kaggle/input/orbit-wars-code/*.py .
!cp /kaggle/input/orbit-wars-code/map_bank_4p*.npz .

# v3.1 baseline (dest-bias OFF): 4-seat self-play + 25% scripted-predator updates
!python train_4p.py --B 1024 --T 96 --updates 999999 \
    --scripted-frac 0.25 --ent-target 1.3 \
    --bank map_bank_4p.npz --eval-bank map_bank_4p_eval.npz \
    --ckpt /kaggle/working/ckpt_4p.pkl \
    --metrics /kaggle/working/metrics_4p.jsonl --seed 1
```

- Sessions 2+: add `--resume /kaggle/working/ckpt_4p.pkl` (copy the previous
  session's committed `ckpt_4p.pkl` into `/kaggle/working` first). Checkpoints are
  atomic and survive a killed kernel; the entropy schedule rides the global
  env-step counter.

### Why B/T are smaller than the 2p run
The 4p model is **much** bigger than the 2p one (D=256, L=5, ~4.17M params vs the
2p D=64/L=3) and each rollout step runs the policy at **all 4 seats** (≈4× the 2p
per-step compute). Start at `--B 1024 --T 96`; if it OOMs, drop to
`--B 512 --T 64`; on an 80–96 GB accelerator try `--B 2048 --T 128`. Raise until
the first OOM, then back off one notch.

## 3. What to watch in metrics_4p.jsonl / the per-update print
- `invalid` **MUST stay 0** (4-owner source masking; a nonzero means a bug).
- `ev` (explained_var of the quantile critic) should climb toward ~0.8+.
- `ent` should track `--ent-target 1.3`; `ec` is the controller price, clipped.
- `1st/seat [a b c d]` + `spread` — the four seats' first-place rates must stay
  **balanced** (small spread). A persistent skew = a seat/quadrant bug.
- `reward` (mean shaped reward) drifts up as it stops dying early.
- `opp` cycles `selfplay` / a predator name (predators ~25% of updates).
- `fleets_max` near 1024 = MAX_F pressure (rare at 4p; watch it).

## 4. After a session — gate it
Attach the run output, then on CPU (or GPU):
```python
!python gate_4p.py --ckpt /kaggle/working/ckpt_4p.pkl --bank map_bank_4p_eval.npz
```
Pre-registered v1 gate (PASS = a learning signal, not a champion):
clean (no NaN) · placement **> 0** vs random AND floor · entropy **> 1** ·
seat 1st-rate spread **< 0.10**. It also prints the **co-fire** and
**orbital-window** behavioural probes — those are the baseline numbers the
dest-bias ON arm has to beat.

## 5. Next code change (the dest-bias ON arm)
Once the baseline trains and gates, the fleet→resolved-destination bias
(DESIGN_4p_v3.1 §5) goes into `model_4p.py` behind a flag; rerun with it ON and
compare co-fire / late-game-freeze against this baseline. That A/B is the
highest-value experiment in the design.