"""Generate the two Kaggle notebooks as valid .ipynb JSON.

Run once locally: `python _gen_notebooks.py`
Produces 01_build_offline_kit.ipynb and 02_train_offline.ipynb in this folder.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": _src(lines)}


def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": _src(lines)}


def _src(lines):
    # join with newlines; nbformat wants a list of strings each ending in \n
    text = "\n".join(lines)
    out = text.split("\n")
    return [l + "\n" for l in out[:-1]] + [out[-1]]


def notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ===================== Notebook 1: build the offline kit =====================
nb1 = notebook([
    md("# Orbit Wars — Build Offline Kit  (INTERNET: ON)",
       "",
       "Run this **once**, with **Internet = ON** and **Accelerator = None (CPU)**.",
       "**Add Data: your rl_approach code dataset** (needed to bake the maps).",
       "",
       "**No GPU needed here.** Python wheels are picked by OS + CPU arch + Python",
       "version, never by GPU presence — and those are identical across Kaggle's",
       "CPU and GPU notebooks. The CUDA wheels download fine on CPU; the GPU only",
       "matters at runtime in the training notebook. So you never need GPU +",
       "internet at the same time.",
       "",
       "It does two things and writes them to `/kaggle/working/offline_kit/`:",
       "1. **Downloads the GPU JAX wheels** (`jax[cuda12]` + all CUDA deps).",
       "2. **Bakes a bank of real maps** (`map_bank.npz`) using the engine that",
       "   ships with Kaggle (`kaggle_environments`).",
       "",
       "Then **Save Version (Save & Run All)**. The saved output becomes a",
       "dataset you attach to the offline training notebook."),

    code("import sys, platform, os",
         "print('python :', sys.version.split()[0])",
         "print('platform:', platform.platform())",
         "os.makedirs('/kaggle/working/offline_kit/wheels', exist_ok=True)",
         "print('kit dir  : /kaggle/working/offline_kit')"),

    md("## 1. Download the GPU JAX wheels (on CPU — that's fine)",
       "`pip download` pulls the wheel + every dependency (jaxlib, the CUDA12",
       "plugin, and the nvidia-* CUDA libraries) based on platform/python tags,",
       "not on GPU presence. A few GB — that's expected."),

    code("# Pin a version for reproducibility, or leave as 'jax[cuda12]' for latest.",
         "JAX_SPEC = 'jax[cuda12]'   # e.g. 'jax[cuda12]==0.4.38' to pin",
         "!pip download {JAX_SPEC} -d /kaggle/working/offline_kit/wheels",
         "print('\\n--- wheels downloaded ---')",
         "!ls /kaggle/working/offline_kit/wheels | wc -l",
         "!du -sh /kaggle/working/offline_kit/wheels"),

    md("## 2. Bake a bank of real maps + comet schedules",
       "Uses `map_bank.build_bank` from your rl_approach code (so maps AND the",
       "seed-derived comet schedule are baked exactly as the engine produces",
       "them). **Attach your rl_approach code dataset to this notebook too.**"),

    code("import glob, os, sys",
         "mb = glob.glob('/kaggle/input/**/map_bank.py', recursive=True)",
         "assert mb, 'attach your rl_approach code dataset to THIS notebook'",
         "sys.path.insert(0, os.path.dirname(mb[0]))",
         "from map_bank import build_bank",
         "N_MAPS = 4096",
         "path, bank = build_bank(N_MAPS, num_agents=2,",
         "                        out_path='/kaggle/working/offline_kit/map_bank.npz')",
         "print('baked', N_MAPS, 'maps (+comet schedule) -> map_bank.npz')",
         "print('fields:', list(bank.keys()))",
         "print('avg planets/map:', round(float(bank['p_active'].sum(1).mean()), 1))"),

    md("## 3. Done",
       "Output is in `/kaggle/working/offline_kit/`. **Save Version (Save & Run",
       "All).** Then in the training notebook, **Add Data → Your Work → this",
       "notebook's output** (or create a dataset from it)."),

    code("!ls -R /kaggle/working/offline_kit | head -20"),
])


# ===================== Notebook 2: offline training/bench =====================
nb2 = notebook([
    md("# Orbit Wars — Offline Train / Benchmark  (INTERNET: OFF)",
       "",
       "**Setup before running:**",
       "- **Internet = OFF**, **Accelerator = GPU**.",
       "- **Add Data**: attach (1) the **offline-kit** output from notebook 1,",
       "  and (2) your **rl_approach code** dataset (the .py files).",
       "",
       "This installs JAX from the bundled wheels (no internet), then runs the",
       "vectorized sim benchmark on the GPU."),

    code("import glob, os, shutil",
         "# Locate the bundled wheels + maps anywhere under /kaggle/input",
         "wheels = glob.glob('/kaggle/input/**/offline_kit/wheels', recursive=True)",
         "npz    = glob.glob('/kaggle/input/**/map_bank.npz', recursive=True)",
         "assert wheels, 'offline_kit/wheels not found — attach notebook 1 output'",
         "assert npz,    'map_bank.npz not found — attach notebook 1 output'",
         "WHEELS, NPZ = wheels[0], npz[0]",
         "print('wheels:', WHEELS)",
         "print('maps  :', NPZ)"),

    md("## 1. Install JAX from local wheels (offline)"),

    code("!pip install --no-index --find-links={WHEELS} 'jax[cuda12]'"),

    code("import jax",
         "print('jax', jax.__version__, '| backend', jax.default_backend())",
         "print('devices:', jax.devices())   # should list a cuda device"),

    md("## 2. Stage code + maps into the working dir",
       "`jax_bench.py` expects `map_bank.npz` and `sim_jax.py` in the cwd."),

    code("# find the rl_approach code (sim_jax.py) among attached datasets",
         "import glob, shutil",
         "simjax = glob.glob('/kaggle/input/**/sim_jax.py', recursive=True)",
         "assert simjax, 'sim_jax.py not found — attach your rl_approach code dataset'",
         "codedir = os.path.dirname(simjax[0])",
         "for f in glob.glob(os.path.join(codedir, '*.py')):",
         "    shutil.copy(f, '/kaggle/working/')",
         "shutil.copy(NPZ, '/kaggle/working/map_bank.npz')",
         "os.chdir('/kaggle/working')",
         "print('staged:', sorted(os.listdir('.')))"),

    md("## 3. Benchmark on GPU",
       "Crank `--B` (parallel games) up high — the GPU loves wide batches."),

    code("!python jax_bench.py --B 8192 --T 256"),

    md("## 4. (optional) sanity-check correctness on GPU",
       "`kaggle_environments` ships in the Kaggle image, so the parity test runs",
       "offline too. It uses float64 — fine for a one-off check."),

    code("# !python jax_parity_test.py    # uncomment to verify JAX == engine on Kaggle"),
])


# ===================== Notebook 3: validate sim == engine =====================
nb3 = notebook([
    md("# Orbit Wars — Validate JAX sim == Kaggle engine",
       "",
       "Confirms our fast sim is an EXACT copy of Kaggle's real engine,",
       "frame-by-frame, across many full games with a nasty random policy.",
       "",
       "**Settings (easiest):** Accelerator = **None (CPU)**, Internet = **ON**.",
       "(No GPU, no wheels needed — `kaggle_environments` + `jax` are already in",
       "the Kaggle image. Internet ON just removes any 'is it pre-installed?'",
       "doubt; OFF also works since both ship in the image.)",
       "",
       "**Add Data:** your **rl_approach code** dataset."),

    code("import glob, os, shutil",
         "vp = glob.glob('/kaggle/input/**/validate.py', recursive=True)",
         "assert vp, 'attach your rl_approach code dataset to this notebook'",
         "codedir = os.path.dirname(vp[0])",
         "for f in glob.glob(os.path.join(codedir, '*.py')):",
         "    shutil.copy(f, '/kaggle/working/')",
         "os.chdir('/kaggle/working')",
         "print('staged:', sorted(os.listdir('.')))"),

    code("import kaggle_environments, jax",
         "print('kaggle_environments present | jax', jax.__version__,",
         "      '| backend', jax.default_backend())"),

    md("## Run the full check",
       "Drives the REAL engine vs our JAX sim for 40 games (a few minutes on CPU).",
       "**Look for:** `VERDICT: EXACT MATCH (float64)` and worst error near `1e-14`."),

    code("!python validate.py 40"),
])

with open(os.path.join(HERE, "01_build_offline_kit.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb1, f, indent=1)
with open(os.path.join(HERE, "02_train_offline.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb2, f, indent=1)
with open(os.path.join(HERE, "03_validate.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb3, f, indent=1)
print("wrote 01_build_offline_kit.ipynb, 02_train_offline.ipynb, 03_validate.ipynb")
