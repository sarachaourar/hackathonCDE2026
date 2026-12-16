#!/usr/bin/env python3
"""Builds notebooks/colab_train.ipynb (hand-off notebook)."""
import json

MD, CODE = "markdown", "code"
cells = []


def md(src):
    cells.append({"cell_type": MD, "metadata": {}, "source": src})


def code(src):
    cells.append({"cell_type": CODE, "metadata": {}, "execution_count": None, "outputs": [], "source": src})


md("""# Siamese KPConv — training & evaluation hand-off notebook (Colab)

This notebook retrains the group's plain-PyTorch Siamese KPConv (ISPRS P&RS 2023) on
Urb3DCD-V2 and scores it on the test tiles. Everything underneath is the repository code
on branch `vibe/groupa-siamese-kpconv`; this notebook only wires paths and budgets.

**The one thing you must edit:** the `DATASET` path in the "Configure" cell — point it at
your copy of the Urb3DCD-V2 `1-Lidar05` folder (the one that contains `Train`, `Val`,
`Test`). The cell verifies the paths before anything runs, and can search your Drive for
the data if the path is wrong.

**How to use:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all.
Budget parameters (epochs, seed, cylinders per epoch) are arguments, per the hackathon
brief; report them next to every score.

What happens, in order:
1. Setup (code, dependencies, GPU, Drive)
2. Configure — **edit `DATASET` here** — path verification + config writing
3. Speed check — 1 epoch, to measure how long an epoch takes on your GPU
4. Training — the real run (resumes automatically after a disconnect)
5. Evaluation — scores `best_miou_ch.pt` on the Test tiles, both at 1 m and full resolution""")

code("""# 1. Setup: code, dependencies, GPU, Drive
import os, subprocess
if not os.path.exists("hackathonCDE2026"):
    subprocess.run("git clone -q https://github.com/sarachaourar/hackathonCDE2026.git", shell=True, check=True)
%cd hackathonCDE2026
subprocess.run("git checkout -q vibe/groupa-siamese-kpconv && git pull -q", shell=True, check=True)
subprocess.run("pip install -q -r requirements.txt", shell=True, check=True)

import torch
from google.colab import drive
drive.mount("/content/drive", force_remount=True)

assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU, then Runtime > Run all."
print("GPU:", torch.cuda.get_device_name(0))""")

md("""## 2. Configure — the only cell you edit

Set `DATASET` to your Urb3DCD-V2 `1-Lidar05` folder: the folder that directly contains
`Train`, `Val` and `Test`, where each split holds sub-folders with a
`pointCloud0.ply` (date 1) and `pointCloud1.ply` (date 2) pair.

The cell then:
- verifies all three paths with the loader's own `find_pairs` (fails with a clear
  message before training starts — the most common error is being one folder too deep);
- if the path is wrong, searches your Drive for the pairs and prints candidates;
- writes the config file (checkpoints go to Drive, so training survives disconnects).""")

code("""# 2. Configure
DATASET = "/content/drive/MyDrive/GroupA/IEEE_Dataset_V2_Lid05_MS/1-Lidar05"   # <---- EDIT THIS
RUNS    = "/content/drive/MyDrive/GroupA/runs"                                # checkpoints + cache on Drive
SEED    = 0                                                                   # 0, 1 or 2: one per person

import os, sys, yaml
sys.path.insert(0, ".")
from urb3dcd import find_pairs

def verify(split, expect):
    path = os.path.join(DATASET, split)
    pairs = find_pairs(path) if os.path.isdir(path) else []
    print(f"{split}: {len(pairs)} pairs found" + (f" (e.g. {pairs[0][0]})" if pairs else ""))
    return pairs

ok = all(verify(s, n) for s, n in [("Train", 10), ("Val", 2), ("Test", 3)])
if not ok:
    print("\\n>>> Path problem. Searching Drive for pointCloud0.ply/pointCloud1.ply pairs ...")
    hits = []
    for root, dirs, files in os.walk("/content/drive/MyDrive"):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        if "pointCloud0.ply" in files and "pointCloud1.ply" in files:
            hits.append(os.path.dirname(root))          # folder one level above the pair folder
            if len(hits) >= 8: break
    print("Candidate split folders (a good DATASET is their common parent):")
    for h in sorted(set(hits)): print("   ", h)
    raise SystemExit("Fix DATASET above and rerun this cell. (Rule: DATASET contains Train/, Val/, Test/; those contain the pair folders.)")

cfg = yaml.safe_load(open("configs/siamkpconv_urb3dcd.yaml"))
cfg["data"].update(train_dir=os.path.join(DATASET, "Train"), val_dir=os.path.join(DATASET, "Val"),
                   test_dir=os.path.join(DATASET, "Test"))
cfg["output"].update(dir=os.path.join(RUNS, f"siamkpconv_seed{SEED}"), kernel_cache=os.path.join(RUNS, "kernels"))
cfg["training"]["seed"] = SEED
cfg["training"]["time_limit_hours"] = 11     # stop cleanly before Colab ends the session
yaml.safe_dump(cfg, open("configs/siamkpconv_urb3dcd.yaml", "w"))
print("config written. Output dir:", cfg["output"]["dir"])""")

md("""## 3. Speed check — 1 epoch

One epoch = 6000 cylinders (600 steps of batch 10) + validation on 3000 cylinders.
This cell runs exactly one epoch and prints the per-step rate; from it you can plan the
budget (e.g. 0.5 s/step ⇒ ~8 min/epoch ⇒ ~80 epochs per 11 h Colab session). Skip this
cell if someone already measured the rate on the same GPU.""")

code("""# 3. Speed check: one epoch, read the s/step rate
!python train.py --config configs/siamkpconv_urb3dcd.yaml --seed $SEED --epochs 1""")

md("""## 4. Training

Budget parameters as command-line arguments — the brief requires the budget to be
explicit. `--epochs` sets the total (the run resumes automatically if Colab
disconnects: rerun the same command and it continues from `latest.pt`).
After each epoch the best model by validation mIoU over the 6 change classes is saved
as `best_miou_ch.pt` in the output dir on Drive.""")

code("""# 4. Training run (edit EPOCHS to your budget)
EPOCHS = 10
!python train.py --config configs/siamkpconv_urb3dcd.yaml --seed $SEED --epochs $EPOCHS""")

md("""## 5. Evaluation

Scores `best_miou_ch.pt` on the Test tiles with the paper's procedure: overlapping
cylinders vote (log-probabilities per tile point), predictions go back to full
resolution, and mIoU is reported over the 6 change classes (the paper's metric, Table 6)
and over all 7 classes. `--device cuda` is default; `metrics.json` is written next to
the predictions. Compare with the published 80.12 % mIoU over change classes — with a
reduced budget you expect less; report budget + score together.""")

code("""# 5. Evaluation on the Test tiles
import os
out = os.path.join(RUNS, f"seed{SEED}_eval")
!python evaluate.py --checkpoint "$RUNS/siamkpconv_seed$SEED/best_miou_ch.pt" --test_dir "$DATASET/Test" --out "$out"
print(open(os.path.join(out, "metrics.json")).read())""")

md("""## Hand-off notes for the next group

- **Everything is in the repo** — this notebook only sets paths and budgets; the actual
  code (`train.py`, `evaluate.py`, the model, the loaders) is the group's repository code
  on `vibe/groupa-siamese-kpconv`, runnable from the command line the same way (that is
  what the cluster run uses: `python train.py --config configs/siamkpconv_urb3dcd.yaml
  --seed 0 --epochs 550`).
- **Resume**: any interrupted run continues from `latest.pt`; keep `output.dir` on Drive.
- **Budget honesty**: the original paper trained up to 550 epochs on a V100. Report your
  epochs/seeds next to every score (the brief requires it).
- **Known deviations from the original training** (declare them): validation cylinders
  are drawn once with a fixed seed instead of redrawn each epoch.
- **Checkpoint equivalence**: the same model loads Iris's trained weights
  (`SiameseKPConv.pt`, `strict=True`); see the test notebook export in `notebooks/`.
- **AI use**: declare this notebook's generation in `AI_USE.md` (repo root).""")

nb = {"cells": cells, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5}

with open("notebooks/colab_train.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("notebook written:", sum(1 for c in cells if c["cell_type"] == CODE), "code cells")
