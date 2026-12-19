"""Training smoke tests on synthetic Urb3DCD-like tiles: loss goes down, checkpoints, resume, evaluation."""
import os, sys, subprocess, tempfile, json, shutil
SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1])
sys.path[:0] = [SRC]
import numpy as np, torch, yaml
from plyfile import PlyData, PlyElement


def write_ply(path, xyz, labels):
    arr = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("label_ch", "f4")])
    arr["x"], arr["y"], arr["z"] = xyz.T
    arr["label_ch"] = labels
    PlyData([PlyElement.describe(arr, "params")]).write(path)


def make_split(root, n_tiles, seed):
    """Date 1: ground. Date 2: ground + 'new buildings' (label 1, raised blocks) + 'mobile objects' (label 6)."""
    rng = np.random.default_rng(seed)
    for t in range(n_tiles):
        d = os.path.join(root, f"Lyon{t}"); os.makedirs(d)
        g0 = np.c_[rng.uniform(0, 160, (6000, 2)), rng.normal(0, 0.05, 6000)]
        g1 = np.c_[rng.uniform(0, 160, (6000, 2)), rng.normal(0, 0.05, 6000)]
        blocks, lab = [], []
        for _ in range(12):
            cx, cy = rng.uniform(10, 150, 2); h = rng.uniform(6, 15)
            pts = np.c_[cx + rng.uniform(-6, 6, 300), cy + rng.uniform(-6, 6, 300), np.full(300, h)]
            blocks.append(pts); lab.append(np.ones(300))
        for _ in range(30):
            cx, cy = rng.uniform(5, 155, 2)
            pts = np.c_[cx + rng.uniform(-2, 2, 15), cy + rng.uniform(-1, 1, 15), rng.uniform(0.5, 1.5, 15)]
            blocks.append(pts); lab.append(np.full(15, 6))
        x1 = np.vstack([g1] + blocks); y1 = np.concatenate([np.zeros(len(g1))] + lab)
        write_ply(os.path.join(d, "pointCloud0.ply"), g0, np.zeros(len(g0)))
        write_ply(os.path.join(d, "pointCloud1.ply"), x1, y1)


root = tempfile.mkdtemp()
for split, n, s in [("Train", 2, 0), ("Val", 1, 1), ("Test", 1, 2)]:
    make_split(os.path.join(root, split), n, s)

cfg = yaml.safe_load(open(os.path.join(SRC, "configs/siamkpconv.yaml")))
cfg["data"].update(train_dir=f"{root}/Train", val_dir=f"{root}/Val", test_dir=f"{root}/Test")
cfg["training"].update(epochs=6, cylinders_per_epoch=12, val_cylinders=6, batch_size=4, num_workers=2)
cfg["output"].update(dir=f"{root}/run", kernel_cache=f"{root}/kernels")
cfg_path = os.path.join(root, "cfg.yaml"); yaml.safe_dump(cfg, open(cfg_path, "w"))

env = dict(os.environ, PYTHONPATH=SRC)
run = lambda *a: subprocess.run([sys.executable, os.path.join(SRC, "scripts", "train.py"), "--config", cfg_path, *a],
                                env=env, capture_output=True, text=True, cwd=root)
# 1) train 3 epochs, 2) resume to 6 epochs
r1 = run("--epochs", "3"); print(r1.stdout[-1500:]); assert r1.returncode == 0, r1.stderr[-3000:]
r2 = run(); print(r2.stdout[-1200:]); assert r2.returncode == 0, r2.stderr[-3000:]
assert "Resumed from epoch 2" in r2.stdout
hist = json.load(open(f"{root}/run/history.json"))
print("epochs:", [h["epoch"] for h in hist])
print("train loss:", [round(h["train_loss"], 3) for h in hist])
print("val mIoU_ch:", [round(h["val_miou_ch"], 1) for h in hist])
assert [h["epoch"] for h in hist] == list(range(6))
assert hist[-1]["train_loss"] < hist[0]["train_loss"], "loss did not decrease"

# 3) evaluate best checkpoint with evaluate.py
r3 = subprocess.run([sys.executable, os.path.join(SRC, "scripts", "evaluate.py"), "--checkpoint", f"{root}/run/best_miou_ch.pt",
                     "--test_dir", f"{root}/Test", "--out", f"{root}/run/test", "--batch_size", "4"],
                    env=env, capture_output=True, text=True, cwd=root)
print(r3.stdout[-600:]); assert r3.returncode == 0, r3.stderr[-3000:]
m = json.load(open(f"{root}/run/test/metrics.json"))
print("test IoU new building:", round(m["full_resolution"]["iou"]["new building"], 1))

# 4) Encoder Fusion: one epoch with --model, then evaluate.py recognises it from the checkpoint
r4 = run("--model", "encoder_fusion", "--epochs", "1", "--out", f"{root}/run_ef")
assert r4.returncode == 0, r4.stderr[-3000:]
assert "SiamEncFusionSkipKPConv" in r4.stdout
r5 = subprocess.run([sys.executable, os.path.join(SRC, "scripts", "evaluate.py"), "--checkpoint", f"{root}/run_ef/best_miou_ch.pt",
                     "--test_dir", f"{root}/Test", "--out", f"{root}/run_ef/test", "--batch_size", "4"],
                    env=env, capture_output=True, text=True, cwd=root)
assert r5.returncode == 0, r5.stderr[-3000:]
print([l for l in r5.stdout.splitlines() if l.startswith("Model:")][0])
print("TRAINING TESTS PASSED")
