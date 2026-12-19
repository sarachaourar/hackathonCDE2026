"""End-to-end smoke test of the data pipeline on a synthetic Urb3DCD-like tile pair."""
import os, sys, tempfile
sys.path[:0] = [str(__import__("pathlib").Path(__file__).resolve().parents[1])]
import numpy as np, torch
from plyfile import PlyData, PlyElement
from siamkpconv import SiameseKPConv, URB3DCD_CLASSES
from siamkpconv.urb3dcd import find_pairs, TilePair, predict_tile, confusion, summarize

rng = np.random.default_rng(0)
root = tempfile.mkdtemp()
os.makedirs(f"{root}/1-pair")


def write(path, n, with_labels):
    xyz = np.c_[rng.uniform(0, 200, n), rng.uniform(0, 200, n), rng.uniform(0, 15, n) * (rng.random(n) < 0.3)]
    fields = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("label_ch", "f4")]
    arr = np.empty(n, dtype=fields)
    arr["x"], arr["y"], arr["z"] = xyz.T
    arr["label_ch"] = rng.integers(0, 7, n) if with_labels else 0
    PlyData([PlyElement.describe(arr, "params")], text=False).write(path)


write(f"{root}/1-pair/pointCloud0.ply", 20000, False)
write(f"{root}/1-pair/pointCloud1.ply", 22000, True)
pairs = find_pairs(root)
print("pairs:", pairs)
tile = TilePair(pairs[0][1], pairs[0][2])
print("subsampled:", tile.xyz0.shape, tile.xyz1.shape, "labels", np.bincount(tile.labels1))
model = SiameseKPConv()
pred, votes = predict_tile(model, tile, batch_size=4, device="cpu", max_cylinders=6)
seen = votes > 0
cm = confusion(pred[seen], tile.labels1[seen])
iou, miou_ch, miou_all, macc = summarize(cm, URB3DCD_CLASSES)
print(f"seen {seen.mean():.2f} of points; mIoU_ch {miou_ch:.1f} (random weights)")
full_pred = pred[tile.cluster1]
assert full_pred.shape[0] == tile.full_xyz1.shape[0]
print("PIPELINE OK")
