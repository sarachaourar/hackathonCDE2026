"""Hand-off inference (scripts/predict.py): unlabelled pairs, log-probabilities, georeferenced float64 coordinates."""
import json, os, sys, tempfile
from pathlib import Path
GROUPA = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(GROUPA), str(GROUPA / "scripts")]
import numpy as np, torch
from plyfile import PlyData, PlyElement
from siamkpconv import SiameseKPConv
from siamkpconv.urb3dcd import read_ply
from predict import predict_pairs

rng = np.random.default_rng(0)
root = Path(tempfile.mkdtemp())
UTM = np.array([1841900.0, 5175400.0, 0.0])          # same order of magnitude as Urb3DCD / Lambert-93


def cloud(n):
    return np.c_[rng.uniform(3, 97, (n, 2)), rng.uniform(0, 12, n) * (rng.random(n) < 0.3)]


def write(path, xyz, labels=None, dtype="f8"):
    fields = [("x", dtype), ("y", dtype), ("z", dtype)] + ([("label_ch", "i1")] if labels is not None else [])
    arr = np.empty(len(xyz), dtype=fields)
    arr["x"], arr["y"], arr["z"] = xyz.T
    if labels is not None:
        arr["label_ch"] = labels
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))   # element name other than "params"


c0, c1 = cloud(3000), cloud(3500)
lab = rng.integers(0, 7, len(c1))
write(root / "local/tileA/pointCloud0.ply", c0); write(root / "local/tileA/pointCloud1.ply", c1)
write(root / "utm/tileA/pointCloud0.ply", c0 + UTM); write(root / "utm/tileA/pointCloud1.ply", c1 + UTM)
write(root / "lab/tileA/pointCloud0.ply", c0); write(root / "lab/tileA/pointCloud1.ply", c1, lab)

# float64 read keeps sub-millimetre precision at UTM magnitudes (float32 would round y to 0.5 m)
xyz, none = read_ply(str(root / "utm/tileA/pointCloud1.ply"))
assert none is None and xyz.dtype == np.float64 and np.abs(xyz - (c1 + UTM)).max() < 1e-6

torch.manual_seed(0)
model = SiameseKPConv().eval()
pairs = lambda sub: [("tileA", str(root / sub / "tileA/pointCloud0.ply"), str(root / sub / "tileA/pointCloud1.ply"))]
kw = dict(device="cpu", batch_size=4, save_logprobs=True)

r_local = predict_pairs(model, pairs("local"), str(root / "out_local"), **kw)
r_utm = predict_pairs(model, pairs("utm"), str(root / "out_utm"), **kw)
p_local, p_utm = np.load(root / "out_local/tileA.npy"), np.load(root / "out_utm/tileA.npy")
lp = np.load(root / "out_local/tileA_logprobs.npy")

# 1) unlabelled: one int64 label per date-2 point (file order), no metrics, predictions.json written
assert p_local.dtype == np.int64 and p_local.shape == (len(c1),) and p_local.min() >= 0 and p_local.max() < 7
assert (root / "out_local/predictions.json").exists() and not (root / "out_local/metrics.json").exists()
assert "full_resolution" not in r_local
# 2) log-probabilities: [N, 7], rows are distributions, saved label = a most probable class
#    (random weights give near-uniform rows where float32 rounding creates exact ties, so compare values)
assert lp.shape == (len(c1), 7) and np.isfinite(lp).all()
assert np.allclose(np.exp(lp).sum(1), 1, atol=1e-4)
assert (lp[np.arange(len(lp)), p_local] >= lp.max(1) - 1e-6).all()
# 3) georeferenced coordinates give exactly the same predictions as the local ones
assert r_utm["tiles"][0]["coord_offset"] == UTM.tolist(), r_utm["tiles"][0]["coord_offset"]
assert (p_local == p_utm).all() and np.array_equal(lp, np.load(root / "out_utm/tileA_logprobs.npy"))
# 4) labelled: metrics.json as evaluate.py, same predictions
r_lab = predict_pairs(model, pairs("lab"), str(root / "out_lab"), **kw)
m = json.load(open(root / "out_lab/metrics.json"))
assert "miou_ch" in m["full_resolution"] and (np.load(root / "out_lab/tileA.npy") == p_local).all()
# 5) label_field=None ignores labels even when present
r_skip = predict_pairs(model, pairs("lab"), str(root / "out_skip"), label_field=None, **kw)
assert "full_resolution" not in r_skip
print("PREDICT TESTS PASSED")
