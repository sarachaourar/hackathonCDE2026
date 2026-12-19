"""Urb3DCD-V2 test-time pipeline and metrics, following Iris's code as specification.

Iris repo correspondence:
  find_pairs              -> datasets/change_detection/Urb3DSimulPairCylinder.py : Urb3DSimul._get_paths
  read_ply                -> same file : read_from_ply (element "params", field "label_ch")
  subsample_tile          -> conf/data/change_detection/Urb3DSimulPair.yaml pre_transforms:
                             GridSampling3D(first_subsampling) in mean mode (labels: majority vote)
  cylinder_centres        -> same file : Urb3DSimulSphere._prepare_centers (test: grid of radius/2 on date 2)
  extract_cylinder_pair   -> same file : Urb3DSimulCylinder.get (test branch)
                             + core/data_transform/transforms.py : CylinderSampling (2D radius on x, y)
                             + datasets/change_detection/pair.py : Pair.normalise (subtract common min)
  predict_tile (voting)   -> eval_SiamKPConv.py + metrics/urb3DCD_tracker.py: log-probabilities summed over overlapping cylinders
  to_full_resolution      -> metrics/urb3DCD_tracker.py : finalise with full_res (1-NN from the predicted 1 m points)
  confusion / IoU         -> mIoU_ch = mean IoU over the 6 change classes (unchanged excluded), as in the papers
"""
import os
import numpy as np
import torch
from plyfile import PlyData
from scipy.spatial import cKDTree

NUM_CLASSES = 7


def find_pairs(root):
    """Sub-folders of `root` that contain pointCloud0.ply (date 1) and pointCloud1.ply (date 2)."""
    pairs = []
    for d in sorted(os.scandir(root), key=lambda e: e.name):
        if d.is_dir():
            p0, p1 = os.path.join(d.path, "pointCloud0.ply"), os.path.join(d.path, "pointCloud1.ply")
            if os.path.isfile(p0) and os.path.isfile(p1):
                pairs.append((d.name, p0, p1))
    return pairs


def read_ply(path, element="params", label_field="label_ch"):
    """xyz as float64 (georeferenced coordinates lose ~0.5 m in float32 at 5e6 m), labels or None.
    label_field=None, or a field missing from the file, returns labels=None (unlabelled data)."""
    ply = PlyData.read(path)
    names = [e.name for e in ply.elements]
    el = ply[element] if element in names else ply.elements[0]
    xyz = np.stack([el.data["x"], el.data["y"], el.data["z"]], 1).astype(np.float64)
    fields = el.data.dtype.names
    labels = np.asarray(el.data[label_field]).astype(np.int64) if label_field and label_field in fields else None
    return xyz, labels


COORD_OFFSET_STEP = 100.0  # m; multiple of every grid used (1 m points, 5 m train centres, 25 m test centres)


def coord_offset(*clouds, step=COORD_OFFSET_STEP):
    """Common offset subtracted from both dates before casting to float32. A multiple of `step` (and even
    in grid units) so grid cells, including np.round's round-half-to-even, are unchanged."""
    lo = np.min(np.stack([c.min(0) for c in clouds if len(c)]), axis=0)
    return np.floor(lo / step) * step


def subsample_tile(xyz, labels=None, size=1.0):
    """Grid subsampling of a whole tile: mean position per cell, majority label per cell.
    Returns (sub_xyz, sub_labels, cluster) with cluster[i] = subsampled point of original point i."""
    cells = np.round(xyz / size).astype(np.int64)
    _, cluster = np.unique(cells, axis=0, return_inverse=True)
    cluster = cluster.reshape(-1)
    n = cluster.max() + 1
    counts = np.bincount(cluster, minlength=n).astype(np.float64)
    sub = np.stack([np.bincount(cluster, weights=xyz[:, k], minlength=n) for k in range(3)], 1)
    sub = (sub / counts[:, None]).astype(np.float32)
    sub_labels = None
    if labels is not None:
        votes = np.zeros((n, NUM_CLASSES), dtype=np.int64)
        np.add.at(votes, (cluster, labels), 1)
        sub_labels = votes.argmax(1)  # ties -> smallest label, as argmax over one-hot sums
    return sub, sub_labels, cluster


def cylinder_centres(sub_xyz2, radius):
    """Test-time centres: grid subsampling of date 2 with cell = radius / 2 (mean positions)."""
    centres, _, _ = subsample_tile(sub_xyz2, None, size=radius / 2)
    return centres


class TilePair:
    """A date-1 / date-2 tile pair, subsampled, with 2D KD-trees for cylinder queries."""

    def __init__(self, path0, path1, first_subsampling=1.0, label_field="label_ch"):
        xyz0, _ = read_ply(path0, label_field=None)
        xyz1, lab1 = read_ply(path1, label_field=label_field)
        self.offset = coord_offset(xyz0, xyz1)              # float64, kept to map back if needed
        xyz0 = (xyz0 - self.offset).astype(np.float32)
        xyz1 = (xyz1 - self.offset).astype(np.float32)
        self.full_xyz1, self.full_labels1 = xyz1, lab1
        self.xyz0, _, _ = subsample_tile(xyz0, None, first_subsampling)
        self.xyz1, self.labels1, self.cluster1 = subsample_tile(xyz1, lab1, first_subsampling)
        self.tree0 = cKDTree(self.xyz0[:, :2])
        self.tree1 = cKDTree(self.xyz1[:, :2])

    def query(self, centre, radius):
        """Indices of the date-1 and date-2 points inside a vertical cylinder (2D radius on x, y)."""
        i0 = np.asarray(self.tree0.query_ball_point(centre[:2], radius), dtype=np.int64)
        i1 = np.asarray(self.tree1.query_ball_point(centre[:2], radius), dtype=np.int64)
        if len(i0) == 0 or len(i1) == 0:
            return None
        return i0, i1

    def cylinder(self, centre, radius):
        """Indices and normalised coordinates of both dates inside a vertical cylinder."""
        q = self.query(centre, radius)
        if q is None:
            return None
        i0, i1 = q
        p0, p1 = normalise(self.xyz0[i0], self.xyz1[i1])
        return i1, p0, p1


def normalise(p0, p1):
    """Pair.normalise: subtract the common minimum of both dates (no scaling, no centring)."""
    min_g = np.minimum(p0.min(0), p1.min(0))
    return (p0 - min_g).astype(np.float32), (p1 - min_g).astype(np.float32)


def collate(cyls, device):
    """List of (idx1, pos0, pos1) -> data_dict in the agreed interface."""
    pos1 = torch.from_numpy(np.concatenate([c[2] for c in cyls])).to(device)
    pos0 = torch.from_numpy(np.concatenate([c[1] for c in cyls])).to(device)
    off1 = torch.tensor(np.cumsum([len(c[2]) for c in cyls]), device=device)
    off0 = torch.tensor(np.cumsum([len(c[1]) for c in cyls]), device=device)
    return dict(coord=pos1, offset=off1, coord_t1=pos0, offset_t1=off0)


@torch.no_grad()
def predict_tile(model, tile, radius=50.0, batch_size=8, device="cuda", max_cylinders=None, verbose=True,
                 return_logprobs=False):
    """Overlapping cylinders over the tile; log-probabilities summed for points seen several times
    (as Iris's urb3DCD_tracker.py: votes += model output, which is a log-softmax).
    Returns (pred on subsampled date-2 points, number of votes per point), plus, if return_logprobs,
    per-point log-probabilities [n_sub, 7]: the summed votes renormalised with a log-softmax (normalised
    geometric mean of the cylinder probabilities; its argmax equals pred). Rows with no vote are NaN."""
    model.eval()
    centres = cylinder_centres(tile.xyz1, radius)
    if max_cylinders is not None:
        centres = centres[:max_cylinders]
    vote_sum = np.zeros((len(tile.xyz1), NUM_CLASSES), dtype=np.float64)
    votes = np.zeros(len(tile.xyz1), dtype=np.int64)
    buf = []
    for k, c in enumerate(centres):
        cyl = tile.cylinder(c, radius)
        if cyl is not None:
            buf.append(cyl)
        if buf and (len(buf) == batch_size or k == len(centres) - 1):
            out = model(collate(buf, device)).cpu().numpy()   # log-probabilities
            start = 0
            for idx1, _, p1 in buf:
                np.add.at(vote_sum, idx1, out[start:start + len(p1)])
                np.add.at(votes, idx1, 1)
                start += len(p1)
            buf = []
            if verbose:
                print(f"\r  cylinders {k + 1}/{len(centres)}", end="")
    if verbose:
        print()
    pred = vote_sum.argmax(1)
    if not return_logprobs:
        return pred, votes
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = vote_sum / votes[:, None]
    mean -= mean.max(1, keepdims=True)
    logp = mean - np.log(np.exp(mean).sum(1, keepdims=True))
    logp[votes == 0] = np.nan
    return pred, votes, logp.astype(np.float32)


def to_full_resolution(tile, pred, votes):
    """Prediction for every original point of pointCloud1.ply (file order): label of the nearest predicted
    1 m point in 3D, as knn_interpolate(k=1) in Iris's tracker (finalise, full_res=True)."""
    return pred[full_resolution_index(tile, votes)]


def full_resolution_index(tile, votes):
    """For every original date-2 point, index of the nearest subsampled point that received a prediction.
    Use it to bring any per-point array (labels, log-probabilities) to full resolution."""
    has = np.flatnonzero(votes > 0)
    _, nn = cKDTree(tile.xyz1[has]).query(tile.full_xyz1, k=1)
    return has[nn]


def confusion(pred, gt, n=NUM_CLASSES):
    return np.bincount(gt * n + pred, minlength=n * n).reshape(n, n)


def iou_from_confusion(cm):
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, tp / denom, np.nan)


def summarize(cm, class_names):
    iou = iou_from_confusion(cm)
    miou_ch = np.nanmean(iou[1:]) * 100   # 6 change classes, unchanged (0) excluded
    miou_all = np.nanmean(iou) * 100
    macc = np.nanmean(np.diag(cm) / np.maximum(cm.sum(1), 1)) * 100
    return iou * 100, miou_ch, miou_all, macc


def metrics_report(cm_sub, cm_full, class_names=None, verbose=True):
    """metrics.json content for the two resolutions (1 m subsampled points and every original point)."""
    from .siamese_kpconv import URB3DCD_CLASSES
    class_names = class_names or URB3DCD_CLASSES
    res = {}
    for key, cm in [("subsampled_1m", cm_sub), ("full_resolution", cm_full)]:
        iou, miou_ch, miou_all, macc = summarize(cm, class_names)
        res[key] = dict(miou_ch=float(miou_ch), miou_all=float(miou_all), mean_class_acc=float(macc),
                        iou=dict(zip(class_names, [float(v) for v in iou])), confusion=cm.tolist())
        if verbose:
            print(f"{key}: mIoU_ch {miou_ch:.2f} % | mIoU all {miou_all:.2f} %")
    return res


def run_meta(device, data_dir, extra=None):
    """Provenance stored next to the scores: date, hardware, torch version, git commit of this code."""
    import datetime, platform, subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=here).stdout.strip() or None
        dirty = subprocess.run(["git", "status", "--porcelain", "--", os.path.dirname(here)], capture_output=True,
                               text=True, cwd=here).stdout.strip()
        if commit and dirty:
            commit += "-dirty"      # uncommitted changes in Group_A_Siamese_KPConv/: the hash alone does not identify the code
    except Exception:
        commit = None
    dev = str(device)
    gpu = torch.cuda.get_device_name(torch.device(dev)) if dev.startswith("cuda") and torch.cuda.is_available() \
        else platform.processor() or "cpu"
    meta = dict(date=datetime.datetime.now().isoformat(timespec="seconds"), device=gpu, torch=torch.__version__,
                commit=commit, data_dir=os.path.abspath(data_dir))
    meta.update(extra or {})
    return meta
