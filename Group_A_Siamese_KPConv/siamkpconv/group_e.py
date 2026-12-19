"""Optional data input: group E's loader (github.com/modiius/data-lidar), selected with --loader group_e.

Our own loader (urb3dcd.py, urb3dcd_train.py) is the default because it follows Iris de Gelis's pipeline:
rotation + jitter augmentation, her test cylinder centres, and a score at full resolution (every point of
pointCloud1.ply). Group E's tiles are the same 1 m points (checked: 0 m difference, 100 % label agreement on
the 3 test tiles), but their loader has no augmentation, centres test cylinders on a regular 25 m grid, and
scores the 1 m points only. With Iris's Siamese KPConv weights: 80.33 % (E's loader) vs 80.45 % (ours, 1 m).

Adapter choices here:
- loss weights = E's sampling weights normalised to sum 1 (as ours: Iris uses the sampling probabilities);
- training cylinders: torch RNG reseeded per (seed, epoch), so runs and resumes are repeatable;
- validation cylinders: reseeded with a fixed seed every epoch, i.e. the same cylinders each epoch (like ours);
- points with label -1 (none in Urb3DCD) are ignored.
"""
import numpy as np
import torch

from .urb3dcd import NUM_CLASSES, confusion, metrics_report

INSTALL = 'pip install "git+https://github.com/modiius/data-lidar.git"'


def _data_lidar():
    try:
        import data_lidar.dataset as ds
    except ImportError as e:
        raise SystemExit(f"--loader group_e needs group E's package: {INSTALL}\n({e})")
    return ds


def data_root(e_data_dir=None):
    """Folder with Train/ Val/ Test/ of .npz tiles: `e_data_dir`, or downloaded from Hugging Face (cached)."""
    if e_data_dir:
        return e_data_dir
    ds = _data_lidar()
    print("Downloading group E's Urb3DCD-V2 tiles from Hugging Face (only the first time)")
    return str(ds.download("urb3dcd_v2"))


def collate(samples):
    batch = _data_lidar().collate(samples)
    return {k: (v.float() if v.is_floating_point() else v) for k, v in batch.items()}


class _Seeded(torch.utils.data.Dataset):
    """Wraps E's TrainCylinders: set_epoch reseeds torch's RNG (the DataLoader draws worker seeds from it)."""

    def __init__(self, inner, seed, fixed=False):
        self.inner, self.seed, self.fixed, self.epoch = inner, seed, fixed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def reseed(self):
        torch.manual_seed(self.seed if self.fixed else self.seed * 100003 + self.epoch)

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, i):
        return self.inner[i]


def train_val_datasets(root, cylinders, val_cylinders, radius, seed):
    ds = _data_lidar()
    train = ds.TrainCylinders(f"{root}/Train", samples=cylinders, radius=radius)
    val = ds.TrainCylinders(f"{root}/Val", samples=val_cylinders, radius=radius)
    w = torch.zeros(NUM_CLASSES)
    w[torch.as_tensor(train.classes, dtype=torch.long)] = train.class_weights.float()
    w = w / w.sum()
    print("  group E loader: label sampling probabilities / loss weights:", [round(v, 4) for v in w.tolist()])
    return _Seeded(train, seed), _Seeded(val, 12345, fixed=True), w


@torch.no_grad()
def evaluate(model, root, device, batch_size=8, radius=50.0, out_dir=None):
    """Score on E's Test tiles with their TestCylinders: log-probabilities summed per point, 1 m points only."""
    import glob, os
    ds = _data_lidar()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for path in sorted(glob.glob(f"{root}/Test/*.npz")):
        name = os.path.splitext(os.path.basename(path))[0]
        test = ds.TestCylinders(path, radius=radius)
        n = len(test.tile["coord"])
        votes = torch.zeros(n, NUM_CLASSES, dtype=torch.float64, device=device)
        count = torch.zeros(n, dtype=torch.int64, device=device)
        loader = torch.utils.data.DataLoader(test, batch_size=batch_size, collate_fn=collate)
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            votes.index_add_(0, b["index"], model(b).double())
            count.index_add_(0, b["index"], torch.ones_like(b["index"]))
        pred = votes.argmax(1).cpu().numpy()
        seg = test.tile["segment"].astype(np.int64)
        ok = (seg >= 0) & (count.cpu().numpy() > 0)
        cm += confusion(pred[ok], seg[ok])
        print(f"{name}: {len(test)} cylinders, {n} points, {(~ok).sum()} without vote or label")
        if out_dir:
            np.save(os.path.join(out_dir, f"{name}_1m.npy"), pred.astype(np.int64))
    res = metrics_report(cm, cm, verbose=False)
    res.pop("full_resolution")
    print(f"subsampled_1m: mIoU_ch {res['subsampled_1m']['miou_ch']:.2f} % | "
          f"mIoU all {res['subsampled_1m']['miou_all']:.2f} %")
    return res
