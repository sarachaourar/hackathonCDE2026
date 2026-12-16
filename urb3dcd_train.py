"""Training-time cylinder sampling for Urb3DCD-V2, following Iris's code as specification.

Iris repo correspondence:
  CylinderSampler.__init__ -> datasets/change_detection/Urb3DSimulPairCylinder.py :
                              Urb3DSimulSphere._prepare_centers (sample_per_epoch > 0):
                              candidate centres = grid of radius/10 (5 m) on date 2, each with its majority label;
                              label drawn with probability proportional to sqrt(mean count / count);
                              these probabilities are also the class weights of the loss (weight_classes)
  CylinderSampler.sample   -> same file : Urb3DSimulCylinder._get_random
  augment                  -> datasets/change_detection/pair.py : Pair.data_augment
                              (rotation about z, angle uniform in [-pi, pi], same for both dates;
                               Gaussian noise sigma 0.01 m clipped at 0.05 m, per coordinate)
  RandomCylinders          -> replaces the torch-points3d dataset + DataLoader plumbing (Pointcept-style dict)

One deliberate difference: validation cylinders are drawn once with a fixed seed and reused every epoch
(the original draws new random validation cylinders each epoch), so epochs are compared on the same data.
"""
import os
import numpy as np
import torch
from scipy.spatial import cKDTree

from urb3dcd import TilePair, subsample_tile, normalise, NUM_CLASSES


def _load_cached_tile(name, p0, p1, first_subsampling, cache_dir=None, split_tag=""):
    """Load a TilePair, optionally caching the 1 m subsampled arrays to disk."""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cpath = os.path.join(cache_dir, f"{split_tag}{name}_r{first_subsampling:.2f}.pt")
        if os.path.isfile(cpath):
            cached = torch.load(cpath, map_location="cpu", weights_only=False)
            tile = TilePair.__new__(TilePair)
            tile.full_xyz1 = cached.get("full_xyz1")
            tile.full_labels1 = cached.get("full_labels1")
            tile.xyz0 = cached["xyz0"]
            tile.xyz1 = cached["xyz1"]
            tile.labels1 = cached["labels1"]
            tile.cluster1 = cached.get("cluster1")
            tile.tree0 = cKDTree(tile.xyz0[:, :2])
            tile.tree1 = cKDTree(tile.xyz1[:, :2])
            return tile

    tile = TilePair(p0, p1, first_subsampling)
    if cache_dir:
        cpath = os.path.join(cache_dir, f"{split_tag}{name}_r{first_subsampling:.2f}.pt")
        torch.save(
            dict(xyz0=tile.xyz0, xyz1=tile.xyz1, labels1=tile.labels1),
            cpath,
        )
    return tile


class CylinderSampler:
    def __init__(self, pairs, radius=50.0, first_subsampling=1.0, verbose=True,
                 cache_dir=None, split_tag="", aug_cfg=None):
        self.radius = radius
        self.aug_cfg = aug_cfg or {}
        self.tiles = []
        centres = []
        for t, (name, p0, p1) in enumerate(pairs):
            tile = _load_cached_tile(name, p0, p1, first_subsampling, cache_dir=cache_dir, split_tag=split_tag)
            self.tiles.append(tile)
            c_pos, c_lab, _ = subsample_tile(tile.xyz1, tile.labels1, size=radius / 10.0)
            centres.append(np.c_[c_pos, np.full(len(c_pos), t), c_lab])
            if verbose:
                print(f"  {name}: {len(tile.xyz0)} / {len(tile.xyz1)} pts, {len(c_pos)} candidate centres")
        self.centres = np.concatenate(centres).astype(np.float64)
        labels = self.centres[:, 4].astype(np.int64)
        self.labels, counts = np.unique(labels, return_counts=True)
        p = np.sqrt(counts.mean() / counts)
        self.label_probs = p / p.sum()
        self.by_label = {l: self.centres[labels == l] for l in self.labels}
        # Loss weights = sampling probabilities, only if every class has candidate centres (as in the original)
        self.weight_classes = (torch.tensor(self.label_probs, dtype=torch.float)
                               if len(self.labels) == NUM_CLASSES else None)
        if verbose:
            print("  centre counts per label:", dict(zip(self.labels.tolist(), counts.tolist())))
            print("  label sampling probabilities / loss weights:", np.round(self.label_probs, 4).tolist())

    def sample(self, rng, augment):
        while True:
            label = rng.choice(self.labels, p=self.label_probs)
            valid = self.by_label[label]
            c = valid[int(rng.random() * max(len(valid) - 1, 1))]
            tile = self.tiles[int(c[3])]
            q = tile.query(c[:3], self.radius)
            if q is not None:
                break
        i0, i1 = q
        p0, p1 = tile.xyz0[i0].copy(), tile.xyz1[i1].copy()
        y = tile.labels1[i1].copy()
        if augment:
            p0, p1, y = augment_pair(
                p0, p1, rng, y=y,
                sigma=float(self.aug_cfg.get("sigma", 0.01)),
                clip=float(self.aug_cfg.get("clip", 0.05)),
                random_flip=bool(self.aug_cfg.get("random_flip", False)),
                scale_range=self.aug_cfg.get("scale_range", None),
                point_dropout=float(self.aug_cfg.get("point_dropout", 0.0)),
            )
        p0, p1 = normalise(p0, p1)
        return p0, p1, y


def augment_pair(p0, p1, rng, sigma=0.01, clip=0.05, y=None,
                 random_flip=False, scale_range=None, point_dropout=0.0):
    angle = (rng.random() - 0.5) * 2 * np.pi
    M = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
    p0[:, :2] = p0[:, :2] @ M
    p1[:, :2] = p1[:, :2] @ M
    if random_flip:
        if rng.random() < 0.5:
            p0[:, 0] = -p0[:, 0]; p1[:, 0] = -p1[:, 0]
        if rng.random() < 0.5:
            p0[:, 1] = -p0[:, 1]; p1[:, 1] = -p1[:, 1]
    if scale_range is not None and len(scale_range) == 2 and scale_range[0] < scale_range[1]:
        s = float(rng.uniform(scale_range[0], scale_range[1]))
        p0 = p0 * s; p1 = p1 * s
    p0 = p0 + np.clip(rng.standard_normal(p0.shape) * sigma, -clip, clip).astype(np.float32)
    p1 = p1 + np.clip(rng.standard_normal(p1.shape) * sigma, -clip, clip).astype(np.float32)
    if point_dropout and point_dropout > 0.0:
        keep = 1.0 - float(rng.uniform(0.0, point_dropout))
        m0 = rng.random(len(p0)) < keep
        m1 = rng.random(len(p1)) < keep
        if m0.sum() >= 16:
            p0 = p0[m0]
        if m1.sum() >= 16:
            p1 = p1[m1]
            if y is not None:
                y = y[m1]
    if y is not None:
        return p0, p1, y
    return p0, p1


class RandomCylinders(torch.utils.data.Dataset):
    """`n` random cylinder pairs. Sample i of epoch e is fully determined by (seed, e, i), so a run
    is reproducible whatever the number of DataLoader workers, and resumes give the same data."""

    def __init__(self, sampler, n, seed, augment, fixed=False):
        self.sampler, self.n, self.seed, self.augment, self.fixed = sampler, n, seed, augment, fixed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        key = (self.seed, i) if self.fixed else (self.seed, self.epoch, i)
        return self.sampler.sample(np.random.default_rng(key), self.augment)


def collate_train(items):
    p0 = torch.from_numpy(np.concatenate([it[0] for it in items]))
    p1 = torch.from_numpy(np.concatenate([it[1] for it in items]))
    y = torch.from_numpy(np.concatenate([it[2] for it in items])).long()
    off0 = torch.tensor(np.cumsum([len(it[0]) for it in items]))
    off1 = torch.tensor(np.cumsum([len(it[1]) for it in items]))
    return dict(
        coord=p1, feat=torch.ones((len(p1), 1), dtype=p1.dtype), offset=off1,
        coord_t1=p0, feat_t1=torch.ones((len(p0), 1), dtype=p0.dtype), offset_t1=off0,
        segment=y,
    )
