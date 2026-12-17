"""High-accuracy CLI training script for plain-PyTorch Siamese KPConv (Group A).

Matches Iris de Gélis's original training protocol in IdeGelis/torch-points3d-SiameseKPConv
(Urb3DSimulPairCylinder.py + defaultUrb3D.yaml) with key accuracy improvements:
  1. Exact 5.0 m grid-thinned candidate centers + proportional sqrt(mean/count) sampling
     (prevents double-weighting rare classes).
  2. Proper per-worker RNG seeding (`worker_init_fn`) so DataLoader workers never emit
     duplicate cylinders.
  3. Deterministic full-tile validation using overlapping 50 m cylinders + `mean_logits`
     voting (eliminates epoch-to-epoch val mIoU noise and false early stopping).
  4. Anti-overfitting geometric augmentations (Z-rotation, XY flips, mild isotropic scale,
     Gaussian jitter, mild point dropout) + BN momentum step decay.
  5. Supports both ExponentialLR (Iris's 550-epoch schedule) and CosineAnnealingLR
     (optimal for 100-200 epoch high-accuracy runs), plus gradient accumulation & resume.

Usage:
    python kpconv-pytorch/train.py --config configs/train_colab.yaml
    python kpconv-pytorch/train.py --config configs/train_cluster.yaml
"""

import argparse
import csv
import importlib.util
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, Dataset

# Allow running directly even though the folder name contains a hyphen (`kpconv-pytorch`)
PKG_DIR = Path(__file__).resolve().parent
if "kpconv_pytorch" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "kpconv_pytorch",
        PKG_DIR / "__init__.py",
        submodule_search_locations=[str(PKG_DIR)],
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["kpconv_pytorch"] = pkg
    spec.loader.exec_module(pkg)

from kpconv_pytorch.infer import (
    URB3DCD_CLASS_NAMES,
    compute_confusion_matrix,
    discover_tile_pairs,
    predict_tile_pair,
    read_ply,
    summarize_metrics,
)
from kpconv_pytorch.siamese_kpconv import SiameseKPConv
from kpconv_pytorch.spatial_ops import grid_subsample


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker a distinct NumPy RNG seed (prevents duplicate batches)."""
    worker_seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None and hasattr(worker_info.dataset, "reseed"):
        worker_info.dataset.reseed(worker_seed)


def load_or_cache_split(
    split_dir: Path,
    cache_dir: Optional[Path],
    split_name: str,
    first_subsampling: float = 1.0,
    label_field: str = "label_ch",
) -> List[Dict[str, np.ndarray]]:
    """Load and 1.0 m grid-subsample all (t1, t2) tile pairs in `split_dir`, caching to disk."""
    pairs = discover_tile_pairs(split_dir)
    if not pairs:
        raise FileNotFoundError(f"No (t1, t2) .ply tile pairs found in {split_dir}")

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    tiles: List[Dict[str, np.ndarray]] = []
    for tile_name, p0, p1 in pairs:
        cache_file = (cache_dir / f"{split_name}_{tile_name}_g{first_subsampling:.2f}.pt") if cache_dir else None
        if cache_file is not None and cache_file.is_file():
            cached = torch.load(cache_file, map_location="cpu", weights_only=False)
            tiles.append(cached)
            continue

        coord_t1, _ = read_ply(p0, label_field="")
        coord_t2, gt = read_ply(p1, label_field=label_field)
        if gt is None:
            raise ValueError(f"Missing label field '{label_field}' in {p1}")

        t1_t = torch.from_numpy(coord_t1).float()
        t2_t = torch.from_numpy(coord_t2).float()
        b1 = torch.zeros(t1_t.shape[0], dtype=torch.long)
        b2 = torch.zeros(t2_t.shape[0], dtype=torch.long)

        sub_t1_t, _, _ = grid_subsample(t1_t, None, b1, first_subsampling)
        sub_t2_t, _, _ = grid_subsample(t2_t, None, b2, first_subsampling)

        raw_tree = cKDTree(coord_t2)
        _, nn_idx = raw_tree.query(sub_t2_t.numpy(), k=1, workers=-1)
        sub_gt = gt[nn_idx].astype(np.int64)

        tile_entry = {
            "name": tile_name,
            "coord_t1": sub_t1_t.numpy().astype(np.float32),
            "coord_t2": sub_t2_t.numpy().astype(np.float32),
            "segment": sub_gt,
        }
        if cache_file is not None:
            torch.save(tile_entry, cache_file)
        tiles.append(tile_entry)

    return tiles


def compute_iris_class_probs_and_weights(
    tiles: List[Dict[str, np.ndarray]],
    radius: float = 50.0,
    num_classes: int = 7,
    ignore_index: int = -100,
) -> Tuple[List[Tuple[int, np.ndarray, np.ndarray]], np.ndarray, torch.Tensor]:
    """Build Iris's 5.0 m thinned candidate centers (`radius / 10`) and sqrt(mean / count) weights.

    Mirrors `Urb3DSimulPairCylinder._prepare_centers()` in IdeGelis/torch-points3d-SiameseKPConv.
    Returns:
        candidate_pools: list per class of (tile_idx, xy_centers)
        class_probs: (num_classes,) float64 sampling probabilities summing to 1
        loss_weights: (num_classes,) float32 class weights for CrossEntropyLoss
    """
    center_grid = max(radius / 10.0, 1.0)  # 5.0 m when radius = 50 m
    per_class_xy: Dict[int, List[Tuple[int, np.ndarray]]] = {c: [] for c in range(num_classes)}
    counts = np.zeros(num_classes, dtype=np.float64)

    for ti, t in enumerate(tiles):
        c2 = torch.from_numpy(t["coord_t2"]).float()
        b2 = torch.zeros(c2.shape[0], dtype=torch.long)
        sub_c2, _, _ = grid_subsample(c2, None, b2, center_grid)
        sub_xy = sub_c2.numpy()[:, :2]

        # Nearest label on the 1.0 m tile for each 5.0 m candidate center
        tree = cKDTree(t["coord_t2"])
        _, nn_idx = tree.query(sub_c2.numpy(), k=1, workers=-1)
        sub_lbl = t["segment"][nn_idx]

        for c in range(num_classes):
            mask = sub_lbl == c
            if mask.any():
                pts = sub_xy[mask]
                per_class_xy[c].append((ti, pts))
                counts[c] += pts.shape[0]

    present = counts > 0
    raw_w = np.zeros(num_classes, dtype=np.float64)
    if present.any():
        mean_cnt = counts[present].mean()
        raw_w[present] = np.sqrt(mean_cnt / counts[present])

    class_probs = raw_w / np.maximum(raw_w.sum(), 1e-12)
    # Match Iris's `self.weight_classes = torch.from_numpy(self._label_counts)` (sum = 1)
    # Rescale by num_classes so loss magnitude is intuitive (mean weight = 1.0)
    loss_weights = np.ones(num_classes, dtype=np.float32)
    if present.any():
        loss_weights[present] = (class_probs[present] * present.sum()).astype(np.float32)

    return per_class_xy, class_probs, torch.from_numpy(loss_weights)


class CylinderPairDataset(Dataset):
    """Iris-faithful class-balanced 50 m cylinder pair dataset with rich geometric augmentations."""

    def __init__(
        self,
        tiles: List[Dict[str, np.ndarray]],
        per_class_xy: Dict[int, List[Tuple[int, np.ndarray]]],
        class_probs: np.ndarray,
        cylinders_per_epoch: int,
        radius: float = 50.0,
        num_classes: int = 7,
        class_balanced: bool = True,
        augment: bool = True,
        jitter_std: float = 0.01,
        jitter_clip: float = 0.05,
        random_flip: bool = True,
        scale_range: Tuple[float, float] = (0.95, 1.05),
        point_dropout: float = 0.05,
        seed: int = 42,
    ):
        self.tiles = tiles
        self.per_class_xy = per_class_xy
        self.class_probs = class_probs
        self.cylinders_per_epoch = cylinders_per_epoch
        self.radius = radius
        self.num_classes = num_classes
        self.class_balanced = class_balanced
        self.augment = augment
        self.jitter_std = jitter_std
        self.jitter_clip = jitter_clip
        self.random_flip = random_flip
        self.scale_range = scale_range
        self.point_dropout = point_dropout
        self.rng = np.random.default_rng(seed)

        self.trees_t1 = [cKDTree(t["coord_t1"][:, :2]) for t in tiles]
        self.trees_t2 = [cKDTree(t["coord_t2"][:, :2]) for t in tiles]

        # Flatten per-class candidate pools into arrays for fast O(1) uniform draw within a class
        self.flat_pools: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for c, entries in per_class_xy.items():
            if entries:
                tile_ids = np.concatenate([np.full(xy.shape[0], ti, dtype=np.int64) for ti, xy in entries])
                xys = np.concatenate([xy for _, xy in entries], axis=0)
                self.flat_pools[c] = (tile_ids, xys)

        self.available_classes = np.array(sorted(self.flat_pools.keys()), dtype=np.int64)
        p = np.array([class_probs[c] for c in self.available_classes], dtype=np.float64)
        self.available_probs = p / np.maximum(p.sum(), 1e-12)

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.cylinders_per_epoch

    def _sample_center(self) -> Tuple[int, np.ndarray]:
        if self.class_balanced and self.available_classes.size > 0:
            cls = int(self.rng.choice(self.available_classes, p=self.available_probs))
            tile_ids, xys = self.flat_pools[cls]
            k = int(self.rng.integers(0, tile_ids.shape[0]))
            # Small random XY offset (+/- 5 m) so centers aren't locked to the 5 m grid
            jitter_xy = self.rng.uniform(-5.0, 5.0, size=(2,)).astype(np.float32)
            return int(tile_ids[k]), xys[k] + jitter_xy
        ti = int(self.rng.integers(0, len(self.tiles)))
        pt_idx = int(self.rng.integers(0, self.tiles[ti]["coord_t2"].shape[0]))
        return ti, self.tiles[ti]["coord_t2"][pt_idx, :2]

    def __getitem__(self, _: int) -> Dict[str, torch.Tensor]:
        for _attempt in range(15):
            ti, center_xy = self._sample_center()
            idx2 = np.asarray(self.trees_t2[ti].query_ball_point(center_xy, r=self.radius), dtype=np.int64)
            idx1 = np.asarray(self.trees_t1[ti].query_ball_point(center_xy, r=self.radius), dtype=np.int64)
            if idx2.size >= 16 and idx1.size >= 16:
                break

        p1 = self.tiles[ti]["coord_t1"][idx1].copy()
        p2 = self.tiles[ti]["coord_t2"][idx2].copy()
        seg = self.tiles[ti]["segment"][idx2].copy()

        # Joint-min normalization (matches Pair.normalise(): preserves metres & alignment)
        joint_min = np.minimum(p1.min(axis=0), p2.min(axis=0))
        p1 -= joint_min
        p2 -= joint_min

        if self.augment:
            # 1. Random Z-axis rotation [0, 2*pi] (identical on Date 1 & Date 2)
            angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rot = np.array([[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            p1 = p1 @ rot.T
            p2 = p2 @ rot.T

            # 2. Random horizontal X / Y mirror flips (identical on Date 1 & Date 2)
            if self.random_flip:
                if self.rng.random() < 0.5:
                    p1[:, 0] = -p1[:, 0]
                    p2[:, 0] = -p2[:, 0]
                if self.rng.random() < 0.5:
                    p1[:, 1] = -p1[:, 1]
                    p2[:, 1] = -p2[:, 1]

            # 3. Mild isotropic scaling (identical on Date 1 & Date 2)
            if self.scale_range is not None and self.scale_range[0] < self.scale_range[1]:
                scale = float(self.rng.uniform(self.scale_range[0], self.scale_range[1]))
                p1 *= scale
                p2 *= scale

            # Re-shift to non-negative joint local frame
            joint_min2 = np.minimum(p1.min(axis=0), p2.min(axis=0))
            p1 -= joint_min2
            p2 -= joint_min2

            # 4. Small Gaussian coordinate jitter (independent per date, mimics LiDAR noise)
            if self.jitter_std > 0:
                j1 = np.clip(self.rng.normal(0.0, self.jitter_std, size=p1.shape), -self.jitter_clip, self.jitter_clip)
                j2 = np.clip(self.rng.normal(0.0, self.jitter_std, size=p2.shape), -self.jitter_clip, self.jitter_clip)
                p1 += j1.astype(np.float32)
                p2 += j2.astype(np.float32)

            # 5. Mild random point dropout (improves robustness to point density variation)
            if self.point_dropout > 0:
                keep_prob = 1.0 - float(self.rng.uniform(0.0, self.point_dropout))
                m1 = self.rng.random(p1.shape[0]) < keep_prob
                m2 = self.rng.random(p2.shape[0]) < keep_prob
                if m1.sum() >= 16:
                    p1 = p1[m1]
                if m2.sum() >= 16:
                    p2 = p2[m2]
                    seg = seg[m2]

        return {
            "coord": torch.from_numpy(p2).float(),
            "feat": torch.ones((p2.shape[0], 1), dtype=torch.float32),
            "coord_t1": torch.from_numpy(p1).float(),
            "feat_t1": torch.ones((p1.shape[0], 1), dtype=torch.float32),
            "segment": torch.from_numpy(seg).long(),
        }


def collate_pointcept_pairs(samples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Pack a list of cylinder pairs into Pointcept's `offset` / `offset_t1` batch dict."""
    coord = torch.cat([s["coord"] for s in samples], dim=0)
    feat = torch.cat([s["feat"] for s in samples], dim=0)
    coord_t1 = torch.cat([s["coord_t1"] for s in samples], dim=0)
    feat_t1 = torch.cat([s["feat_t1"] for s in samples], dim=0)
    segment = torch.cat([s["segment"] for s in samples], dim=0)

    offset = torch.cumsum(torch.tensor([s["coord"].shape[0] for s in samples], dtype=torch.long), dim=0)
    offset_t1 = torch.cumsum(torch.tensor([s["coord_t1"].shape[0] for s in samples], dtype=torch.long), dim=0)

    return {
        "coord": coord,
        "feat": feat,
        "offset": offset,
        "coord_t1": coord_t1,
        "feat_t1": feat_t1,
        "offset_t1": offset_t1,
        "segment": segment,
    }


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def update_bn_momentum(model: nn.Module, step: int, init_m: float = 0.02, decay: float = 0.9, decay_step: int = 1000, clip: float = 0.01) -> None:
    """Step-decay BatchNorm1d momentum matching `defaultUrb3D.yaml` bn_scheduler."""
    m = max(init_m * (decay ** (step // max(decay_step, 1))), clip)
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm1d):
            mod.momentum = m


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float = 100.0,
    grad_accum_steps: int = 1,
    global_step: int = 0,
    bn_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[float, int]:
    model.train()
    total_loss = 0.0
    num_batches = 0
    grad_accum_steps = max(int(grad_accum_steps), 1)
    optimizer.zero_grad(set_to_none=True)

    for step_idx, batch in enumerate(loader, start=1):
        batch = move_batch_to_device(batch, device)
        logits = model(batch)
        raw_loss = criterion(logits, batch["segment"])
        loss = raw_loss / grad_accum_steps
        loss.backward()

        total_loss += float(raw_loss.item())
        num_batches += 1

        if step_idx % grad_accum_steps == 0 or step_idx == len(loader):
            if grad_clip and grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if bn_cfg:
                update_bn_momentum(
                    model,
                    step=global_step,
                    init_m=float(bn_cfg.get("bn_momentum", 0.02)),
                    decay=float(bn_cfg.get("bn_decay", 0.9)),
                    decay_step=int(bn_cfg.get("decay_step", 1000)),
                    clip=float(bn_cfg.get("bn_clip", 0.01)),
                )

    return total_loss / max(num_batches, 1), global_step


@torch.no_grad()
def evaluate_full_val_tiles(
    model: SiameseKPConv,
    val_tiles: List[Dict[str, np.ndarray]],
    criterion: nn.Module,
    device: torch.device,
    cylinder_radius: float = 50.0,
    stride: float = 40.0,
    batch_size: int = 8,
    num_classes: int = 7,
    ignore_index: int = -100,
) -> Tuple[float, Dict[str, float]]:
    """Deterministic validation over ALL points of all Val tiles (overlapping 50 m cylinders + mean_logits)."""
    model.eval()
    total_cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_loss = 0.0
    total_pts = 0

    for t in val_tiles:
        # Tiles are already 1.0 m subsampled, so skip re-subsampling by using stride grid directly
        pred_sub, logits_sub = predict_tile_pair(
            model=model,
            coord_t1_raw=t["coord_t1"],
            coord_t2_raw=t["coord_t2"],
            first_subsampling=0.0,  # Already 1.0 m subsampled!
            cylinder_radius=cylinder_radius,
            stride=stride,
            batch_size=batch_size,
            project_to_full_resolution=False,
        )
        gt = t["segment"]
        logits_t = torch.from_numpy(logits_sub).to(device)
        gt_t = torch.from_numpy(gt).to(device)
        tile_loss = float(criterion(logits_t, gt_t).item())
        n_pts = gt.shape[0]
        total_loss += tile_loss * n_pts
        total_pts += n_pts

        total_cm += compute_confusion_matrix(pred_sub, gt, num_classes=num_classes, ignore_index=ignore_index)

    metrics = summarize_metrics(total_cm)
    return total_loss / max(total_pts, 1), metrics


def run_training(cfg: Dict[str, Any], resume_path: Optional[str] = None) -> None:
    exp = cfg.get("experiment", {})
    tcfg = cfg.get("training", {})
    mcfg = cfg.get("model_cfg", {})
    dcfg = cfg.get("data_cfg", {}).get("dataset", {})

    seed = int(exp.get("seed", 42))
    set_seed(seed)

    req_dev = exp.get("device", "cuda")
    device = torch.device(req_dev if (req_dev == "cpu" or torch.cuda.is_available()) else "cpu")
    out_dir = Path(exp.get("output_dir", "runs/siamesekpconv"))
    out_dir.mkdir(parents=True, exist_ok=True)

    num_classes = int(dcfg.get("num_classes", 7))
    ignore_index = int(dcfg.get("ignore_index", -100))
    first_sub = float(dcfg.get("preprocessing", {}).get("first_subsampling", 1.0))
    radius = float(dcfg.get("preprocessing", {}).get("cylinder_radius", 50.0))
    label_field = dcfg.get("label_field", "label_ch")

    paths = dcfg.get("paths", {})
    root_dir = Path(paths.get("root_dir", ""))
    train_dir = root_dir / paths.get("train_split", "Train")
    val_dir = root_dir / paths.get("val_split", "Val")
    cache_dir = Path(paths["cache_dir"]) if paths.get("cache_dir") else None

    print(f"[train.py] Device: {device} | Seed: {seed} | Output: {out_dir}")
    print(f"[train.py] Loading & caching Train ({train_dir}) and Val ({val_dir}) at {first_sub} m ...")
    train_tiles = load_or_cache_split(train_dir, cache_dir, "train", first_sub, label_field)
    val_tiles = load_or_cache_split(val_dir, cache_dir, "val", first_sub, label_field)
    print(f"[train.py] Loaded {len(train_tiles)} train tiles and {len(val_tiles)} val tiles.")

    per_class_xy, class_probs, iris_weights = compute_iris_class_probs_and_weights(
        train_tiles, radius=radius, num_classes=num_classes, ignore_index=ignore_index
    )
    print(f"[train.py] Iris sqrt sampling probs: {[round(float(p), 3) for p in class_probs]}")

    epochs = int(tcfg.get("epochs", 150))
    cyl_per_epoch = int(tcfg.get("cylinders_per_epoch", 1500))
    batch_size = int(tcfg.get("batch_size", 8))
    grad_accum = int(tcfg.get("grad_accum_steps", 1))
    num_workers = int(tcfg.get("num_workers", 4))
    early_stop = int(tcfg.get("early_stop_patience", 40))
    save_every = bool(tcfg.get("save_every_epoch", True))
    val_stride = float(tcfg.get("val_stride", 40.0))

    aug_cfg = dcfg.get("augmentation", {})
    train_ds = CylinderPairDataset(
        tiles=train_tiles,
        per_class_xy=per_class_xy,
        class_probs=class_probs,
        cylinders_per_epoch=cyl_per_epoch,
        radius=radius,
        num_classes=num_classes,
        class_balanced=bool(dcfg.get("sampling", {}).get("class_balanced_cylinders", True)),
        augment=bool(aug_cfg.get("enabled", True)),
        jitter_std=float(aug_cfg.get("gaussian_jitter", {}).get("std", 0.01)),
        jitter_clip=float(aug_cfg.get("gaussian_jitter", {}).get("clip", 0.05)),
        random_flip=bool(aug_cfg.get("random_flip", True)),
        scale_range=tuple(aug_cfg.get("scale_range", (0.95, 1.05))),
        point_dropout=float(aug_cfg.get("point_dropout", 0.05)),
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_pointcept_pairs,
        worker_init_fn=_worker_init_fn,
        persistent_workers=(num_workers > 0),
    )

    model = SiameseKPConv.from_config(mcfg) if mcfg else SiameseKPConv(num_classes=num_classes, n_kernel_points=25)
    model.to(device)

    loss_cfg = tcfg.get("loss", {})
    class_weights = iris_weights.to(device) if bool(loss_cfg.get("use_class_weights", True)) else None
    if class_weights is not None:
        print(f"[train.py] Loss class weights: {[round(float(w), 3) for w in class_weights.cpu()]}")
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index, label_smoothing=label_smoothing)

    opt_cfg = tcfg.get("optimizer", {})
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(opt_cfg.get("lr", 0.01)),
        momentum=float(opt_cfg.get("momentum", 0.98)),
        weight_decay=float(opt_cfg.get("weight_decay", 1e-3)),
    )
    grad_clip = float(opt_cfg.get("grad_clip", 100.0))

    sched_cfg = tcfg.get("lr_scheduler", {})
    sched_name = sched_cfg.get("name", "CosineAnnealingLR")
    if sched_name == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=float(sched_cfg.get("eta_min", 1e-4)),
        )
    else:
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=float(sched_cfg.get("gamma", 0.9885)),
        )

    bn_cfg = tcfg.get("bn_scheduler", {"bn_momentum": 0.02, "bn_decay": 0.9, "decay_step": 1000, "bn_clip": 0.01})

    start_epoch = 1
    global_step = 0
    best_miou_ch = -1.0
    epochs_no_improve = 0

    if resume_path and Path(resume_path).is_file():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_miou_ch = float(ckpt.get("best_miou_ch", -1.0))
        print(f"[train.py] Resumed from {resume_path} (next epoch={start_epoch}, best_miou_ch={best_miou_ch:.2f}%)")

    log_csv = out_dir / "training_log.csv"
    write_header = not log_csv.is_file() or start_epoch == 1
    if write_header:
        with open(log_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "lr", "train_loss", "val_loss", "val_mIoU_change", "val_mIoU_all", "epoch_sec"])

    print(
        f"[train.py] Starting training: {epochs} epochs x {cyl_per_epoch} cyl/epoch | "
        f"batch_size={batch_size} (accum={grad_accum}) | scheduler={sched_name}\n"
    )

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        train_loss, global_step = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            grad_clip=grad_clip,
            grad_accum_steps=grad_accum,
            global_step=global_step,
            bn_cfg=bn_cfg,
        )
        val_loss, val_metrics = evaluate_full_val_tiles(
            model,
            val_tiles,
            criterion,
            device,
            cylinder_radius=radius,
            stride=val_stride,
            batch_size=batch_size,
            num_classes=num_classes,
            ignore_index=ignore_index,
        )
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        dt = time.time() - t0

        miou_ch = val_metrics["mIoU_change_classes"]
        miou_all = val_metrics["mIoU_all_classes"]
        marker = " *BEST*" if miou_ch > best_miou_ch else ""
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | lr={cur_lr:.5f} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_mIoU_ch={miou_ch:.2f}% | val_mIoU_all={miou_all:.2f}% ({dt:.1f}s){marker}"
        )

        with open(log_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{cur_lr:.6f}", f"{train_loss:.5f}", f"{val_loss:.5f}", f"{miou_ch:.3f}", f"{miou_all:.3f}", f"{dt:.1f}"])

        state_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_miou_ch": max(best_miou_ch, miou_ch),
            "val_metrics": val_metrics,
            "seed": seed,
        }

        if save_every:
            torch.save(state_payload, out_dir / "latest.pt")

        if miou_ch > best_miou_ch:
            best_miou_ch = miou_ch
            epochs_no_improve = 0
            torch.save(state_payload, out_dir / "best_miou_ch.pt")
            per_cls = " ".join(
                f"c{c}:{v:.1f}%" for c, v in enumerate(val_metrics["per_class_iou"])
            )
            print(f"           per-class val IoU: {per_cls}")
        else:
            epochs_no_improve += 1

        if early_stop > 0 and epochs_no_improve >= early_stop:
            print(f"[train.py] Early stopping triggered after {early_stop} epochs without val mIoU_change improvement.")
            break

    print(f"\n[train.py] Training finished. Best val mIoU_change: {best_miou_ch:.2f}% | Checkpoints in: {out_dir}")


def load_full_config(args: argparse.Namespace) -> Dict[str, Any]:
    import yaml

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    inc = cfg.get("includes", {})
    if inc.get("model_config") and Path(inc["model_config"]).is_file():
        with open(inc["model_config"], "r") as mf:
            cfg["model_cfg"] = yaml.safe_load(mf)
    if inc.get("data_config") and Path(inc["data_config"]).is_file():
        with open(inc["data_config"], "r") as df:
            cfg["data_cfg"] = yaml.safe_load(df)

    cfg.setdefault("experiment", {})
    cfg.setdefault("training", {})
    cfg.setdefault("data_cfg", {}).setdefault("dataset", {}).setdefault("paths", {})

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.cylinders_per_epoch is not None:
        cfg["training"]["cylinders_per_epoch"] = args.cylinders_per_epoch
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    if args.device is not None:
        cfg["experiment"]["device"] = args.device
    if args.output_dir is not None:
        cfg["experiment"]["output_dir"] = args.output_dir
    if args.data_root is not None:
        cfg["data_cfg"]["dataset"]["paths"]["root_dir"] = args.data_root
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train plain-PyTorch Siamese KPConv from scratch.")
    parser.add_argument("--config", type=str, required=True, help="Path to train_colab.yaml or train_cluster.yaml")
    parser.add_argument("--resume", type=str, default=None, help="Path to latest.pt checkpoint to resume from")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs")
    parser.add_argument("--cylinders-per-epoch", type=int, default=None, help="Override training.cylinders_per_epoch")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training.batch_size")
    parser.add_argument("--seed", type=int, default=None, help="Override experiment.seed")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda or cpu)")
    parser.add_argument("--output-dir", type=str, default=None, help="Override experiment.output_dir")
    parser.add_argument("--data-root", type=str, default=None, help="Override dataset root_dir")
    args = parser.parse_args()

    cfg = load_full_config(args)
    run_training(cfg, resume_path=args.resume)


if __name__ == "__main__":
    main()
