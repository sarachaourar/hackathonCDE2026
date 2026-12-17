"""CLI inference script for plain-PyTorch Siamese KPConv (Group A).

Supports two modes:
  1. Single tile pair (quick test on raw PLY files before Group E's loader arrives):
       python kpconv-pytorch/infer.py \
         --checkpoint iris_weights/SiameseKPConv.pt \
         --t1 path/to/pointCloud0.ply \
         --t2 path/to/pointCloud1.ply \
         --output-dir predictions/test_run
  2. Config / directory mode (full test split, saves one <tile>.npy per tile for Group D):
       python kpconv-pytorch/infer.py --config configs/eval_inference.yaml

Also exposes `load_model_for_inference()` and `predict_tile_pair()` so Group E
can call Group A's model directly on MultiChange3D scenes at the Wed 12:00 hand-off.
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree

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

from kpconv_pytorch.siamese_kpconv import SiameseKPConv
from kpconv_pytorch.spatial_ops import grid_subsample
from kpconv_pytorch.weight_loader import load_original_weights

URB3DCD_CLASS_NAMES = {
    0: "unchanged",
    1: "new_building",
    2: "demolition",
    3: "new_vegetation",
    4: "vegetation_growth",
    5: "missing_vegetation",
    6: "mobile_objects",
}


def read_ply(
    path: Path,
    label_field: str = "label_ch",
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Read XYZ coordinates and optional change labels from a PLY file.

    Handles both Urb3DCD-V2 (element name 'params') and standard PLYs ('vertex').
    """
    from plyfile import PlyData

    ply = PlyData.read(str(path))
    element_names = [e.name for e in ply.elements]
    if "params" in element_names:
        elem = ply["params"]
    elif "vertex" in element_names:
        elem = ply["vertex"]
    else:
        elem = ply.elements[0]

    data = elem.data
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)

    labels = None
    if label_field and label_field in data.dtype.names:
        labels = np.asarray(data[label_field], dtype=np.int64)
    return xyz, labels


def build_cylinder_centers(xy: np.ndarray, radius: float, stride: float) -> np.ndarray:
    """Create a grid of XY cylinder centers covering all points in `xy`."""
    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)
    xs = np.arange(min_xy[0] + stride * 0.5, max_xy[0] + stride, stride)
    ys = np.arange(min_xy[1] + stride * 0.5, max_xy[1] + stride, stride)
    if xs.size == 0:
        xs = np.array([(min_xy[0] + max_xy[0]) * 0.5])
    if ys.size == 0:
        ys = np.array([(min_xy[1] + max_xy[1]) * 0.5])
    gx, gy = np.meshgrid(xs, ys)
    grid_centers = np.stack([gx.ravel(), gy.ravel()], axis=1)

    # Keep only centers that have at least one Date-2 point within `radius`
    tree = cKDTree(xy)
    counts = tree.query_ball_point(grid_centers, r=radius, return_length=True)
    centers = grid_centers[counts > 0]

    # Guarantee 100% point coverage (add centers on any uncovered straggler points)
    if centers.shape[0] == 0:
        return np.mean(xy, axis=0, keepdims=True)
    center_tree = cKDTree(centers)
    dists, _ = center_tree.query(xy, k=1)
    uncovered = np.where(dists > radius)[0]
    extra: List[np.ndarray] = []
    if uncovered.size > 0:
        rem = set(uncovered.tolist())
        while rem:
            idx = next(iter(rem))
            c = xy[idx]
            extra.append(c)
            covered_now = tree.query_ball_point(c, r=radius)
            rem.difference_update(covered_now)
        centers = np.vstack([centers, np.asarray(extra)])
    return centers


def load_model_for_inference(
    checkpoint_path: str,
    device: str = "cuda",
    num_classes: int = 7,
    n_kernel_points: int = 25,
    weight_key: str = "best_miou_ch",
    is_original_tp3d_checkpoint: bool = True,
    strict: bool = True,
) -> SiameseKPConv:
    """Instantiate SiameseKPConv, load weights (read-only), and set eval mode."""
    model = SiameseKPConv(num_classes=num_classes, n_kernel_points=n_kernel_points)
    if is_original_tp3d_checkpoint:
        load_original_weights(model, checkpoint_path, weight_key=weight_key, strict=strict)
    else:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        model.load_state_dict(state, strict=strict)

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model.to(dev)
    model.eval()
    return model


@torch.no_grad()
def predict_tile_pair(
    model: SiameseKPConv,
    coord_t1_raw: np.ndarray,
    coord_t2_raw: np.ndarray,
    first_subsampling: float = 1.0,
    cylinder_radius: float = 50.0,
    stride: float = 40.0,
    batch_size: int = 4,
    project_to_full_resolution: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run cylinder-based Siamese KPConv inference on a raw (Date 1, Date 2) tile pair.

    Returns:
        pred_full: (N_t2_raw,) int64 predicted class labels in exact raw Date-2 point order.
        logits_sub: (N_t2_sub, num_classes) float32 averaged logits on the 1.0 m subsampled cloud.
    """
    device = next(model.parameters()).device
    num_classes = model.num_classes

    # 1. Offline 1.0 m grid subsampling (skip if first_subsampling <= 0, i.e. already subsampled)
    if first_subsampling and first_subsampling > 0:
        t1_t = torch.from_numpy(coord_t1_raw).float()
        t2_t = torch.from_numpy(coord_t2_raw).float()
        b1 = torch.zeros(t1_t.shape[0], dtype=torch.long)
        b2 = torch.zeros(t2_t.shape[0], dtype=torch.long)

        sub_t1_t, _, _ = grid_subsample(t1_t, None, b1, first_subsampling)
        sub_t2_t, _, _ = grid_subsample(t2_t, None, b2, first_subsampling)

        sub_t1 = sub_t1_t.numpy()
        sub_t2 = sub_t2_t.numpy()
    else:
        sub_t1 = np.asarray(coord_t1_raw, dtype=np.float32)
        sub_t2 = np.asarray(coord_t2_raw, dtype=np.float32)

    # 2. Extract overlapping 50 m XY cylinders
    centers = build_cylinder_centers(sub_t2[:, :2], radius=cylinder_radius, stride=stride)
    tree_t1 = cKDTree(sub_t1[:, :2])
    tree_t2 = cKDTree(sub_t2[:, :2])

    cylinders: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for c in centers:
        idx2 = np.asarray(tree_t2.query_ball_point(c, r=cylinder_radius), dtype=np.int64)
        idx1 = np.asarray(tree_t1.query_ball_point(c, r=cylinder_radius), dtype=np.int64)
        if idx2.size < 4 or idx1.size < 4:
            continue
        p1 = sub_t1[idx1]
        p2 = sub_t2[idx2]
        # Joint-min normalization (matches Pair.normalise(): preserves metres & alignment)
        joint_min = np.minimum(p1.min(axis=0), p2.min(axis=0))
        cylinders.append((p1 - joint_min, p2 - joint_min, idx2))

    # 3. Batched forward pass + mean_logits voting across overlapping cylinders
    logit_sum = np.zeros((sub_t2.shape[0], num_classes), dtype=np.float32)
    vote_count = np.zeros((sub_t2.shape[0],), dtype=np.int32)

    for start in range(0, len(cylinders), batch_size):
        chunk = cylinders[start : start + batch_size]
        p1_list, p2_list, idx2_list = zip(*chunk)

        coord_t1 = torch.from_numpy(np.concatenate(p1_list, axis=0)).to(device=device, dtype=torch.float32)
        coord_t2 = torch.from_numpy(np.concatenate(p2_list, axis=0)).to(device=device, dtype=torch.float32)
        offset_t1 = torch.tensor(np.cumsum([p.shape[0] for p in p1_list]), device=device, dtype=torch.long)
        offset_t2 = torch.tensor(np.cumsum([p.shape[0] for p in p2_list]), device=device, dtype=torch.long)

        data_dict = {
            "coord": coord_t2,
            "feat": torch.ones((coord_t2.shape[0], 1), device=device, dtype=torch.float32),
            "offset": offset_t2,
            "coord_t1": coord_t1,
            "feat_t1": torch.ones((coord_t1.shape[0], 1), device=device, dtype=torch.float32),
            "offset_t1": offset_t1,
        }

        logits = model(data_dict).detach().cpu().numpy()

        cursor = 0
        for idx2 in idx2_list:
            n = idx2.shape[0]
            logit_sum[idx2] += logits[cursor : cursor + n]
            vote_count[idx2] += 1
            cursor += n

    # Average logits and take argmax
    denom = np.maximum(vote_count, 1)[:, None].astype(np.float32)
    logits_sub = logit_sum / denom
    pred_sub = np.argmax(logits_sub, axis=1).astype(np.int64)

    # 4. Project back to full-resolution raw Date-2 PLY point order via 1-NN
    if project_to_full_resolution:
        sub_tree = cKDTree(sub_t2)
        _, nn_idx = sub_tree.query(coord_t2_raw, k=1, workers=-1)
        pred_full = pred_sub[nn_idx].astype(np.int64)
    else:
        pred_full = pred_sub

    return pred_full, logits_sub


def compute_confusion_matrix(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 7,
    ignore_index: int = -100,
) -> np.ndarray:
    """Compute a (num_classes, num_classes) confusion matrix."""
    mask = (targets != ignore_index) & (targets >= 0) & (targets < num_classes)
    p = preds[mask]
    t = targets[mask]
    cm = np.bincount(num_classes * t + p, minlength=num_classes ** 2)
    return cm.reshape((num_classes, num_classes))


def summarize_metrics(cm: np.ndarray) -> Dict[str, float]:
    """Compute per-class IoU, mIoU over change classes (1..C-1), and mIoU over all classes (0..C-1)."""
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1.0), np.nan)

    miou_all = float(np.nanmean(iou) * 100.0)
    miou_change = float(np.nanmean(iou[1:]) * 100.0)
    return {
        "mIoU_change_classes": miou_change,
        "mIoU_all_classes": miou_all,
        "per_class_iou": [float(x * 100.0) if np.isfinite(x) else float("nan") for x in iou],
    }


def discover_tile_pairs(split_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Find (tile_name, t1_ply, t2_ply) pairs inside an Urb3DCD split directory.

    Supports both:
      - Subfolder layout: split_dir/<tile_id>/pointCloud0.ply & pointCloud1.ply
      - Flat layout: split_dir/*_t1.ply & *_t2.ply (or *pointCloud0*.ply & *pointCloud1*.ply)
    """
    pairs: List[Tuple[str, Path, Path]] = []

    # Case 1: Urb3DCD standard layout: one folder per tile with pointCloud0.ply & pointCloud1.ply
    for sub in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        p0 = sub / "pointCloud0.ply"
        p1 = sub / "pointCloud1.ply"
        if p0.is_file() and p1.is_file():
            pairs.append((sub.name, p0, p1))
    if pairs:
        return pairs

    # Case 2: Flat directory with *0.ply / *1.ply or *_t1.ply / *_t2.ply
    for p0 in sorted(split_dir.glob("*.ply")):
        name = p0.name
        cand = None
        if "pointCloud0" in name:
            cand = p0.with_name(name.replace("pointCloud0", "pointCloud1"))
            tile_id = name.replace("pointCloud0", "").replace(".ply", "").strip("_-") or p0.stem
        elif "_t1." in name:
            cand = p0.with_name(name.replace("_t1.", "_t2."))
            tile_id = name.split("_t1.")[0]
        if cand is not None and cand.is_file():
            pairs.append((tile_id, p0, cand))

    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Siamese KPConv inference on raw PLY tile pairs.")
    parser.add_argument("--config", type=str, default=None, help="Path to eval_inference.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to SiameseKPConv.pt or best_miou_ch.pt")
    parser.add_argument("--retrained", action="store_true", help="Load a checkpoint saved by train.py instead of an original torch-points3d checkpoint")
    parser.add_argument("--weight-key", type=str, default="best_miou_ch", help="Weight key in checkpoint['models']")
    parser.add_argument("--t1", type=str, default=None, help="Single Date-1 .ply file")
    parser.add_argument("--t2", type=str, default=None, help="Single Date-2 .ply file")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing test tile pairs")
    parser.add_argument("--output-dir", type=str, default="predictions/siamesekpconv", help="Where to save .npy predictions")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--batch-size", type=int, default=4, help="Cylinders per batch")
    parser.add_argument("--stride", type=float, default=40.0, help="Cylinder grid stride in metres (radius=50m)")
    parser.add_argument("--label-field", type=str, default="label_ch", help="PLY scalar field for GT labels")
    args = parser.parse_args()

    # Load optional YAML config
    ckpt_path = args.checkpoint
    out_dir = Path(args.output_dir)
    data_dir = Path(args.data_dir) if args.data_dir else None
    device = args.device
    batch_size = args.batch_size
    first_subsampling = 1.0
    cylinder_radius = 50.0
    num_classes = 7
    is_orig = True
    strict = True
    label_field = args.label_field

    if args.config:
        import yaml

        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)
        ckpt_path = ckpt_path or cfg.get("checkpoint", {}).get("path")
        is_orig = cfg.get("checkpoint", {}).get("is_original_tp3d_checkpoint", True)
        strict = cfg.get("checkpoint", {}).get("strict_load", True)
        device = cfg.get("experiment", {}).get("device", device)
        inf_cfg = cfg.get("inference", {})
        batch_size = inf_cfg.get("batch_size", batch_size)
        cylinder_radius = float(inf_cfg.get("cylinder_radius", cylinder_radius))
        if not args.output_dir or args.output_dir == "predictions/siamesekpconv":
            out_dir = Path(cfg.get("output", {}).get("predictions_dir", out_dir))

        data_cfg_path = cfg.get("includes", {}).get("data_config")
        if data_dir is None and data_cfg_path and Path(data_cfg_path).is_file():
            with open(data_cfg_path, "r") as df:
                dcfg = yaml.safe_load(df).get("dataset", {})
            first_subsampling = float(dcfg.get("preprocessing", {}).get("first_subsampling", 1.0))
            label_field = dcfg.get("label_field", label_field)
            num_classes = int(dcfg.get("num_classes", num_classes))
            root = Path(dcfg.get("paths", {}).get("root_dir", ""))
            split = inf_cfg.get("split", "test")
            split_sub = dcfg.get("paths", {}).get(f"{split}_split", split)
            candidate_dir = root / split_sub
            if candidate_dir.is_dir():
                data_dir = candidate_dir
            else:
                print(f"[infer.py] Warning: configured split directory does not exist: {candidate_dir}")
        elif data_dir is None and data_cfg_path:
            print(f"[infer.py] Warning: data_config file not found: {data_cfg_path}")

    if args.retrained:
        is_orig = False

    if not ckpt_path:
        raise ValueError("Provide --checkpoint or a --config with checkpoint.path")

    # Determine tile pairs
    if args.t1 and args.t2:
        tile_pairs = [(Path(args.t2).parent.name or Path(args.t2).stem, Path(args.t1), Path(args.t2))]
    elif data_dir is not None and data_dir.is_dir():
        tile_pairs = discover_tile_pairs(data_dir)
    else:
        raise ValueError("Provide either (--t1 and --t2) or --data-dir / valid config root_dir.")

    if not tile_pairs:
        raise FileNotFoundError(f"No (t1, t2) .ply tile pairs found in {data_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading SiameseKPConv weights from: {ckpt_path} (key={args.weight_key})")
    model = load_model_for_inference(
        checkpoint_path=ckpt_path,
        device=device,
        num_classes=num_classes,
        weight_key=args.weight_key,
        is_original_tp3d_checkpoint=is_orig,
        strict=strict,
    )
    print(f"Running on device: {next(model.parameters()).device} | {len(tile_pairs)} tile(s) found\n")

    total_cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    has_gt = False

    for tile_name, p0, p1 in tile_pairs:
        t0 = time.time()
        coord_t1, _ = read_ply(p0, label_field="")
        coord_t2, gt = read_ply(p1, label_field=label_field)

        pred_full, _ = predict_tile_pair(
            model=model,
            coord_t1_raw=coord_t1,
            coord_t2_raw=coord_t2,
            first_subsampling=first_subsampling,
            cylinder_radius=cylinder_radius,
            stride=args.stride,
            batch_size=batch_size,
            project_to_full_resolution=True,
        )

        save_path = out_dir / f"{tile_name}.npy"
        np.save(save_path, pred_full)
        dt = time.time() - t0

        msg = f"[{tile_name}] N_t1={coord_t1.shape[0]:,} N_t2={coord_t2.shape[0]:,} | saved {save_path.name} ({dt:.1f}s)"
        if gt is not None:
            has_gt = True
            cm = compute_confusion_matrix(pred_full, gt, num_classes=num_classes)
            total_cm += cm
            m = summarize_metrics(cm)
            msg += f" | mIoU_change={m['mIoU_change_classes']:.2f}% | mIoU_all={m['mIoU_all_classes']:.2f}%"
        print(msg)

    if has_gt:
        overall = summarize_metrics(total_cm)
        print("\n=== Overall Sanity-Check Metrics (confirm with Group D's official eval script) ===")
        print(f"  mIoU over 6 change classes (1..6): {overall['mIoU_change_classes']:.2f}%  (Iris TGRS 2024 ref: 80.12%)")
        print(f"  mIoU over all 7 classes    (0..6): {overall['mIoU_all_classes']:.2f}%")
        for c, val in enumerate(overall["per_class_iou"]):
            cname = URB3DCD_CLASS_NAMES.get(c, f"class_{c}")
            print(f"    class {c} ({cname:18s}): {val:.2f}%")


if __name__ == "__main__":
    main()
