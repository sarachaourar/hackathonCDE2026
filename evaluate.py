"""Score a Siamese KPConv checkpoint on the Urb3DCD-V2 test tiles (ours or Iris's torch-points3d format).

    python evaluate.py --checkpoint runs/seed0/best_miou_ch.pt --test_dir <.../1-Lidar05/Test> --out runs/seed0/test

Writes metrics.json (per-class IoU, mIoU over the 6 change classes and over all 7, at 1 m and full resolution)
and one <tile>.npy per test tile (labels for every point of pointCloud1.ply, file order).
Iris repo correspondence: eval_SiamKPConv.py + conf/evalSiamKPConv.yaml (full_res: True).
"""
import argparse, json, os, time
import numpy as np
import torch

from siamese_kpconv import SiameseKPConv
from urb3dcd import find_pairs, TilePair, predict_tile, to_full_resolution, confusion, summarize, NUM_CLASSES

CLASS_NAMES = ["unchanged", "new building", "demolition", "new vegetation",
               "vegetation growth", "missing vegetation", "mobile object"]


def load_model(path, device, weight_name="best_miou_ch", first_subsampling=1.0):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "models" in ck:              # Iris / torch-points3d checkpoint
        sd = ck["models"].get(weight_name, ck["models"]["latest"])
    elif isinstance(ck, dict) and "state_dict" in ck:        # our train.py checkpoints
        sd = ck["state_dict"]
    else:
        sd = ck
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model = SiameseKPConv(num_classes=sd["FC_layer.Class.weight"].shape[0], first_subsampling=first_subsampling)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def evaluate(model, test_dir, out_dir, device, batch_size=8, first_subsampling=1.0, radius=50.0):
    os.makedirs(out_dir, exist_ok=True)
    cm_sub = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    cm_full = np.zeros_like(cm_sub)
    t0 = time.time()
    for name, p0, p1 in find_pairs(test_dir):
        print(name)
        tile = TilePair(p0, p1, first_subsampling)
        pred, votes = predict_tile(model, tile, radius=radius, batch_size=batch_size, device=device)
        has = votes > 0
        cm_sub += confusion(pred[has], tile.labels1[has])
        full = to_full_resolution(tile, pred, votes)
        cm_full += confusion(full, tile.full_labels1)
        np.save(os.path.join(out_dir, f"{name}.npy"), full.astype(np.int64))
    res = {"minutes": (time.time() - t0) / 60}
    for key, cm in [("subsampled_1m", cm_sub), ("full_resolution", cm_full)]:
        iou, miou_ch, miou_all, macc = summarize(cm, CLASS_NAMES)
        res[key] = dict(miou_ch=miou_ch, miou_all=miou_all, mean_class_acc=macc,
                        iou=dict(zip(CLASS_NAMES, [float(v) for v in iou])), confusion=cm.tolist())
        print(f"{key}: mIoU_ch {miou_ch:.2f} % | mIoU all {miou_all:.2f} %")
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--test_dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--weight_name", default="best_miou_ch")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    model = load_model(a.checkpoint, a.device, a.weight_name)
    evaluate(model, a.test_dir, a.out, a.device, a.batch_size)


if __name__ == "__main__":
    main()
