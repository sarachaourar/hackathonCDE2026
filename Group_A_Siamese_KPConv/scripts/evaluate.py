"""Score a checkpoint (Siamese KPConv or Encoder Fusion, ours or Iris's) on the Urb3DCD-V2 test tiles.

    python Group_A_Siamese_KPConv/scripts/evaluate.py --checkpoint weights/SiameseKPConv.pt            # expect 80.68 % mIoU_ch
    python Group_A_Siamese_KPConv/scripts/evaluate.py --checkpoint weights/SiamEncFusionSkipKPConv.pt  # expect 85.85 %
    python Group_A_Siamese_KPConv/scripts/evaluate.py --checkpoint runs/siamese_kpconv_seed0/best_miou_ch.pt

The model is recognised from the checkpoint. Paths are relative to the repository root (works from any folder).
Prints per-class IoU next to the published values (results/published_iris.csv) and writes, in --out
(default results/<checkpoint name>): metrics.json and one <tile>.npy per test tile (labels for every point of
pointCloud1.ply, file order).
--loader group_e scores group E's 1 m tiles with their TestCylinders instead (1 m points only; see README).
Labels are required; for unlabelled data use scripts/predict.py.
Iris repo correspondence: eval_SiamKPConv.py + conf/evalSiamKPConv.yaml (full_res: True).
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # works without pip install
from siamkpconv import load_model, URB3DCD_CLASSES
from siamkpconv.paths import resolve
from siamkpconv.published import MODEL_NAMES, comparison_table, print_comparison
from siamkpconv.urb3dcd import (find_pairs, TilePair, predict_tile, to_full_resolution, confusion,
                                metrics_report, run_meta, NUM_CLASSES)

CLASS_NAMES = URB3DCD_CLASSES


def evaluate(model, test_dir, out_dir, device, batch_size=8, first_subsampling=1.0, radius=50.0, meta=None):
    os.makedirs(out_dir, exist_ok=True)
    cm_sub = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    cm_full = np.zeros_like(cm_sub)
    t0 = time.time()
    pairs = find_pairs(test_dir)
    if not pairs:
        raise SystemExit(f"No <tile>/pointCloud0.ply + pointCloud1.ply pairs in {test_dir}")
    for name, p0, p1 in pairs:
        print(name)
        tile = TilePair(p0, p1, first_subsampling)
        pred, votes = predict_tile(model, tile, radius=radius, batch_size=batch_size, device=device)
        has = votes > 0
        cm_sub += confusion(pred[has], tile.labels1[has])
        full = to_full_resolution(tile, pred, votes)
        cm_full += confusion(full, tile.full_labels1)
        np.save(os.path.join(out_dir, f"{name}.npy"), full.astype(np.int64))
    res = {"minutes": (time.time() - t0) / 60, "meta": run_meta(device, test_dir, meta)}
    res.update(metrics_report(cm_sub, cm_full))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test_dir", default="data/1-Lidar05/Test")
    ap.add_argument("--out", help="default: results/<checkpoint name> (results/<run folder> for best_miou_ch.pt)")
    ap.add_argument("--loader", choices=["ours", "group_e"], default="ours",
                    help="ours (default, Iris's pipeline, full resolution) or group E's TestCylinders (1 m)")
    ap.add_argument("--e_data_dir", help="group E's tiles (Train/Val/Test of .npz); default: download")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--weight_name", default="best_miou_ch")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    ckpt = resolve(a.checkpoint)
    stem = os.path.splitext(os.path.basename(ckpt))[0]
    if stem in ("best_miou_ch", "latest"):
        stem = os.path.basename(os.path.dirname(os.path.abspath(ckpt)))
    out = resolve(a.out or os.path.join("results", stem + ("_group_e_loader" if a.loader == "group_e" else "")))
    model = load_model(ckpt, a.device, a.weight_name)
    meta = dict(checkpoint=os.path.abspath(ckpt), weight_name=a.weight_name, model=type(model).__name__,
                loader=a.loader)
    if a.loader == "group_e":
        from siamkpconv import group_e
        os.makedirs(out, exist_ok=True)
        root = group_e.data_root(resolve(a.e_data_dir))
        t0 = time.time()
        res = group_e.evaluate(model, root, a.device, a.batch_size, out_dir=out)
        res = {"minutes": (time.time() - t0) / 60, "meta": run_meta(a.device, root, meta), **res}
    else:
        res = evaluate(model, resolve(a.test_dir), out, a.device, a.batch_size, meta=meta)

    table = comparison_table(res, MODEL_NAMES.get(type(model).__name__, type(model).__name__))
    print_comparison(table)
    res["comparison"] = table
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"Wrote {out}{os.sep}metrics.json ({res['minutes']:.1f} min)")


if __name__ == "__main__":
    main()
