"""Inference with Siamese KPConv on any pair of point clouds, labelled or not (hand-off to group E).

    # every sub-folder of DATA that holds pointCloud0.ply (date 1) and pointCloud1.ply (date 2)
    python scripts/predict.py --checkpoint weights/SiameseKPConv.pt --data_dir DATA --out OUT --save_logprobs

    # one explicit pair (any file names)
    python scripts/predict.py --checkpoint weights/SiameseKPConv.pt --t1 date1.ply --t2 date2.ply --out OUT

Writes, per pair, for every point of the date-2 file in file order:
  <name>.npy           int64 label in the 7 Urb3DCD classes (0 unchanged, 1 new building, 2 demolition,
                       3 new vegetation, 4 vegetation growth, 5 missing vegetation, 6 mobile object)
  <name>_logprobs.npy  (--save_logprobs) float32 [N, 7] log-probabilities, for mapping to other label sets
                       (e.g. MultiChange3D unchanged / removed / added: sum the probabilities of the classes)
and, only if the date-2 file has the --label_field (7-class labels), metrics.json as scripts/evaluate.py.

Same test-time procedure as scripts/evaluate.py (Iris's tracker): 1 m grid subsampling, vertical cylinders of
50 m radius centred on a 25 m grid, log-probabilities summed over overlapping cylinders, then each original
point takes the prediction of its nearest 1 m point. Coordinates are read in float64 and shifted by a
100 m-aligned offset, so georeferenced data (UTM, Lambert) keeps full precision.
The original weights use xyz only (constant input feature): colours, intensity and normals are ignored.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # works without pip install
from siamkpconv import load_model
from siamkpconv.urb3dcd import (find_pairs, TilePair, predict_tile, full_resolution_index, confusion,
                                metrics_report, run_meta, NUM_CLASSES)


def predict_pairs(model, pairs, out_dir, device, batch_size=8, first_subsampling=1.0, radius=50.0,
                  label_field="label_ch", save_logprobs=False, meta=None, data_dir=None):
    os.makedirs(out_dir, exist_ok=True)
    cm_sub = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    cm_full = np.zeros_like(cm_sub)
    n_labelled, t0, tiles = 0, time.time(), []
    for name, p0, p1 in pairs:
        print(name)
        tile = TilePair(p0, p1, first_subsampling, label_field=label_field)
        pred, votes, logp = predict_tile(model, tile, radius=radius, batch_size=batch_size, device=device,
                                         return_logprobs=True)
        idx = full_resolution_index(tile, votes)
        full = pred[idx].astype(np.int64)
        np.save(os.path.join(out_dir, f"{name}.npy"), full)
        if save_logprobs:
            np.save(os.path.join(out_dir, f"{name}_logprobs.npy"), logp[idx])
        tiles.append(dict(name=name, date1=p0, date2=p1, n_points=int(len(full)),
                          n_points_1m=int(len(pred)), coord_offset=tile.offset.tolist(),
                          predicted_class_counts=np.bincount(full, minlength=NUM_CLASSES).tolist()))
        if tile.labels1 is not None:
            n_labelled += 1
            has = votes > 0
            cm_sub += confusion(pred[has], tile.labels1[has])
            cm_full += confusion(full, tile.full_labels1)
    res = {"minutes": (time.time() - t0) / 60, "meta": run_meta(device, data_dir or os.path.dirname(pairs[0][2]), meta),
           "tiles": tiles}
    if n_labelled == len(pairs):
        res.update(metrics_report(cm_sub, cm_full))
    elif n_labelled:
        print(f"Only {n_labelled}/{len(pairs)} pairs have '{label_field}': no metrics written")
    with open(os.path.join(out_dir, "predictions.json" if n_labelled != len(pairs) else "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data_dir", help="folder whose sub-folders hold pointCloud0.ply / pointCloud1.ply")
    src.add_argument("--t1", help="date-1 point cloud (.ply); use with --t2")
    ap.add_argument("--t2", help="date-2 point cloud (.ply): the one that gets a label per point")
    ap.add_argument("--name", help="output name for --t1/--t2 (default: date-2 file name)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label_field", default="label_ch", help="7-class label field for metrics; 'none' to skip")
    ap.add_argument("--save_logprobs", action="store_true")
    ap.add_argument("--first_subsampling", type=float, default=1.0, help="m; Iris's weights were trained at 1")
    ap.add_argument("--radius", type=float, default=50.0, help="cylinder radius, m; Iris's weights: 50")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--weight_name", default="best_miou_ch")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    if a.t1:
        if not a.t2:
            ap.error("--t1 needs --t2")
        name = a.name or os.path.splitext(os.path.basename(a.t2))[0]
        pairs = [(name, a.t1, a.t2)]
    else:
        pairs = find_pairs(a.data_dir)
        if not pairs:
            ap.error(f"no sub-folder of {a.data_dir} holds pointCloud0.ply and pointCloud1.ply")
    label_field = None if a.label_field.lower() == "none" else a.label_field

    model = load_model(a.checkpoint, a.device, a.weight_name, first_subsampling=a.first_subsampling)
    predict_pairs(model, pairs, a.out, a.device, a.batch_size, a.first_subsampling, a.radius, label_field,
                  a.save_logprobs, meta=dict(checkpoint=os.path.abspath(a.checkpoint), weight_name=a.weight_name,
                                             first_subsampling=a.first_subsampling, radius=a.radius),
                  data_dir=a.data_dir)


if __name__ == "__main__":
    main()
