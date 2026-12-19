"""Collect our test scores into CSVs next to Iris de Gelis's published numbers.

    python scripts/export_results.py --metrics ../results/iris_weights/metrics.json --run iris_weights \
        --model "Siamese KPConv" --weights "Iris original checkpoint (best_miou_ch)"

Updates, in Group_A_Siamese_KPConv/results/ (rerun once per evaluated run; a run with the same name is replaced):
  ours_urb3dcd_v2_test.csv     one row per run and resolution (1 m points / every original point)
  comparison_urb3dcd_v2.csv    long table: run x resolution x metric, ours vs paper, delta (ours - paper)
Published numbers are read from results/published_iris.csv (hand-entered, with paper and table).
"""
import argparse, csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
CLASSES = ["unchanged", "new building", "demolition", "new vegetation", "vegetation growth",
           "missing vegetation", "mobile object"]
IOU_COLS = ["iou_" + c.replace(" ", "_") for c in CLASSES]
OURS_COLS = (["run", "model", "weights", "dataset", "resolution", "voting", "miou_ch", "miou_all", "mean_class_acc"]
             + IOU_COLS + ["minutes", "device", "torch", "commit", "date", "checkpoint"])
RESOLUTIONS = {"full_resolution": "full (every point of pointCloud1.ply)", "subsampled_1m": "1 m grid points"}


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def rows_from_metrics(m, run, model, weights, dataset):
    meta = m.get("meta", {})
    rows = []
    for key, label in RESOLUTIONS.items():
        if key not in m:            # group E loader runs: 1 m only
            continue
        r = m[key]
        row = dict(run=run, model=model, weights=weights, dataset=dataset, resolution=label,
                   voting="sum of log-probabilities over cylinders (Iris's tracker)"
                          + (", group E's TestCylinders" if meta.get("loader") == "group_e" else ""),
                   miou_ch=f"{r['miou_ch']:.2f}", miou_all=f"{r['miou_all']:.2f}",
                   mean_class_acc=f"{r['mean_class_acc']:.2f}", minutes=f"{m.get('minutes', float('nan')):.1f}",
                   device=meta.get("device", ""), torch=meta.get("torch", ""), commit=meta.get("commit") or "",
                   date=meta.get("date", ""), checkpoint=os.path.basename(meta.get("checkpoint", "")))
        row.update({col: f"{r['iou'][c]:.2f}" for col, c in zip(IOU_COLS, CLASSES)})
        rows.append(row)
    return rows


def comparison(ours, published):
    """Ours vs the published row of the same model with the most filled-in values."""
    out = []
    for o in ours:
        refs = [p for p in published if p["model"] == o["model"]]
        if not refs:
            continue
        ref = max(refs, key=lambda p: sum(bool(p.get(c)) for c in ["miou_ch", "miou_all"] + IOU_COLS))
        for col in ["miou_ch", "miou_all"] + IOU_COLS:
            paper = ref.get(col, "")
            delta = f"{float(o[col]) - float(paper):+.2f}" if paper and o.get(col) else ""
            out.append(dict(model=o["model"], run=o["run"], resolution=o["resolution"], metric=col,
                            ours=o[col], paper=paper, delta_ours_minus_paper=delta,
                            paper_source=f"{ref['paper']}, {ref['table']}", paper_notes=ref["notes"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", required=True, help="metrics.json written by evaluate.py or predict.py")
    ap.add_argument("--run", required=True, help="short unique name of the run, e.g. iris_weights, seed0")
    ap.add_argument("--model", default="Siamese KPConv", help="must match the model column of published_iris.csv")
    ap.add_argument("--weights", required=True, help="e.g. 'Iris original checkpoint (best_miou_ch)'")
    ap.add_argument("--dataset", default="Urb3DCD-V2 ALS low density (1-Lidar05), test")
    ap.add_argument("--results_dir", default=RESULTS)
    ap.add_argument("--commit", help="override the commit recorded in metrics.json (e.g. run made before committing)")
    a = ap.parse_args()

    with open(a.metrics) as f:
        m = json.load(f)
    if a.commit:
        m.setdefault("meta", {})["commit"] = a.commit
    if "subsampled_1m" not in m:
        raise SystemExit(f"{a.metrics} has no scores (unlabelled prediction run?)")
    ours_path = os.path.join(a.results_dir, "ours_urb3dcd_v2_test.csv")
    ours = [r for r in read_csv(ours_path) if r["run"] != a.run]
    ours += rows_from_metrics(m, a.run, a.model, a.weights, a.dataset)
    write_csv(ours_path, ours, OURS_COLS)

    published = read_csv(os.path.join(a.results_dir, "published_iris.csv"))
    comp = comparison(ours, published)
    write_csv(os.path.join(a.results_dir, "comparison_urb3dcd_v2.csv"), comp,
              ["model", "run", "resolution", "metric", "ours", "paper", "delta_ours_minus_paper", "paper_source",
               "paper_notes"])
    print(f"{ours_path}: {len(ours)} rows; comparison: {len(comp)} rows")
    for r in ours:
        if r["run"] == a.run:
            print(f"  {r['run']} | {r['resolution']}: mIoU_ch {r['miou_ch']} | mIoU all {r['miou_all']}")


if __name__ == "__main__":
    main()
