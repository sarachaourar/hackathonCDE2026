"""Iris de Gelis's published scores (Group_A_Siamese_KPConv/results/published_iris.csv) and a side-by-side table with ours."""
import csv
import os

from .paths import GROUP_DIR
from .siamese_kpconv import URB3DCD_CLASSES

PUBLISHED_CSV = os.path.join(GROUP_DIR, "results", "published_iris.csv")
IOU_COLS = ["iou_" + c.replace(" ", "_") for c in URB3DCD_CLASSES]

# model class name -> "model" column of published_iris.csv
MODEL_NAMES = {"SiameseKPConv": "Siamese KPConv",
               "SiamEncFusionSkipKPConv": "Encoder Fusion SiamKPConv",
               "SiamEncFusionKPConv": "Encoder Fusion SiamKPConv (diff skips variant)"}


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def published_row(model, path=PUBLISHED_CSV):
    """The row of `model` with the most values filled in (e.g. ISPRS Table 6 + Table 8 for Siamese KPConv)."""
    rows = [r for r in read_csv(path) if r["model"] == model]
    if not rows:
        return None
    return max(rows, key=lambda r: sum(bool(r.get(c)) for c in ["miou_ch", "miou_all"] + IOU_COLS))


def comparison_table(metrics, model, path=PUBLISHED_CSV):
    """Rows: 7 classes, mIoU_ch, mIoU all; columns: ours at each available resolution, paper, delta (first resolution)."""
    ref = published_row(model, path) or {}
    res_keys = [k for k in ("full_resolution", "subsampled_1m") if k in metrics]
    rows = []
    for name, col in list(zip(URB3DCD_CLASSES, IOU_COLS)) + [("mIoU_ch (6 change classes)", "miou_ch"),
                                                             ("mIoU all (7 classes)", "miou_all")]:
        ours = {k: (metrics[k]["iou"][name] if col.startswith("iou_") else metrics[k][col]) for k in res_keys}
        paper = float(ref[col]) if ref.get(col) else None
        first = ours[res_keys[0]] if res_keys else None
        rows.append(dict(metric=name, **{f"ours_{k}": v for k, v in ours.items()}, paper=paper,
                         delta=(first - paper) if paper is not None and first is not None else None))
    source = f"{ref['paper']}, {ref['table']}" if ref else "no published row for this model"
    return dict(model=model, paper_source=source, paper_notes=ref.get("notes", ""), rows=rows)


def print_comparison(table):
    f = lambda v: "     -" if v is None else f"{v:6.2f}"
    keys = [k for k in table["rows"][0] if k.startswith("ours_")]
    heads = {"ours_full_resolution": "ours full", "ours_subsampled_1m": "ours 1 m"}
    print(f"\n{table['model']} vs published ({table['paper_source']})")
    print(f"{'':28s}" + "".join(f"{heads[k]:>11s}" for k in keys) + f"{'paper':>9s}{'delta':>9s}")
    for r in table["rows"]:
        if r["metric"].startswith("mIoU_ch"):
            print("-" * (28 + 11 * len(keys) + 18))
        d = "     -" if r["delta"] is None else f"{r['delta']:+6.2f}"
        print(f"{r['metric']:28s}" + "".join(f"{f(r[k]):>11s}" for k in keys) + f"{f(r['paper']):>9s}{d:>9s}")
    if keys:
        print(f"delta = {heads[keys[0]]} - paper; '-' = not published per class. Source notes: {table['paper_notes']}\n")
