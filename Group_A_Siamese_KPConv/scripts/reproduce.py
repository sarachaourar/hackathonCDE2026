"""Reproduce Iris de Gelis's published test scores with her original weights, for both models, in one command.

    python Group_A_Siamese_KPConv/scripts/reproduce.py              # both models found in weights/
    python Group_A_Siamese_KPConv/scripts/reproduce.py --loader group_e

Expects weights/SiameseKPConv.pt and weights/SiamEncFusionSkipKPConv.pt and data/1-Lidar05/Test (repository root).
For each model: per-class IoU next to the published values, then PASS if mIoU_ch is within --tol points of the
paper (about 4 min per model on an RTX 5070). Results go to results/<checkpoint name>/metrics.json.
"""
import argparse, os, subprocess, sys, json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from siamkpconv.paths import resolve

CHECKPOINTS = ["weights/SiameseKPConv.pt", "weights/SiamEncFusionSkipKPConv.pt"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", default=CHECKPOINTS)
    ap.add_argument("--loader", choices=["ours", "group_e"], default="ours")
    ap.add_argument("--tol", type=float, default=1.0, help="allowed |ours - paper| on mIoU_ch, in points")
    a = ap.parse_args()

    summary = []
    for ck in a.checkpoints:
        if not os.path.exists(resolve(ck)):
            print(f"SKIP {ck}: file not found"); summary.append((ck, None, None, "MISSING")); continue
        name = os.path.splitext(os.path.basename(ck))[0] + ("_group_e_loader" if a.loader == "group_e" else "")
        out = os.path.join("results", name)
        r = subprocess.run([sys.executable, os.path.join(HERE, "evaluate.py"), "--checkpoint", ck, "--out", out,
                            "--loader", a.loader])
        if r.returncode:
            summary.append((ck, None, None, "ERROR")); continue
        m = json.load(open(os.path.join(resolve(out), "metrics.json")))
        row = [x for x in m["comparison"]["rows"] if x["metric"].startswith("mIoU_ch")][0]
        ours = row.get("ours_full_resolution", row.get("ours_subsampled_1m"))
        ok = row["paper"] is not None and abs(ours - row["paper"]) <= a.tol
        summary.append((ck, ours, row["paper"], "PASS" if ok else "FAIL"))

    print("\n=== Reproduction with the original weights (mIoU_ch, 6 change classes) ===")
    for ck, ours, paper, status in summary:
        f = lambda v: "   -  " if v is None else f"{v:6.2f}"
        print(f"{status:7s} {ck:40s} ours {f(ours)}  paper {f(paper)}")
    sys.exit(0 if all(s[3] == "PASS" for s in summary) else 1)


if __name__ == "__main__":
    main()
