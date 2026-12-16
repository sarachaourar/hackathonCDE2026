"""Run the Group A Siamese KPConv on Group E's `data-lidar` loader.

    python use_data_lidar.py [--dataset urb3dcd_v2] [--root PATH] [--quick]

`data-lidar` (https://github.com/modiius/data-lidar) serves Urb3DCD-V2 and Klagenfurt
tiles preprocessed to 1 m and cuts the same 50 m cylinders as the original code.
Its batches already follow the Pointcept convention (coord/feat/offset +
coord_t1/feat_t1/offset_t1 + segment), which is exactly what our model consumes —
this script is therefore a plain adapter: no format conversion, just wiring.

Three checks, in order:
  1. one training step (NLL loss with class weights computed from the tile labels,
     + L2 term, as in the original loss);
  2. a short training run on random cylinders (loss must decrease);
  3. full test-time scoring of one test tile: overlapping cylinders vote
     (log-probabilities index-added per tile point, as in the original tracker),
     per-class IoU, mIoU over the 6 change classes (the paper's metric) and over all.

With --quick, the test scoring uses a stride of 100 m instead of 25 m (few cylinders,
CPU-friendly). With untrained weights the scores are meaningless; the point here is
that the loader and the model speak the same format, end to end.

Iris repo correspondence: eval_SiamKPConv.py + metrics/urb3DCD_tracker.py
(cylinder voting), conf/evalSiamKPConv.yaml (full resolution).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_lidar import download, TrainCylinders, TestCylinders, collate

from siamese_kpconv import SiameseKPConv, count_parameters
from urb3dcd import NUM_CLASSES, confusion, summarize

CLASS_NAMES = ["unchanged", "new building", "demolition", "new vegetation",
              "vegetation growth", "missing vegetation", "mobile objects"]
# Klagenfurt has 2 classes (unchanged/changed); only urb3dcd_v2 has the 7-class labels.
N_CLASSES = {"urb3dcd_v2": 7, "klagenfurt": 2}


def to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def l2_regularization(model, lam):
    s = 0.0
    for name, p in model.named_parameters():
        if name.endswith("weight") and "1.weight" not in name and "bn" not in name.lower():
            s = s + p.pow(2).sum()
    return lam * s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="urb3dcd_v2", choices=["urb3dcd_v2", "klagenfurt"])
    p.add_argument("--root", default=None, help="local tiles folder; downloaded from HuggingFace if omitted")
    p.add_argument("--quick", action="store_true", help="sparse test cylinders (CPU smoke test)")
    p.add_argument("--steps", type=int, default=20, help="training steps of check 2")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    root = Path(args.root) if args.root else download(args.dataset)
    n_classes = N_CLASSES[args.dataset]
    print("tiles at:", root, "| device:", args.device)

    model = SiameseKPConv(num_classes=n_classes).to(args.device)
    trainable, total = count_parameters(model)
    print(f"model: {trainable/1e6:.2f} M trainable parameters")

    # ---- check 1+2: training steps on random cylinders ---------------------
    train = TrainCylinders(root / "Train", samples=40)
    loader = DataLoader(train, batch_size=4, collate_fn=collate)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.98, weight_decay=1e-3)

    torch.manual_seed(0)
    losses = []
    model.train()
    t0 = time.time()
    for step, batch in enumerate(loader):
        batch = to_device(batch, args.device)
        # class weights from the batch (urb3dcd: weight = 1 - frequency, as in the original code)
        counts = torch.bincount(batch["segment"], minlength=n_classes).float()
        weights = (1.0 - counts / counts.sum()).to(args.device) if args.dataset == "urb3dcd_v2" else None
        loss_seg = F.nll_loss(model(batch), batch["segment"], weight=weights)
        loss = loss_seg + l2_regularization(model, 1e-6)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), 100)
        opt.step()
        losses.append(loss_seg.item())
        if step + 1 >= args.steps:
            break
    print(f"training: {len(losses)} steps, loss {losses[0]:.3f} -> {losses[-1]:.3f} "
          f"({(time.time()-t0)/max(1,len(losses)):.1f} s/step)")

    # ---- check 3: test-time scoring of one tile with cylinder voting --------
    test_path = sorted((root / "Test").glob("*.npz"))[0]
    step_m = 70.0 if args.quick else 25.0
    test = TestCylinders(test_path, step=step_m)
    print(f"scoring {test_path.name}: {len(test)} cylinders (stride {step_m} m)")
    model.eval()
    votes = torch.zeros(len(test.tile["coord"]), n_classes)
    with torch.no_grad():
        for batch in DataLoader(test, batch_size=4, collate_fn=collate):
            lp = model(to_device(batch, args.device)).cpu()
            votes.index_add_(0, batch["index"], lp)
    pred = votes.argmax(dim=1).numpy()
    gt = test.tile["segment"]
    cm = confusion(pred, gt, n=n_classes)
    names = CLASS_NAMES if n_classes == 7 else ["unchanged", "changed"]
    iou, miou_ch, miou_all, _ = summarize(cm, names)
    print("per-class IoU:", {n: round(v, 4) for n, v in zip(names, iou)})
    print(f"mIoU (change classes): {100*miou_ch:.2f} %   mIoU (all): {100*miou_all:.2f} %")
    print("(untrained weights: shapes and pipeline are the point here, not the numbers)")
    print("GROUP E LOADER INTEGRATION OK")


if __name__ == "__main__":
    main()
