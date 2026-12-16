"""Train Siamese KPConv from scratch on Urb3DCD-V2 (command line, config file, budget as parameters).

    python train.py --config configs/siamkpconv_urb3dcd.yaml --seed 0 --epochs 20 --out runs/seed0

Iris repo correspondence:
  hyper-parameters  -> conf/training/defaultUrb3D.yaml (SGD lr 0.01, momentum 0.98, weight decay 1e-3,
                       grad clip 100 (by value), batch 10, 550 epochs, early stop 50 on val mIoU_ch,
                       BN momentum 0.02 constant in practice), conf/lr_scheduler/exponential.yaml (gamma 0.9885
                       per epoch), conf/data/change_detection/Urb3DSimulPair.yaml (6000 cylinders per epoch,
                       radius 50 m, first_subsampling 1 m)
  loss              -> models/change_detection/siamesekpconv.py : compute_loss (NLL with class weights)
                       + models/base_model.py : get_regularization_loss + core/regularizer/regularizers.py
                         (L2, lambda 1e-6, on parameters named *weight, except names containing "1.weight" or "bn")
  training loop     -> train.py / trainSiamKPConv.py + torch_points3d/trainer_SiamKPConv.py (epoch loop, validation
                       every epoch, checkpoints "latest" and "best_miou_ch")
  kernel points     -> kernel_points.py (port of modules/KPConv/kernel_utils.py)
"""
import argparse, csv, json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from siamese_kpconv import SiameseKPConv
from kernel_points import init_kernel_points
from urb3dcd import find_pairs, predict_tile, confusion, summarize, NUM_CLASSES
from urb3dcd_train import CylinderSampler, RandomCylinders, collate_train

CLASS_NAMES = ["unchanged", "new building", "demolition", "new vegetation",
               "vegetation growth", "missing vegetation", "mobile object"]


def load_config(path, overrides):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    t = cfg["training"]
    for k in ["seed", "epochs", "cylinders_per_epoch", "val_cylinders", "batch_size", "grad_accum_steps",
              "num_workers", "time_limit_hours", "val_mode", "lr_scheduler"]:
        v = getattr(overrides, k, None)
        if v is not None:
            t[k] = v
    if getattr(overrides, "data_root", None):
        cfg["data"]["train_dir"] = os.path.join(overrides.data_root, "Train")
        cfg["data"]["val_dir"] = os.path.join(overrides.data_root, "Val")
        cfg["data"]["test_dir"] = os.path.join(overrides.data_root, "Test")
    if getattr(overrides, "cache_dir", None):
        cfg["data"]["cache_dir"] = overrides.cache_dir
    if overrides.out:
        cfg["output"]["dir"] = overrides.out
    return cfg


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def l2_regularization(model, lambda_reg):
    """Same parameter selection as torch-points3d's L2Regularizer.regularized_all_param."""
    reg = 0.0
    for name, p in model.named_parameters():
        if name.endswith("weight") and "1.weight" not in name and "bn" not in name:
            reg = reg + p.pow(2).sum()
    return lambda_reg * reg


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for batch in loader:
        batch = to_device(batch, device)
        pred = model(batch).argmax(1)
        cm += confusion(pred.cpu().numpy(), batch["segment"].cpu().numpy())
    return cm


@torch.no_grad()
def validate_full_tiles(model, tiles, radius, batch_size, device):
    """Deterministic full-tile validation using overlapping 50 m cylinders across all Val points."""
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for tile in tiles:
        pred, votes = predict_tile(model, tile, radius=radius, batch_size=batch_size, device=device, verbose=False)
        has = votes > 0
        cm += confusion(pred[has], tile.labels1[has])
    return cm


def train(cfg, device):
    t_cfg, d_cfg, o_cfg = cfg["training"], cfg["data"], cfg["output"]
    out = o_cfg["dir"]
    os.makedirs(out, exist_ok=True)
    seed = int(t_cfg["seed"])
    seed_everything(seed)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    cache_dir = d_cfg.get("cache_dir")
    aug_cfg = d_cfg.get("augmentation") or {}
    val_mode = t_cfg.get("val_mode", "random_fixed")
    grad_accum = max(int(t_cfg.get("grad_accum_steps", 1)), 1)

    print("Loading training tiles"); train_s = CylinderSampler(
        find_pairs(d_cfg["train_dir"]), d_cfg["radius"], d_cfg["first_subsampling"],
        cache_dir=cache_dir, split_tag="train_", aug_cfg=aug_cfg,
    )
    print("Loading validation tiles"); val_s = CylinderSampler(
        find_pairs(d_cfg["val_dir"]), d_cfg["radius"], d_cfg["first_subsampling"],
        cache_dir=cache_dir, split_tag="val_",
    )
    train_ds = RandomCylinders(train_s, t_cfg["cylinders_per_epoch"], seed, augment=True)
    kw = dict(batch_size=t_cfg["batch_size"], collate_fn=collate_train, num_workers=t_cfg["num_workers"],
              pin_memory=device.startswith("cuda"), persistent_workers=t_cfg["num_workers"] > 0)
    train_loader = torch.utils.data.DataLoader(train_ds, shuffle=False, **kw)
    val_loader = None
    if val_mode != "full_tiles":
        val_ds = RandomCylinders(val_s, t_cfg["val_cylinders"], 12345, augment=False, fixed=True)
        val_loader = torch.utils.data.DataLoader(val_ds, shuffle=False, **kw)

    model = SiameseKPConv(num_classes=NUM_CLASSES, first_subsampling=d_cfg["first_subsampling"])
    n_k = init_kernel_points(model, cache_dir=o_cfg.get("kernel_cache", "kernels"), seed=seed)
    print(f"Initialised kernel points of {n_k} KPConv layers (seed {seed})")
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=t_cfg["lr"], momentum=t_cfg["momentum"],
                          weight_decay=t_cfg["weight_decay"])
    sched_type = str(t_cfg.get("lr_scheduler", "exponential")).lower()
    if sched_type == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=int(t_cfg["epochs"]), eta_min=float(t_cfg.get("lr_min", 1e-4))
        )
    else:
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=float(t_cfg["lr_gamma"]))
    weights = train_s.weight_classes.to(device) if train_s.weight_classes is not None else None

    start_epoch, best, best_epoch, history = 0, -1.0, -1, []
    latest_path = os.path.join(out, "latest.pt")
    if os.path.exists(latest_path):  # resume after a Colab disconnect
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch, best, best_epoch, history = ck["epoch"] + 1, ck["best_miou_ch"], ck["best_epoch"], ck["history"]
        print(f"Resumed from epoch {ck['epoch']} (best val mIoU_ch {best:.2f} at epoch {best_epoch})")

    csv_path = os.path.join(out, "training_log.csv")
    if not os.path.exists(csv_path) or start_epoch == 0:
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "train_loss", "train_miou_ch", "val_miou_ch", "val_miou_all", "epoch_minutes"])

    t_start = time.time()
    limit = t_cfg.get("time_limit_hours")
    for epoch in range(start_epoch, t_cfg["epochs"]):
        model.train()
        train_ds.set_epoch(epoch)
        t0, n_steps, loss_sum = time.time(), 0, 0.0
        cm_train = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        opt.zero_grad(set_to_none=True)
        total_steps = len(train_loader)
        for batch in train_loader:
            batch = to_device(batch, device)
            out_lp = model(batch)
            loss_seg = F.nll_loss(out_lp, batch["segment"], weight=weights)
            loss = (loss_seg + l2_regularization(model, t_cfg["lambda_reg"])) / grad_accum
            loss.backward()
            n_steps += 1; loss_sum += loss_seg.item()
            if n_steps % grad_accum == 0 or n_steps == total_steps:
                torch.nn.utils.clip_grad_value_(model.parameters(), t_cfg["grad_clip"])
                opt.step()
                opt.zero_grad(set_to_none=True)
            cm_train += confusion(out_lp.argmax(1).cpu().numpy(), batch["segment"].cpu().numpy())
            if n_steps % 20 == 0:
                rate = (time.time() - t0) / n_steps
                print(f"\r  epoch {epoch} step {n_steps}/{total_steps} loss {loss_sum / n_steps:.3f} "
                      f"({rate:.2f} s/step, epoch ETA {rate * (total_steps - n_steps) / 60:.1f} min)", end="")
        sched.step()
        train_time = time.time() - t0

        if val_mode == "full_tiles":
            cm_val = validate_full_tiles(model, val_s.tiles, d_cfg["radius"], t_cfg["batch_size"], device)
        else:
            cm_val = validate(model, val_loader, device)
        _, tr_miou, _, _ = summarize(cm_train, CLASS_NAMES)
        iou, val_miou, val_miou_all, _ = summarize(cm_val, CLASS_NAMES)
        is_best = val_miou > best
        if is_best:
            best, best_epoch = val_miou, epoch
        rec = dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_loss=loss_sum / max(n_steps, 1),
                   train_miou_ch=tr_miou, val_miou_ch=val_miou, val_miou_all=val_miou_all,
                   val_iou=[None if np.isnan(v) else float(v) for v in iou], epoch_minutes=train_time / 60)
        history.append(rec)
        print(f"\nepoch {epoch}: loss {rec['train_loss']:.3f} | train mIoU_ch {tr_miou:.2f} | "
              f"val mIoU_ch {val_miou:.2f} (best {best:.2f} @ {best_epoch}) | {train_time / 60:.1f} min")

        state = dict(state_dict=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                     epoch=epoch, best_miou_ch=best, best_epoch=best_epoch, history=history, config=cfg)
        torch.save(state, latest_path + ".tmp"); os.replace(latest_path + ".tmp", latest_path)
        if is_best:
            torch.save(dict(state_dict=model.state_dict(), epoch=epoch, val_miou_ch=val_miou, config=cfg),
                       os.path.join(out, "best_miou_ch.pt"))
        with open(os.path.join(out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, f"{rec['lr']:.6f}", f"{rec['train_loss']:.5f}",
                f"{tr_miou:.3f}", f"{val_miou:.3f}", f"{val_miou_all:.3f}", f"{rec['epoch_minutes']:.2f}",
            ])

        if t_cfg.get("early_stop", -1) > 0 and epoch - best_epoch >= t_cfg["early_stop"]:
            print(f"Early stop: no val improvement for {t_cfg['early_stop']} epochs"); break
        if limit and (time.time() - t_start) / 3600 + (train_time / 3600) * 1.2 > limit:
            print(f"Stopping before the {limit} h time limit; rerun the same command to resume"); break
    return best, best_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int); ap.add_argument("--epochs", type=int)
    ap.add_argument("--cylinders_per_epoch", type=int); ap.add_argument("--val_cylinders", type=int)
    ap.add_argument("--batch_size", type=int); ap.add_argument("--grad_accum_steps", type=int)
    ap.add_argument("--num_workers", type=int); ap.add_argument("--val_mode", choices=["random_fixed", "full_tiles"])
    ap.add_argument("--lr_scheduler", choices=["exponential", "cosine"])
    ap.add_argument("--data_root", help="Shortcut overriding Train/Val/Test dirs under one root")
    ap.add_argument("--cache_dir", help="Optional folder for cached 1 m subsampled tiles")
    ap.add_argument("--time_limit_hours", type=float); ap.add_argument("--out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = load_config(args.config, args)
    best, ep = train(cfg, args.device)
    print(f"Done. Best val mIoU_ch {best:.2f} at epoch {ep}. Checkpoint: {cfg['output']['dir']}/best_miou_ch.pt")


if __name__ == "__main__":
    main()
