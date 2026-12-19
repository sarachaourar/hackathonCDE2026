"""Inspect a checkpoint without changing it: what it contains and whether it matches our model, tensor by tensor.

    python Group_A_Siamese_KPConv/scripts/inspect_checkpoint.py --checkpoint weights/SiameseKPConv.pt
    python Group_A_Siamese_KPConv/scripts/inspect_checkpoint.py --checkpoint weights/SiamEncFusionSkipKPConv.pt --list

Prints the checkpoint format (Iris's torch-points3d / ours / plain), the stored weight sets (best_miou_ch, latest...),
Iris's run_config (first_subsampling, radius, model), the detected architecture, and the key / shape comparison
with our model. Exit code 0 only if every tensor matches (what load_model's strict=True load requires).
"""
import argparse, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from siamkpconv.models import model_from_state_dict
from siamkpconv.paths import resolve
from siamkpconv.siamese_kpconv import count_parameters


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--weight_name", default="best_miou_ch")
    ap.add_argument("--list", action="store_true", help="print every tensor name and shape")
    a = ap.parse_args()

    path = resolve(a.checkpoint)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    print(f"File: {path} ({os.path.getsize(path) / 1e6:.0f} MB)")
    if isinstance(ck, dict) and "models" in ck:
        print("Format: Iris's torch-points3d checkpoint; weight sets:", list(ck["models"]))
        rc = ck.get("run_config")
        if rc is not None:
            try:
                from omegaconf import OmegaConf
                rc = OmegaConf.to_container(rc, resolve=False)
            except Exception:
                pass
            data, model = rc.get("data", {}) if isinstance(rc, dict) else {}, rc.get("model_name") if isinstance(rc, dict) else None
            print("run_config:", {k: data.get(k) for k in ("first_subsampling", "radius", "sample_per_epoch") if k in data},
                  "| model:", model)
        if a.weight_name not in ck["models"]:
            print(f"'{a.weight_name}' not stored; using 'latest'")
        sd = ck["models"].get(a.weight_name, ck["models"]["latest"])
    elif isinstance(ck, dict) and "state_dict" in ck:
        print(f"Format: our train.py checkpoint (epoch {ck.get('epoch')}, val mIoU_ch {ck.get('val_miou_ch')})")
        sd = ck["state_dict"]
    else:
        print("Format: plain state_dict")
        sd = ck
    sd = {k.replace("module.", ""): v for k, v in sd.items()}

    model = model_from_state_dict(sd)
    ours = model.state_dict()
    missing = sorted(set(ours) - set(sd))
    unexpected = sorted(set(sd) - set(ours))
    shape = sorted(k for k in set(ours) & set(sd) if tuple(ours[k].shape) != tuple(sd[k].shape))
    print(f"Architecture: {type(model).__name__}, {sd['FC_layer.Class.weight'].shape[0]} classes, "
          f"{count_parameters(model)[0]:,} trainable parameters")
    print(f"Tensors: checkpoint {len(sd)}, our model {len(ours)} | missing {len(missing)}, unexpected {len(unexpected)}, "
          f"shape mismatches {len(shape)}")
    for name, keys in (("missing", missing), ("unexpected", unexpected)):
        for k in keys[:20]:
            print(f"  {name}: {k}")
    for k in shape[:20]:
        print(f"  shape: {k} checkpoint {tuple(sd[k].shape)} vs ours {tuple(ours[k].shape)}")
    if a.list:
        for k, v in sd.items():
            print(f"  {k:70s} {tuple(v.shape)}")
    ok = not (missing or unexpected or shape)
    print("STRICT LOAD OK" if ok else "STRICT LOAD WOULD FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
