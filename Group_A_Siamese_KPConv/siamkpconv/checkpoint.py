"""Load Siamese KPConv or Encoder Fusion SiamKPConv weights: Iris de Gelis's torch-points3d checkpoints, ours (train.py), or a plain state_dict.

Iris's .pt files need omegaconf installed (her run_config is an OmegaConf object) and weights_only=False.
The weights are never modified: they are loaded with strict=True, so any mismatch raises.
The architecture is recognised from the tensors (siamkpconv.models.model_from_state_dict).
"""
import torch

from .models import model_from_state_dict


def load_state_dict(path, weight_name="best_miou_ch"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "models" in ck:              # Iris / torch-points3d checkpoint
        sd = ck["models"].get(weight_name, ck["models"]["latest"])
    elif isinstance(ck, dict) and "state_dict" in ck:        # our train.py checkpoints
        sd = ck["state_dict"]
    else:
        sd = ck
    return {k.replace("module.", ""): v for k, v in sd.items()}


def load_model(path, device="cuda" if torch.cuda.is_available() else "cpu", weight_name="best_miou_ch",
               first_subsampling=1.0):
    """The checkpoint's model (Siamese KPConv or Encoder Fusion) in eval mode, weights loaded strict.
    Iris's runs: first_subsampling 1 m."""
    sd = load_state_dict(path, weight_name)
    model = model_from_state_dict(sd, first_subsampling)
    print(f"Model: {type(model).__name__} ({sd['FC_layer.Class.weight'].shape[0]} classes)")
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()
