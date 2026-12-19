"""Siamese KPConv (ISPRS P&RS 2023) and Encoder Fusion SiamKPConv (IEEE TGRS 2024) in plain PyTorch - group A.

    from siamkpconv import load_model
    model = load_model("SiameseKPConv.pt", "cuda")   # Iris's original weights, strict load; architecture read from the tensors
    logp = model(batch)   # Pointcept dict: coord/offset = date 2, coord_t1/offset_t1 = date 1 -> [N, 7] log-probs
"""
from .siamese_kpconv import SiameseKPConv, URB3DCD_CLASSES, CONFIG, count_parameters
from .encoder_fusion import SiamEncFusionKPConv, SiamEncFusionSkipKPConv
from .models import MODELS, build_model, model_from_state_dict
from .checkpoint import load_model, load_state_dict

__all__ = ["SiameseKPConv", "URB3DCD_CLASSES", "CONFIG", "count_parameters", "load_model", "load_state_dict",
           "SiamEncFusionKPConv", "SiamEncFusionSkipKPConv", "MODELS", "build_model", "model_from_state_dict"]
