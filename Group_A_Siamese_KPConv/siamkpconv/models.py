"""Model registry: build a model by name, or recognise it from a checkpoint's tensors."""
from .siamese_kpconv import SiameseKPConv
from .encoder_fusion import SiamEncFusionKPConv, SiamEncFusionSkipKPConv

MODELS = {
    "siamese_kpconv": SiameseKPConv,                   # ISPRS 2023, 80.12 % (Table 6)
    "encoder_fusion": SiamEncFusionSkipKPConv,         # TGRS 2024, 85.19 % (parameter count matches Table V)
    "encoder_fusion_diff_skips": SiamEncFusionKPConv,  # variant in the same repository (skips = difference only)
}


def build_model(name, num_classes=7, first_subsampling=1.0):
    return MODELS[name](num_classes=num_classes, first_subsampling=first_subsampling)


def model_from_state_dict(sd, first_subsampling=1.0):
    """Pick the architecture that matches a state dict (Iris's checkpoints or ours)."""
    num_classes = sd["FC_layer.Class.weight"].shape[0]
    if "down_modules_1.0.blocks.0.kp_conv.weight" in sd:
        width = sd["up_modules.0.nn.0.0.weight"].shape[1]
        cls = {5120: SiamEncFusionKPConv, 6144: SiamEncFusionSkipKPConv}[width]
    else:
        cls = SiameseKPConv
    return cls(num_classes=num_classes, first_subsampling=first_subsampling)
