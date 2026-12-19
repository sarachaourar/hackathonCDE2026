"""Encoder Fusion SiamKPConv (de Gelis, Corpetti, Lefevre, IEEE TGRS 2024), plain PyTorch.

Iris repo correspondence (github.com/IdeGelis/torch-points3d-SiamKPConvVariants):
  CONFIG_EF                      -> conf/models/change_detection/siamencfusionkpconv.yaml
  SiamEncFusionKPConv.__init__   -> torch_points3d/models/change_detection/siamencfusionkpconv.py
                                    (__init__, _init_from_compact_format: down_modules_1, down_modules_2,
                                     inner_modules, up_modules, FC_layer)
  SiamEncFusionKPConv.forward    -> same file : forward
  SiamEncFusionSkipKPConv        -> siamencfusionskipkpconv.py + siamencfusionskipkpconv.yaml: same model, but the
                                    skip connections carry [x2, diff] instead of diff (wider decoder inputs)
  blocks / decoder step          -> unchanged from the Siamese KPConv repo (kpconv.py, siamese_kpconv.FPModule_PD)

Architecture: two encoders WITHOUT shared weights. down_modules_1 encodes date 1 alone (same widths as
Siamese KPConv). down_modules_2 encodes date 2, and after each layer i < 4 its features are concatenated with
the nearest-point difference [x2, x2 - x1[nn]], so layer i+1 of the date-2 encoder takes twice the width.
The decoder starts from [x2_4, diff_4]. Skip connections of layers 0-3: diff (SiamEncFusionKPConv) or
[x2, diff] (SiamEncFusionSkipKPConv, the "SkipAll" figure of the repository's README).

WHICH ONE IS THE PAPER'S "Encoder Fusion SiamKPConv"? TGRS 2024 Table V gives 39,841,152 parameters: this is
exactly SiamEncFusionSkipKPConv with 4 classes (SiamEncFusionKPConv has 39,144,832). The checkpoint tells for sure:
build_from_state_dict() picks the variant from the shape of up_modules.0.nn.0.0.weight.
Same interface and output as siamese_kpconv.SiameseKPConv.
"""
from collections import OrderedDict
import torch
from torch import nn

from .kpconv import KPDualBlock, FastBatchNorm1d
from .siamese_kpconv import CONFIG, FPModule_PD
from .spatial_ops import nearest_neighbor, offset_to_batch

CONFIG_EF = dict(CONFIG)
CONFIG_EF.update(
    down_conv_nn_1=CONFIG["down_conv_nn"],
    down_conv_nn_2=[[[1, 64], [64, 128]],
                    [[256, 128], [128, 256]],      # input = [x2, diff] of the previous layer: 2 x 128
                    [[512, 256], [256, 512]],
                    [[1024, 512], [512, 1024]],
                    [[2048, 1024], [1024, 2048]]],
    up_conv_nn=[[4096 + 1024, 512], [512 + 512, 256], [256 + 256, 128], [128 + 128, 64]],
    up_conv_nn_skip=[[4096 + 2048, 512], [512 + 1024, 256], [256 + 512, 128], [128 + 256, 64]],
)


def _encoder(down_conv_nn, cfg, dl0):
    layers = nn.ModuleList()
    for i in range(len(down_conv_nn)):
        layers.append(KPDualBlock(
            block_names=cfg["block_names"][i], down_conv_nn=down_conv_nn[i],
            grid_size=[f * dl0 for f in cfg["grid_factor"][i]],
            prev_grid_size=[f * dl0 for f in cfg["prev_grid_factor"][i]],
            has_bottleneck=cfg["has_bottleneck"][i], max_num_neighbors=cfg["max_num_neighbors"][i],
            n_kernel_points=cfg["n_kernel_points"]))
    return layers


class SiamEncFusionKPConv(nn.Module):
    SKIP_CONCAT = False   # skip connections carry diff only

    def __init__(self, num_classes=7, first_subsampling=1.0, cfg=CONFIG_EF):
        super().__init__()
        self.down_modules_1 = _encoder(cfg["down_conv_nn_1"], cfg, first_subsampling)   # date 1
        self.down_modules_2 = _encoder(cfg["down_conv_nn_2"], cfg, first_subsampling)   # date 2 (+ fusion)
        self.inner_modules = nn.ModuleList([nn.Identity()])
        up = cfg["up_conv_nn_skip"] if self.SKIP_CONCAT else cfg["up_conv_nn"]
        self.up_modules = nn.ModuleList([FPModule_PD(nn_) for nn_ in up])
        c = cfg["mlp_cls"]
        self.FC_layer = nn.Sequential(OrderedDict([
            ("1", nn.Sequential(nn.Linear(c[0], c[1], bias=False), FastBatchNorm1d(c[1], momentum=0.02),
                                nn.LeakyReLU(0.2))),
            ("Dropout", nn.Dropout(p=cfg["dropout"])),
            ("Class", nn.Linear(c[1], num_classes, bias=False)),
            ("Softmax", nn.LogSoftmax(-1)),
        ]))

    @staticmethod
    def _difference(p1, b1, x1, p2, b2, x2):
        nn_idx = nearest_neighbor(p1, b1, p2, b2)
        x1 = torch.cat([x1, x1.new_zeros(1, x1.shape[1])])   # shadow row if a sample has no date-1 points
        return x2 - x1.index_select(0, nn_idx)

    def forward(self, data_dict):
        p2, p1 = data_dict["coord"], data_dict["coord_t1"]
        b2, b1 = offset_to_batch(data_dict["offset"]), offset_to_batch(data_dict["offset_t1"])
        x1 = torch.ones(p1.shape[0], 1, device=p1.device, dtype=p1.dtype)   # set_input: add_ones
        x2 = torch.ones(p2.shape[0], 1, device=p2.device, dtype=p2.dtype)

        skips = []
        n = len(self.down_modules_1)
        for i in range(n):
            p1, b1, x1 = self.down_modules_1[i](p1, b1, x1)
            p2, b2, x2 = self.down_modules_2[i](p2, b2, x2)
            diff = self._difference(p1, b1, x1, p2, b2, x2)
            x2 = torch.cat([x2, diff], dim=1)          # data1.x = cat(data1.x, diff.x) / last: cat(data1.x, diff)
            if i < n - 1:                              # stack_down.append(data1) or stack_down.append(diff)
                skips.append((p2, b2, x2 if self.SKIP_CONCAT else diff))

        data = (p2, b2, x2)                            # [x2_4, diff_4]: 2048 + 2048
        for i, up in enumerate(self.up_modules):
            data = up(data, skips[-1 - i])
        return self.FC_layer(data[2])


class SiamEncFusionSkipKPConv(SiamEncFusionKPConv):
    SKIP_CONCAT = True    # skip connections carry [x2, diff]


def build_from_state_dict(sd, first_subsampling=1.0):
    """Encoder Fusion variant and number of classes from a checkpoint's tensors (diff vs concatenated skips)."""
    num_classes = sd["FC_layer.Class.weight"].shape[0]
    width = sd["up_modules.0.nn.0.0.weight"].shape[1]
    cls = {5120: SiamEncFusionKPConv, 6144: SiamEncFusionSkipKPConv}[width]
    return cls(num_classes=num_classes, first_subsampling=first_subsampling)
