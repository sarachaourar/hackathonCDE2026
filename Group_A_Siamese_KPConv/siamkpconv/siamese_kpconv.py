"""Siamese KPConv (de Gelis, Lefevre, Corpetti, ISPRS P&RS 2023), Fig. 2, plain PyTorch.

Iris repo correspondence:
  CONFIG                 -> conf/models/change_detection/siamesekpconv.yaml (model SiameseKPConv)
  SiameseKPConv.__init__ -> torch_points3d/models/change_detection/siamesekpconv.py (__init__, FC_layer)
                            + torch_points3d/models/base_architectures/unet.py
                              (UnwrappedUnetBasedModel: down_modules / inner_modules / up_modules)
  FPModule_PD            -> torch_points3d/core/base_conv/partial_dense.py : FPModule_PD
                            + core/spatial_ops/interpolate.py : KNNInterpolate (k=1)
                            + core/common_modules/base_modules.py : MLP
  SiameseKPConv.forward  -> torch_points3d/models/change_detection/siamesekpconv.py : forward / set_input

Interface (agreed for the hackathon, Pointcept conventions):
  data_dict: coord [N,3] date 2, coord_t1 [M,3] date 1, offset [B], offset_t1 [B]
             (feat / feat_t1 are ignored: Iris's model uses one constant feature = 1)
  returns   log-probabilities [N, num_classes] for the date-2 points, in input order.
"""
from collections import OrderedDict
import torch
from torch import nn

from .kpconv import KPDualBlock, FastBatchNorm1d
from .spatial_ops import nearest_neighbor, offset_to_batch

URB3DCD_CLASSES = ["unchanged", "new building", "demolition", "new vegetation",
                   "vegetation growth", "missing vegetation", "mobile object"]

CONFIG = dict(
    in_feat=64,
    n_kernel_points=25,
    block_names=[["SimpleBlock", "ResnetBBlock"]] + [["ResnetBBlock", "ResnetBBlock"]] * 4,
    down_conv_nn=[[[1, 64], [64, 128]],
                  [[128, 128], [128, 256]],
                  [[256, 256], [256, 512]],
                  [[512, 512], [512, 1024]],
                  [[1024, 1024], [1024, 2048]]],
    grid_factor=[[1, 1], [2, 2], [4, 4], [8, 8], [16, 16]],        # x first_subsampling
    prev_grid_factor=[[1, 1], [1, 2], [2, 4], [4, 8], [8, 16]],
    has_bottleneck=[[False, True], [True, True], [True, True], [True, True], [True, True]],
    max_num_neighbors=[[25, 25], [25, 30], [30, 38], [38, 38], [38, 38]],
    up_conv_nn=[[2048 + 1024, 512], [512 + 512, 256], [256 + 256, 128], [128 + 128, 64]],
    mlp_cls=[64, 64],
    dropout=0.5,
)


class FPModule_PD(nn.Module):
    """Decoder step: nearest upsampling (KNNInterpolate with k=1) + concat skip + Linear/BN/LeakyReLU(0.2)."""

    def __init__(self, up_conv_nn, bn_momentum=0.02):
        super().__init__()
        c_in, c_out = up_conv_nn
        self.nn = nn.Sequential(nn.Sequential(nn.Linear(c_in, c_out, bias=False),
                                              FastBatchNorm1d(c_out, momentum=bn_momentum),
                                              nn.LeakyReLU(0.2)))

    def forward(self, coarse, skip):
        c_pos, c_batch, c_x = coarse
        s_pos, s_batch, s_x = skip
        idx = nearest_neighbor(c_pos, c_batch, s_pos, s_batch)  # k=1 inverse-distance = copy nearest
        x = torch.cat([c_x.index_select(0, idx), s_x], dim=1)                   # order: [upsampled, skip]
        return s_pos, s_batch, self.nn(x)


class SiameseKPConv(nn.Module):
    def __init__(self, num_classes=7, first_subsampling=1.0, cfg=CONFIG):
        super().__init__()
        dl0 = first_subsampling
        self.down_modules = nn.ModuleList()
        for i in range(len(cfg["down_conv_nn"])):
            self.down_modules.append(KPDualBlock(
                block_names=cfg["block_names"][i],
                down_conv_nn=cfg["down_conv_nn"][i],
                grid_size=[f * dl0 for f in cfg["grid_factor"][i]],
                prev_grid_size=[f * dl0 for f in cfg["prev_grid_factor"][i]],
                has_bottleneck=cfg["has_bottleneck"][i],
                max_num_neighbors=cfg["max_num_neighbors"][i],
                n_kernel_points=cfg["n_kernel_points"]))
        self.inner_modules = nn.ModuleList([nn.Identity()])  # no innermost module in this config
        self.up_modules = nn.ModuleList([FPModule_PD(nn_) for nn_ in cfg["up_conv_nn"]])
        c = cfg["mlp_cls"]
        self.FC_layer = nn.Sequential(OrderedDict([
            ("1", nn.Sequential(nn.Linear(c[0], c[1], bias=False), FastBatchNorm1d(c[1], momentum=0.02),
                                nn.LeakyReLU(0.2))),
            ("Dropout", nn.Dropout(p=cfg["dropout"])),
            ("Class", nn.Linear(c[1], num_classes, bias=False)),
            ("Softmax", nn.LogSoftmax(-1)),
        ]))

    def encode(self, pos, batch):
        """Run one date through the encoder. Returns the output of each layer: [(pos, batch, x)] x 5."""
        x = torch.ones(pos.shape[0], 1, device=pos.device, dtype=pos.dtype)  # set_input: add_ones
        levels = []
        for layer in self.down_modules:
            pos, batch, x = layer(pos, batch, x)
            levels.append((pos, batch, x))
        return levels

    def forward(self, data_dict):
        pos2, pos1 = data_dict["coord"], data_dict["coord_t1"]
        batch2 = offset_to_batch(data_dict["offset"])
        batch1 = offset_to_batch(data_dict["offset_t1"])

        enc1 = self.encode(pos1, batch1)   # date 1 ("PC at T0" in Fig. 2)
        enc2 = self.encode(pos2, batch2)   # date 2 ("PC at T1" in Fig. 2), shared weights

        diffs = []                         # nearest-point difference at each scale (Eq. 4)
        for (p1, b1, x1), (p2, b2, x2) in zip(enc1, enc2):
            nn_idx = nearest_neighbor(p1, b1, p2, b2)
            x1 = torch.cat([x1, x1.new_zeros(1, x1.shape[1])])   # shadow row: used if a sample has no date-1 points
            diffs.append((p2, b2, x2 - x1.index_select(0, nn_idx)))

        data = diffs[-1]                   # deepest difference starts the decoder
        for i, up in enumerate(self.up_modules):
            data = up(data, diffs[-2 - i])
        return self.FC_layer(data[2])      # [N, num_classes] log-probabilities


def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
