"""Plain-PyTorch Siamese KPConv following Pointcept's data conventions.

Model interface:
    logits = model(data_dict)  # returns (N, num_classes) FloatTensor for Date-2 points

Translated from IdeGelis/torch-points3d-SiameseKPConv:
  - torch_points3d/models/change_detection/siamesekpconv.py
  - conf/models/change_detection/siamesekpconv.yaml

BSD License Notice:
  Copyright (c) 2020, Principia Labs Ltd
  (nicolas.chaulet@gmail.com & thomas.chaton.ai@gmail.com)
  All rights reserved.
  Redistribution and use in source and binary forms, with or without
  modification, are permitted under the terms of the BSD open source license.
"""

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from .blocks import FPModule, KPDualBlock, PointState
from .spatial_ops import knn_search, offset_to_batch


DEFAULT_ENCODER_STAGES: List[Dict[str, Any]] = [
    {
        "blocks": ["SimpleBlock", "ResnetBBlock"],
        "channels": [[1, 64], [64, 128]],
        "prev_grid_size": [1.0, 1.0],
        "grid_size": [1.0, 1.0],
        "has_bottleneck": [False, True],
        "max_num_neighbors": [25, 25],
    },
    {
        "blocks": ["ResnetBBlock", "ResnetBBlock"],
        "channels": [[128, 128], [128, 256]],
        "prev_grid_size": [1.0, 2.0],
        "grid_size": [2.0, 2.0],
        "has_bottleneck": [True, True],
        "max_num_neighbors": [25, 30],
    },
    {
        "blocks": ["ResnetBBlock", "ResnetBBlock"],
        "channels": [[256, 256], [256, 512]],
        "prev_grid_size": [2.0, 4.0],
        "grid_size": [4.0, 4.0],
        "has_bottleneck": [True, True],
        "max_num_neighbors": [30, 38],
    },
    {
        "blocks": ["ResnetBBlock", "ResnetBBlock"],
        "channels": [[512, 512], [512, 1024]],
        "prev_grid_size": [4.0, 8.0],
        "grid_size": [8.0, 8.0],
        "has_bottleneck": [True, True],
        "max_num_neighbors": [38, 38],
    },
    {
        "blocks": ["ResnetBBlock", "ResnetBBlock"],
        "channels": [[1024, 1024], [1024, 2048]],
        "prev_grid_size": [8.0, 16.0],
        "grid_size": [16.0, 16.0],
        "has_bottleneck": [True, True],
        "max_num_neighbors": [38, 38],
    },
]

DEFAULT_DECODER_CHANNELS: List[List[int]] = [
    [3072, 512],
    [1024, 256],
    [512, 128],
    [256, 64],
]


class SiameseKPConv(nn.Module):
    """Siamese KPConv (late fusion) for 3D point cloud change segmentation.

    Processes Date-1 and Date-2 point clouds through a shared 5-stage KPConv
    encoder, computes nearest-neighbor feature differences (f_t2 - f_t1_nn) at
    each scale, and decodes on Date-2 geometry to produce per-point change logits.
    """

    def __init__(
        self,
        num_classes: int = 7,
        n_kernel_points: int = 25,
        bn_momentum: float = 0.02,
        dropout: float = 0.5,
        encoder_stages: Optional[Sequence[Dict[str, Any]]] = None,
        decoder_channels: Optional[Sequence[Sequence[int]]] = None,
        up_k: Sequence[int] = (1, 1, 1, 1),
        head_channels: Sequence[int] = (64, 64),
    ):
        super().__init__()
        self.num_classes = num_classes
        stages = list(encoder_stages) if encoder_stages is not None else DEFAULT_ENCODER_STAGES
        dec_ch = list(decoder_channels) if decoder_channels is not None else DEFAULT_DECODER_CHANNELS

        # Shared Siamese encoder (5 KPDualBlocks)
        self.down_modules = nn.ModuleList(
            [
                KPDualBlock(
                    block_names=s["blocks"],
                    down_conv_nn=s["channels"],
                    grid_size=s["grid_size"],
                    prev_grid_size=s["prev_grid_size"],
                    has_bottleneck=s["has_bottleneck"],
                    max_num_neighbors=s["max_num_neighbors"],
                    n_kernel_points=n_kernel_points,
                    bn_momentum=bn_momentum,
                )
                for s in stages
            ]
        )

        # Decoder on Date-2 geometry (4 FPModules)
        self.up_modules = nn.ModuleList(
            [
                FPModule(up_conv_nn=ch, up_k=k, bn_momentum=bn_momentum)
                for ch, k in zip(dec_ch, up_k)
            ]
        )

        # Classification head matching torch-points3d FC_layer structure (outputs raw logits)
        fc_layers: "OrderedDict[str, nn.Module]" = OrderedDict()
        in_feat = head_channels[0]
        for i in range(1, len(head_channels)):
            fc_layers[str(i)] = nn.Sequential(
                nn.Linear(in_feat, head_channels[i], bias=False),
                nn.BatchNorm1d(head_channels[i], momentum=bn_momentum),
                nn.LeakyReLU(negative_slope=0.2),
            )
            in_feat = head_channels[i]
        if dropout and dropout > 0:
            fc_layers["Dropout"] = nn.Dropout(p=dropout)
        fc_layers["Class"] = nn.Linear(in_feat, num_classes, bias=False)
        self.FC_layer = nn.Sequential(fc_layers)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "SiameseKPConv":
        """Build SiameseKPConv from a loaded `configs/model_siamesekpconv.yaml` dict."""
        m = cfg.get("model", cfg)
        return cls(
            num_classes=m.get("num_classes", 7),
            n_kernel_points=m.get("kpconv", {}).get("n_kernel_points", 25),
            bn_momentum=m.get("bn_momentum", 0.02),
            dropout=m.get("head", {}).get("dropout", 0.5),
            encoder_stages=m.get("encoder", {}).get("stages", None),
            decoder_channels=m.get("decoder", {}).get("channels", None),
            up_k=m.get("decoder", {}).get("up_k", (1, 1, 1, 1)),
            head_channels=m.get("head", {}).get("mlp_channels", (64, 64)),
        )

    @staticmethod
    def _feature_difference(state_t1: PointState, state_t2: PointState) -> PointState:
        """For each Date-2 point, subtract the feature of its nearest Date-1 point."""
        nn_idx = knn_search(
            support_coord=state_t1.pos,
            query_coord=state_t2.pos,
            support_batch=state_t1.batch,
            query_batch=state_t2.batch,
            k=1,
        )
        diff_x = state_t2.x - state_t1.x[nn_idx[:, 0]]
        return PointState(pos=state_t2.pos, x=diff_x, batch=state_t2.batch)

    def forward(self, data_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Run Siamese KPConv on a Pointcept-style bi-temporal batch dict.

        Args:
            data_dict: Must contain:
                - 'coord': (N, 3) float32 Date-2 coordinates (metres, joint-min shifted)
                - 'feat': (N, C) float32 Date-2 features (default C=1, all ones)
                - 'offset': (B,) int64 cumulative Date-2 point counts
                - 'coord_t1': (M, 3) float32 Date-1 coordinates
                - 'feat_t1': (M, C) float32 Date-1 features
                - 'offset_t1': (B,) int64 cumulative Date-1 point counts

        Returns:
            logits: (N, num_classes) float32 per-point class logits for Date 2.
        """
        batch_t2 = offset_to_batch(data_dict["offset"])
        batch_t1 = offset_to_batch(data_dict["offset_t1"])

        state_t1 = PointState(pos=data_dict["coord_t1"], x=data_dict["feat_t1"], batch=batch_t1)
        state_t2 = PointState(pos=data_dict["coord"], x=data_dict["feat"], batch=batch_t2)

        stack_down: List[PointState] = []

        # Encoder stages 0 .. L-2: save feature differences as skip connections
        for i in range(len(self.down_modules) - 1):
            state_t1 = self.down_modules[i](state_t1)
            state_t2 = self.down_modules[i](state_t2)
            stack_down.append(self._feature_difference(state_t1, state_t2))

        # Bottleneck stage L-1
        state_t1 = self.down_modules[-1](state_t1)
        state_t2 = self.down_modules[-1](state_t2)
        state = self._feature_difference(state_t1, state_t2)

        # Decoder stages on Date-2 geometry
        for up_module in self.up_modules:
            skip = stack_down.pop()
            state = up_module(state, skip)

        logits = self.FC_layer(state.x)
        return logits
