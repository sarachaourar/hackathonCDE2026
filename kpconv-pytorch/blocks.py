"""KPConv building blocks (SimpleBlock, ResnetBBlock, KPDualBlock, FPModule).

Translated from IdeGelis/torch-points3d-SiameseKPConv:
  - torch_points3d/modules/KPConv/blocks.py
  - torch_points3d/core/base_conv/partial_dense.py (FPModule_PD)

BSD License Notice:
  Copyright (c) 2020, Principia Labs Ltd
  (nicolas.chaulet@gmail.com & thomas.chaton.ai@gmail.com)
  All rights reserved.
  Redistribution and use in source and binary forms, with or without
  modification, are permitted under the terms of the BSD open source license.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import torch.nn as nn

from .kpconv_ops import KPConvLayer
from .spatial_ops import grid_subsample, knn_search, radius_neighbor_search


@dataclass
class PointState:
    """Lightweight internal state passed between encoder/decoder stages."""
    pos: torch.Tensor                  # (N, 3) float32
    x: torch.Tensor                    # (N, C) float32
    batch: torch.Tensor                # (N,) int64
    idx_neighbors: Optional[torch.Tensor] = None  # (N_q, M) cached for strided shortcut


class SimpleBlock(nn.Module):
    """KPConv -> BatchNorm1d -> LeakyReLU(0.1), with optional strided grid subsampling."""

    RIGID_DENSITY = 2.5

    def __init__(
        self,
        down_conv_nn: Sequence[int],
        grid_size: float,
        prev_grid_size: float,
        sigma: float = 1.0,
        max_num_neighbors: int = 25,
        n_kernel_points: int = 25,
        bn_momentum: float = 0.02,
        add_one: bool = False,
    ):
        super().__init__()
        assert len(down_conv_nn) == 2
        num_inputs, num_outputs = down_conv_nn

        self.grid_size = grid_size
        self.prev_grid_size = prev_grid_size
        self.is_strided = prev_grid_size != grid_size
        self.search_radius = self.RIGID_DENSITY * sigma * prev_grid_size
        self.max_num_neighbors = max_num_neighbors

        self.kp_conv = KPConvLayer(
            num_inputs=num_inputs,
            num_outputs=num_outputs,
            point_influence=prev_grid_size * sigma,
            n_kernel_points=n_kernel_points,
            add_one=add_one,
        )
        self.bn = nn.BatchNorm1d(num_outputs, momentum=bn_momentum)
        self.activation = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, state: PointState) -> PointState:
        if self.is_strided:
            q_pos, _, q_batch = grid_subsample(state.pos, None, state.batch, self.grid_size)
        else:
            q_pos, q_batch = state.pos, state.batch

        idx_neighbors = radius_neighbor_search(
            support_coord=state.pos,
            query_coord=q_pos,
            support_batch=state.batch,
            query_batch=q_batch,
            radius=self.search_radius,
            max_num_neighbors=self.max_num_neighbors,
        )

        x = self.kp_conv(q_pos, state.pos, idx_neighbors, state.x)
        x = self.bn(x)
        x = self.activation(x)

        return PointState(pos=q_pos, x=x, batch=q_batch, idx_neighbors=idx_neighbors)


class ResnetBBlock(nn.Module):
    """Residual KPConv bottleneck block matching torch-points3d ResnetBBlock."""

    def __init__(
        self,
        down_conv_nn: Sequence[int],
        grid_size: float,
        prev_grid_size: float,
        sigma: float = 1.0,
        max_num_neighbors: int = 25,
        n_kernel_points: int = 25,
        has_bottleneck: bool = True,
        bn_momentum: float = 0.02,
        add_one: bool = False,
    ):
        super().__init__()
        if len(down_conv_nn) == 2:
            num_inputs, num_outputs = down_conv_nn
            d_2 = num_outputs // 4
        else:
            num_inputs, d_2, num_outputs = down_conv_nn

        self.is_strided = prev_grid_size != grid_size
        self.has_bottleneck = has_bottleneck
        activation = nn.LeakyReLU(negative_slope=0.1)

        kp_size = [d_2, d_2] if has_bottleneck else [num_inputs, num_outputs]
        self.kp_conv = SimpleBlock(
            down_conv_nn=kp_size,
            grid_size=grid_size,
            prev_grid_size=prev_grid_size,
            sigma=sigma,
            max_num_neighbors=max_num_neighbors,
            n_kernel_points=n_kernel_points,
            bn_momentum=bn_momentum,
            add_one=add_one,
        )

        if has_bottleneck:
            self.unary_1 = nn.Sequential(
                nn.Linear(num_inputs, d_2, bias=False),
                nn.BatchNorm1d(d_2, momentum=bn_momentum),
                activation,
            )
            self.unary_2 = nn.Sequential(
                nn.Linear(d_2, num_outputs, bias=False),
                nn.BatchNorm1d(num_outputs, momentum=bn_momentum),
                activation,
            )

        if num_inputs != num_outputs:
            self.shortcut_op = nn.Sequential(
                nn.Linear(num_inputs, num_outputs, bias=False),
                nn.BatchNorm1d(num_outputs, momentum=bn_momentum),
            )
        else:
            self.shortcut_op = nn.Identity()

    def forward(self, state: PointState) -> PointState:
        shortcut_x = state.x
        x_in = self.unary_1(state.x) if self.has_bottleneck else state.x

        out = self.kp_conv(PointState(pos=state.pos, x=x_in, batch=state.batch))
        if self.has_bottleneck:
            out.x = self.unary_2(out.x)

        if self.is_strided:
            # Max-pool shortcut features over the exact same neighborhoods (with zero shadow row)
            shadow = torch.zeros_like(shortcut_x[:1, :])
            shortcut_padded = torch.cat([shortcut_x, shadow], dim=0)
            shortcut_x = torch.max(shortcut_padded[out.idx_neighbors], dim=1)[0]

        shortcut = self.shortcut_op(shortcut_x)
        out.x = out.x + shortcut
        return out


class KPDualBlock(nn.Module):
    """Two consecutive KPConv blocks forming one encoder stage."""

    _BLOCK_REGISTRY = {
        "SimpleBlock": SimpleBlock,
        "ResnetBBlock": ResnetBBlock,
    }

    def __init__(
        self,
        block_names: Sequence[str],
        down_conv_nn: Sequence[Sequence[int]],
        grid_size: Sequence[float],
        prev_grid_size: Sequence[float],
        has_bottleneck: Sequence[bool],
        max_num_neighbors: Sequence[int],
        n_kernel_points: int = 25,
        bn_momentum: float = 0.02,
    ):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i, name in enumerate(block_names):
            cls = self._BLOCK_REGISTRY[name]
            kwargs = dict(
                down_conv_nn=down_conv_nn[i],
                grid_size=grid_size[i],
                prev_grid_size=prev_grid_size[i],
                max_num_neighbors=max_num_neighbors[i],
                n_kernel_points=n_kernel_points,
                bn_momentum=bn_momentum,
            )
            if name == "ResnetBBlock":
                kwargs["has_bottleneck"] = has_bottleneck[i]
            self.blocks.append(cls(**kwargs))

    def forward(self, state: PointState) -> PointState:
        for block in self.blocks:
            state = block(state)
        return state


class FPModule(nn.Module):
    """Decoder upsampling block (k-NN interpolation + skip concat + MLP).

    Matches torch-points3d FPModule_PD with up_k=1 and MLP(bias=False, LeakyReLU(0.2)).
    """

    def __init__(self, up_conv_nn: Sequence[int], up_k: int = 1, bn_momentum: float = 0.02):
        super().__init__()
        self.up_k = up_k
        layers: List[nn.Module] = []
        for i in range(1, len(up_conv_nn)):
            layers.append(
                nn.Sequential(
                    nn.Linear(up_conv_nn[i - 1], up_conv_nn[i], bias=False),
                    nn.BatchNorm1d(up_conv_nn[i], momentum=bn_momentum),
                    nn.LeakyReLU(negative_slope=0.2),
                )
            )
        self.nn = nn.Sequential(*layers)

    def forward(self, coarse: PointState, skip: PointState) -> PointState:
        nn_idx = knn_search(
            support_coord=coarse.pos,
            query_coord=skip.pos,
            support_batch=coarse.batch,
            query_batch=skip.batch,
            k=self.up_k,
        )
        if self.up_k == 1:
            x_up = coarse.x[nn_idx[:, 0]]
        else:
            x_up = coarse.x[nn_idx].mean(dim=1)

        x = torch.cat([x_up, skip.x], dim=1)
        x = self.nn(x)
        return PointState(pos=skip.pos, x=x, batch=skip.batch)
