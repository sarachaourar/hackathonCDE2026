"""Plain-PyTorch Kernel Point Convolution (KPConv) operator and layer.

Translated from IdeGelis/torch-points3d-SiameseKPConv:
  - torch_points3d/modules/KPConv/convolution_ops.py
  - torch_points3d/modules/KPConv/kernels.py

BSD License Notice:
  Copyright (c) 2020, Principia Labs Ltd
  (nicolas.chaulet@gmail.com & thomas.chaton.ai@gmail.com)
  All rights reserved.
  Redistribution and use in source and binary forms, with or without
  modification, are permitted under the terms of the BSD open source license.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from .kernel_points import create_kernel_points


def radius_gaussian(sq_r: torch.Tensor, sig: float, eps: float = 1e-9) -> torch.Tensor:
    """Gaussian correlation function over squared distances."""
    return torch.exp(-sq_r / (2.0 * (sig ** 2) + eps))


def kpconv_ops(
    query_points: torch.Tensor,
    support_points: torch.Tensor,
    neighbors_indices: torch.Tensor,
    features: torch.Tensor,
    K_points: torch.Tensor,
    K_values: torch.Tensor,
    KP_extent: float,
    KP_influence: str = "linear",
    aggregation_mode: str = "sum",
) -> torch.Tensor:
    """Rigid Kernel Point Convolution (Thomas et al., ICCV 2019).

    Args:
        query_points: (N_q, 3) query coordinates.
        support_points: (N_s, 3) support coordinates.
        neighbors_indices: (N_q, M) int64 neighbor indices into `support_points`,
            with `N_s` indicating a padded shadow neighbor.
        features: (N_s, C_in) input features at support points.
        K_points: (K, 3) kernel point coordinates.
        K_values: (K, C_in, C_out) learnable kernel weights.
        KP_extent: Influence radius (sigma * prev_grid_size) of each kernel point.
        KP_influence: 'linear', 'constant', or 'gaussian'.
        aggregation_mode: 'sum' or 'closest'.

    Returns:
        output_features: (N_q, C_out) convolved features at query points.
    """
    # Append a far-away shadow point (1e6) so padded neighbor indices get 0 weight
    shadow_point = torch.ones_like(support_points[:1, :]) * 1e6
    support_points_padded = torch.cat([support_points, shadow_point], dim=0)

    # Gather neighbor coordinates: (N_q, M, 3)
    neighbors = support_points_padded[neighbors_indices]

    # Center each neighborhood around its query point: (N_q, M, 3)
    neighbors = neighbors - query_points.unsqueeze(1)

    # Relative vectors to each kernel point: (N_q, M, K, 3)
    differences = neighbors.unsqueeze(2) - K_points.view(1, 1, -1, 3)

    # Squared Euclidean distances: (N_q, M, K)
    sq_distances = torch.sum(differences ** 2, dim=3)

    # Compute kernel point influence weights: (N_q, K, M)
    if KP_influence == "constant":
        all_weights = torch.ones_like(sq_distances).transpose(2, 1)
    elif KP_influence == "linear":
        all_weights = torch.clamp(1.0 - torch.sqrt(sq_distances) / KP_extent, min=0.0)
        all_weights = all_weights.transpose(2, 1)
    elif KP_influence == "gaussian":
        sigma = KP_extent * 0.3
        all_weights = radius_gaussian(sq_distances, sigma).transpose(2, 1)
    else:
        raise ValueError(f"Unknown KP_influence: {KP_influence}")

    if aggregation_mode == "closest":
        neighbors_1nn = torch.argmin(sq_distances, dim=-1)
        one_hot = F.one_hot(neighbors_1nn, K_points.shape[0]).to(all_weights.dtype)
        all_weights = all_weights * one_hot.transpose(1, 2)
    elif aggregation_mode != "sum":
        raise ValueError(f"Unknown aggregation_mode: {aggregation_mode}")

    # Append a zero shadow feature row for padded neighbor indices
    features_padded = torch.cat([features, torch.zeros_like(features[:1, :])], dim=0)

    # Gather neighbor features: (N_q, M, C_in)
    neighborhood_features = features_padded[neighbors_indices]

    # Weighted sum per kernel point: (N_q, K, C_in)
    weighted_features = torch.matmul(all_weights, neighborhood_features)

    # Apply per-kernel-point weight matrices: (K, N_q, C_in) @ (K, C_in, C_out) -> (K, N_q, C_out)
    weighted_features = weighted_features.permute(1, 0, 2)
    kernel_outputs = torch.matmul(weighted_features, K_values)

    # Sum across kernel points -> (N_q, C_out)
    output_features = torch.sum(kernel_outputs, dim=0)
    return output_features


class KPConvLayer(nn.Module):
    """Rigid KPConv layer matching torch-points3d parameter names (`K_points`, `weight`)."""

    _INFLUENCE_TO_RADIUS = 1.5

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        point_influence: float,
        n_kernel_points: int = 25,
        fixed: str = "center",
        KP_influence: str = "linear",
        aggregation_mode: str = "sum",
        dimension: int = 3,
        add_one: bool = False,
    ):
        super().__init__()
        self.kernel_radius = self._INFLUENCE_TO_RADIUS * point_influence
        self.point_influence = point_influence
        self.add_one = add_one
        self.num_inputs = num_inputs + (1 if add_one else 0)
        self.num_outputs = num_outputs
        self.KP_influence = KP_influence
        self.n_kernel_points = n_kernel_points
        self.aggregation_mode = aggregation_mode

        K_points_np = create_kernel_points(
            radius=self.kernel_radius,
            num_kpoints=n_kernel_points,
            dimension=dimension,
            fixed=fixed,
        )
        self.K_points = Parameter(
            torch.from_numpy(K_points_np).to(torch.float32),
            requires_grad=False,
        )

        weights = torch.empty((n_kernel_points, self.num_inputs, num_outputs), dtype=torch.float32)
        nn.init.xavier_normal_(weights)
        self.weight = Parameter(weights)

    def forward(
        self,
        query_points: torch.Tensor,
        support_points: torch.Tensor,
        neighbors: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if self.add_one:
            ones = torch.ones((support_points.shape[0], 1), dtype=support_points.dtype, device=support_points.device)
            x = torch.cat([ones.to(x.dtype), x], dim=-1) if x is not None else ones

        return kpconv_ops(
            query_points=query_points,
            support_points=support_points,
            neighbors_indices=neighbors,
            features=x,
            K_points=self.K_points,
            K_values=self.weight,
            KP_extent=self.point_influence,
            KP_influence=self.KP_influence,
            aggregation_mode=self.aggregation_mode,
        )
