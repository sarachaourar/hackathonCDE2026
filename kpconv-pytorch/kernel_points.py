"""Spherical kernel point placement for KPConv (Thomas et al., ICCV 2019).

Adapted from IdeGelis/torch-points3d-SiameseKPConv
(torch_points3d/modules/KPConv/kernel_utils.py).

BSD License Notice:
  Copyright (c) 2020, Principia Labs Ltd
  (nicolas.chaulet@gmail.com & thomas.chaton.ai@gmail.com)
  All rights reserved.
  Redistribution and use in source and binary forms, with or without
  modification, are permitted under the terms of the BSD open source license.
"""

import numpy as np


def create_kernel_points(
    radius: float,
    num_kpoints: int,
    dimension: int = 3,
    fixed: str = "center",
    seed: int = 42,
) -> np.ndarray:
    """Optimize `num_kpoints` evenly distributed kernel points inside a sphere of `radius`.

    Uses electrostatic repulsion + radial attraction, matching KPConv's
    `kernel_point_optimization_debug` routine. When loading Iris de Gélis's
    pretrained weights, `K_points` is overwritten by the checkpoint's exact tensor.

    Args:
        radius: Sphere radius in metres (typically 1.5 * point_influence).
        num_kpoints: Number of kernel points K (25 in Iris's SiameseKPConv config).
        dimension: Spatial dimension (3).
        fixed: Which points stay fixed ('center', 'verticals', or 'none').
        seed: Random seed for reproducible initialization.

    Returns:
        (num_kpoints, dimension) float32 numpy array of kernel point coordinates.
    """
    rng = np.random.default_rng(seed)

    # Initial points inside the unit sphere
    points = rng.uniform(-1.0, 1.0, size=(num_kpoints, dimension)).astype(np.float64)
    norms = np.linalg.norm(points, axis=1, keepdims=True) + 1e-12
    points = points / norms * rng.uniform(0.2, 0.9, size=(num_kpoints, 1))

    if fixed == "center":
        points[0] = 0.0
    elif fixed == "verticals":
        points[0] = 0.0
        if num_kpoints >= 3:
            points[1] = np.array([0.0, 0.0, 2.0 / 3.0])
            points[2] = np.array([0.0, 0.0, -2.0 / 3.0])

    # Iterative potential-energy minimization (repulsion between points + attraction to center)
    lr = 1e-2
    for _ in range(300):
        # Pairwise differences: (K, K, D)
        diff = points[:, None, :] - points[None, :, :]
        dist_sq = np.sum(diff ** 2, axis=-1) + 1e-6
        np.fill_diagonal(dist_sq, np.inf)
        dist_3 = dist_sq * np.sqrt(dist_sq)

        # Repulsive gradient + harmonic attraction toward origin
        grad_rep = -np.sum(diff / dist_3[:, :, None], axis=1)
        grad_att = points
        grad = grad_rep + grad_att

        if fixed == "center":
            grad[0] = 0.0
        elif fixed == "verticals":
            grad[:3] = 0.0

        points = points - lr * grad

        # Keep points inside unit sphere
        r = np.linalg.norm(points, axis=1, keepdims=True)
        outside = r > 1.0
        points = np.where(outside, points / (r + 1e-12), points)

    # Rescale so outer points sit at `radius` (matching KPConv convention)
    max_r = np.max(np.linalg.norm(points, axis=1))
    if max_r > 1e-8:
        points = points * (radius / max_r)

    return points.astype(np.float32)
