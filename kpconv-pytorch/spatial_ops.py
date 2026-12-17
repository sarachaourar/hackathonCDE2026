"""Plain-PyTorch spatial operations for point clouds (no compiled C++/CUDA extensions).

Provides Pointcept offset <-> batch conversions, 3D voxel grid subsampling,
radius neighbor search, and k-NN search backed by SciPy's cKDTree so the code
runs identically on CPU, Google Colab, and Linux GPU clusters.
"""

from typing import Optional, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree


def offset_to_batch(offset: torch.Tensor) -> torch.Tensor:
    """Convert Pointcept cumulative point counts [B] to per-point batch indices [N]."""
    offset = offset.to(dtype=torch.long)
    counts = torch.empty_like(offset)
    counts[0] = offset[0]
    if offset.numel() > 1:
        counts[1:] = offset[1:] - offset[:-1]
    return torch.repeat_interleave(
        torch.arange(offset.numel(), device=offset.device, dtype=torch.long),
        counts,
    )


def batch_to_offset(batch: torch.Tensor, batch_size: Optional[int] = None) -> torch.Tensor:
    """Convert per-point batch indices [N] to Pointcept cumulative counts [B]."""
    if batch_size is None:
        batch_size = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
    counts = torch.bincount(batch.to(dtype=torch.long), minlength=batch_size)
    return torch.cumsum(counts, dim=0)


def grid_subsample(
    coord: torch.Tensor,
    feat: Optional[torch.Tensor],
    batch: torch.Tensor,
    grid_size: float,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Subsample a batched point cloud by averaging points inside each 3D voxel.

    Matches torch-points3d GridSampling3D behavior in plain PyTorch.

    Args:
        coord: (N, 3) float32 coordinates in metres.
        feat: (N, C) float32 features or None.
        batch: (N,) int64 batch indices.
        grid_size: Voxel edge length in metres.

    Returns:
        sub_coord: (N_sub, 3) float32 averaged voxel coordinates.
        sub_feat: (N_sub, C) float32 averaged voxel features (or None if feat is None).
        sub_batch: (N_sub,) int64 batch indices for each output voxel.
    """
    device = coord.device
    voxel_coords = torch.floor(coord / grid_size).to(torch.long)
    # Combine (batch, vx, vy, vz) into a 4-column integer key and deduplicate
    keys = torch.cat([batch.unsqueeze(1), voxel_coords], dim=1)
    unique_keys, inverse_idx, counts = torch.unique(
        keys, dim=0, return_inverse=True, return_counts=True
    )

    num_voxels = unique_keys.shape[0]
    counts_f = counts.to(coord.dtype).unsqueeze(1)

    sub_coord = torch.zeros((num_voxels, coord.shape[1]), device=device, dtype=coord.dtype)
    sub_coord.index_add_(0, inverse_idx, coord)
    sub_coord = sub_coord / counts_f

    sub_feat = None
    if feat is not None:
        sub_feat = torch.zeros((num_voxels, feat.shape[1]), device=device, dtype=feat.dtype)
        sub_feat.index_add_(0, inverse_idx, feat)
        sub_feat = sub_feat / counts_f

    sub_batch = unique_keys[:, 0].to(torch.long)
    return sub_coord, sub_feat, sub_batch


def radius_neighbor_search(
    support_coord: torch.Tensor,
    query_coord: torch.Tensor,
    support_batch: torch.Tensor,
    query_batch: torch.Tensor,
    radius: float,
    max_num_neighbors: int,
) -> torch.Tensor:
    """Find up to `max_num_neighbors` support points within `radius` of each query point.

    Missing neighbors are padded with `support_coord.shape[0]` (the shadow point index),
    matching torch-points3d's RadiusNeighbourFinder (PARTIAL_DENSE format).

    Args:
        support_coord: (N_s, 3) support coordinates.
        query_coord: (N_q, 3) query coordinates.
        support_batch: (N_s,) batch indices of support points.
        query_batch: (N_q,) batch indices of query points.
        radius: Search radius in metres.
        max_num_neighbors: Maximum number of neighbors K_max per query point.

    Returns:
        neighbors: (N_q, max_num_neighbors) int64 indices into `support_coord`
                   (padded with `N_s` where fewer than `max_num_neighbors` exist).
    """
    device = query_coord.device
    n_support = support_coord.shape[0]
    n_query = query_coord.shape[0]

    sup_np = support_coord.detach().cpu().numpy()
    qry_np = query_coord.detach().cpu().numpy()
    sup_b_np = support_batch.detach().cpu().numpy()
    qry_b_np = query_batch.detach().cpu().numpy()

    neighbors = np.full((n_query, max_num_neighbors), n_support, dtype=np.int64)
    batch_ids = np.unique(qry_b_np)

    for b in batch_ids:
        sup_mask = np.where(sup_b_np == b)[0]
        qry_mask = np.where(qry_b_np == b)[0]
        if sup_mask.size == 0 or qry_mask.size == 0:
            continue

        tree = cKDTree(sup_np[sup_mask])
        k_query = min(max_num_neighbors, sup_mask.size)
        dists, local_idx = tree.query(
            qry_np[qry_mask],
            k=k_query,
            distance_upper_bound=radius,
            workers=-1,
        )
        if k_query == 1:
            dists = dists[:, None]
            local_idx = local_idx[:, None]

        valid = np.isfinite(dists) & (local_idx < sup_mask.size)
        global_idx = np.where(valid, sup_mask[np.minimum(local_idx, sup_mask.size - 1)], n_support)
        neighbors[qry_mask, :k_query] = global_idx

    return torch.from_numpy(neighbors).to(device=device, dtype=torch.long)


def knn_search(
    support_coord: torch.Tensor,
    query_coord: torch.Tensor,
    support_batch: torch.Tensor,
    query_batch: torch.Tensor,
    k: int = 1,
) -> torch.Tensor:
    """Find the `k` nearest support points for each query point within the same batch item.

    Args:
        support_coord: (N_s, 3) support coordinates.
        query_coord: (N_q, 3) query coordinates.
        support_batch: (N_s,) batch indices of support points.
        query_batch: (N_q,) batch indices of query points.
        k: Number of nearest neighbors.

    Returns:
        indices: (N_q, k) int64 global indices into `support_coord`.
    """
    device = query_coord.device
    n_query = query_coord.shape[0]

    sup_np = support_coord.detach().cpu().numpy()
    qry_np = query_coord.detach().cpu().numpy()
    sup_b_np = support_batch.detach().cpu().numpy()
    qry_b_np = query_batch.detach().cpu().numpy()

    indices = np.zeros((n_query, k), dtype=np.int64)
    batch_ids = np.unique(qry_b_np)

    for b in batch_ids:
        sup_mask = np.where(sup_b_np == b)[0]
        qry_mask = np.where(qry_b_np == b)[0]
        if sup_mask.size == 0 or qry_mask.size == 0:
            continue

        tree = cKDTree(sup_np[sup_mask])
        k_eff = min(k, sup_mask.size)
        _, local_idx = tree.query(qry_np[qry_mask], k=k_eff, workers=-1)
        if k_eff == 1:
            local_idx = local_idx[:, None]
        global_idx = sup_mask[local_idx]
        if k_eff < k:
            pad = np.repeat(global_idx[:, -1:], k - k_eff, axis=1)
            global_idx = np.concatenate([global_idx, pad], axis=1)
        indices[qry_mask] = global_idx

    return torch.from_numpy(indices).to(device=device, dtype=torch.long)
