"""Spatial operations for Siamese KPConv, in plain PyTorch (no compiled extensions).

Replaces, from Iris de Gelis's torch-points3d fork:
  - GridSampling3D(mode="mean")      torch_points3d/core/data_transform/grid_transform.py
  - RadiusNeighbourFinder            torch_points3d/core/spatial_ops/neighbour_finder.py
                                     (which calls torch_points_kernels.ball_query, mode partial_dense)
  - torch_geometric.nn.knn(k=1)      used in models/change_detection/siamesekpconv.py (forward)
                                     and core/spatial_ops/interpolate.py (KNNInterpolate, k=1)

Every search is done sample by sample (using the batch vector), so points of one
cylinder never see points of another cylinder in the same batch.
"""
import torch

PRECISE_DISTANCES = False  # True: float64 distances (slower on GPU, for exact-reproduction checks)


def offset_to_batch(offset):
    """Pointcept offset (cumulative counts, shape [B]) -> batch index per point."""
    counts = torch.diff(offset, prepend=offset.new_zeros(1))
    return torch.repeat_interleave(torch.arange(len(offset), device=offset.device), counts)


def batch_to_offset(batch):
    """Batch index per point (sorted) -> Pointcept offset."""
    return torch.cumsum(torch.bincount(batch), dim=0)


@torch.no_grad()
def grid_subsample(pos, batch, size):
    """Voxel-grid subsampling, one point per occupied cell and per sample.

    Same rule as GridSampling3D(size, mode="mean"): cell = round(pos / size),
    new position = mean of the points in the cell.
    Returns (new_pos, new_batch, cluster) where cluster[i] is the cell of input point i.
    """
    coords = torch.round(pos / size).long()
    key = torch.cat([batch.unsqueeze(1), coords], dim=1)
    uniq, cluster = torch.unique(key, dim=0, return_inverse=True)
    n = uniq.shape[0]
    counts = torch.zeros(n, device=pos.device, dtype=pos.dtype).index_add_(
        0, cluster, torch.ones_like(pos[:, 0]))
    new_pos = torch.zeros(n, 3, device=pos.device, dtype=pos.dtype).index_add_(0, cluster, pos)
    new_pos = new_pos / counts.unsqueeze(1)
    new_batch = uniq[:, 0]
    return new_pos, new_batch, cluster


def _sq_dist(q, s):
    """Squared distances [nq, ns] with one matrix product (fast on GPU).

    torch.cdist(..., "donot_use_mm_for_euclid_dist") profiled at ~30 ms per cylinder on a Colab T4 and made
    the neighbour search ~80 % of a training step. Points are centred first so float32 stays accurate
    (same neighbour sets as the exact distances in our tests); set PRECISE_DISTANCES = True for float64.
    """
    c = s.mean(0, keepdim=True)
    q, s = q - c, s - c
    if PRECISE_DISTANCES:
        q, s = q.double(), s.double()
    d = (q * q).sum(1, keepdim=True) + (s * s).sum(1) - 2.0 * (q @ s.t())
    return d.clamp_(min=0.0)


def _per_sample_slices(batch, n_samples):
    counts = torch.bincount(batch, minlength=n_samples)
    starts = torch.cumsum(counts, 0) - counts
    return starts.tolist(), counts.tolist()


@torch.no_grad()
def radius_neighbors(support_pos, support_batch, query_pos, query_batch, radius, max_num_neighbors,
                     chunk=4096):
    """For each query point, indices of up to `max_num_neighbors` support points within `radius`.

    Output: LongTensor [n_query, max_num_neighbors]. Missing neighbours are filled with the
    "shadow" index len(support_pos), as in torch-points3d (the shadow point sits at 1e6 and
    has zero features, so it contributes nothing).
    Neighbours are the closest ones, sorted by distance. NOTE: torch_points_kernels.ball_query
    may return a different subset when a neighbourhood has more than max_num_neighbors points
    (it is not guaranteed to keep the closest ones). This only matters when the cap is reached.
    Requires both batch vectors to be sorted (true for everything produced here).
    """
    n_s = support_pos.shape[0]
    out = torch.full((query_pos.shape[0], max_num_neighbors), n_s, dtype=torch.long, device=query_pos.device)
    if n_s == 0 or query_pos.shape[0] == 0:
        return out
    n_samples = int(max(support_batch.max().item(), query_batch.max().item())) + 1
    s_start, s_count = _per_sample_slices(support_batch, n_samples)
    q_start, q_count = _per_sample_slices(query_batch, n_samples)
    for b in range(n_samples):
        if q_count[b] == 0 or s_count[b] == 0:
            continue
        sp = support_pos[s_start[b]:s_start[b] + s_count[b]]
        k = min(max_num_neighbors, s_count[b])
        for c0 in range(0, q_count[b], chunk):
            qp = query_pos[q_start[b] + c0:q_start[b] + min(c0 + chunk, q_count[b])]
            d = _sq_dist(qp, sp)
            vals, idx = torch.topk(d, k, dim=1, largest=False)
            idx = idx + s_start[b]
            idx[vals > radius * radius] = n_s
            out[q_start[b] + c0:q_start[b] + c0 + qp.shape[0], :k] = idx
    return out


@torch.no_grad()
def nearest_neighbor(support_pos, support_batch, query_pos, query_batch, chunk=4096):
    """Index of the nearest support point (same sample) for every query point. [n_query]

    If a sample has no support points (e.g. a training cylinder whose date 1 is empty), its query points get
    the shadow index len(support_pos); callers append a zero row so the difference is then "date 2 minus 0".
    """
    n_s = support_pos.shape[0]
    out = torch.full((query_pos.shape[0],), n_s, dtype=torch.long, device=query_pos.device)
    if n_s == 0 or query_pos.shape[0] == 0:
        return out
    n_samples = int(max(support_batch.max().item(), query_batch.max().item())) + 1
    s_start, s_count = _per_sample_slices(support_batch, n_samples)
    q_start, q_count = _per_sample_slices(query_batch, n_samples)
    for b in range(n_samples):
        if q_count[b] == 0 or s_count[b] == 0:
            continue
        sp = support_pos[s_start[b]:s_start[b] + s_count[b]]
        for c0 in range(0, q_count[b], chunk):
            qp = query_pos[q_start[b] + c0:q_start[b] + min(c0 + chunk, q_count[b])]
            d = _sq_dist(qp, sp)
            out[q_start[b] + c0:q_start[b] + c0 + qp.shape[0]] = d.argmin(dim=1) + s_start[b]
    return out
