"""KPConv operator and blocks, plain PyTorch, written from the papers and Iris's code as specification.

Attribute names (kp_conv, bn.batch_norm, unary_1, unary_2, shortcut_op, blocks, K_points, weight)
are kept identical to torch-points3d so that Iris de Gelis's checkpoint loads with strict=True.

Iris repo correspondence:
  kpconv_op       -> torch_points3d/modules/KPConv/convolution_ops.py : KPConv_ops (rigid, linear, sum)
  KPConvLayer     -> torch_points3d/modules/KPConv/kernels.py         : KPConvLayer
  FastBatchNorm1d -> torch_points3d/core/common_modules/base_modules.py : FastBatchNorm1d
  SimpleBlock     -> torch_points3d/modules/KPConv/blocks.py          : SimpleBlock
  ResnetBBlock    -> torch_points3d/modules/KPConv/blocks.py          : ResnetBBlock
  KPDualBlock     -> torch_points3d/modules/KPConv/blocks.py          : KPDualBlock
"""
import math
import torch
from torch import nn

from .spatial_ops import grid_subsample, radius_neighbors


def kpconv_op(query_pos, support_pos, neighbors, x, K_points, weight, kp_extent):
    """Rigid KPConv with linear influence and sum aggregation (the configuration Iris used).

    query_pos [N,3], support_pos [N0,3], neighbors [N,M] (shadow index = N0),
    x [N0,Cin], K_points [K,3], weight [K,Cin,Cout], kp_extent = influence distance sigma.
    Returns [N, Cout].
    """
    shadow_pos = support_pos.new_full((1, 3), 1e6)
    support_pos = torch.cat([support_pos, shadow_pos], dim=0)
    x = torch.cat([x, x.new_zeros(1, x.shape[1])], dim=0)

    rel = support_pos[neighbors] - query_pos.unsqueeze(1)                 # [N,M,3]
    # |rel - k|^2 = |rel|^2 - 2 rel.k + |k|^2, avoids building an [N,M,K,3] tensor (about 2x faster)
    sq = (rel * rel).sum(-1, keepdim=True) - 2.0 * rel @ K_points.t() + (K_points * K_points).sum(-1)
    dist = torch.sqrt(torch.clamp(sq, min=0.0))                            # [N,M,K]
    influence = torch.clamp(1.0 - dist / kp_extent, min=0.0)               # [N,M,K]
    # index_select instead of x[neighbors]: same values, but its backward is an index_add instead of a
    # sort-based index_put, which profiled at ~70 % of the backward pass
    feats = x.index_select(0, neighbors.reshape(-1)).view(*neighbors.shape, x.shape[1])  # [N,M,Cin]
    weighted = torch.einsum("nmk,nmc->nkc", influence, feats)              # [N,K,Cin]
    return torch.einsum("nkc,kco->no", weighted, weight)                   # [N,Cout]


def placeholder_kernel_points(n_kernel_points, radius):
    """Deterministic kernel disposition: one centre point + a Fibonacci sphere.

    ONLY a placeholder so the model can be built and smoke-tested. When loading Iris's
    checkpoint, K_points are overwritten by hers (they are saved in the state_dict, and her
    original ones were randomly rotated at creation, so they cannot be regenerated).
    For training from scratch, port kernel_point_optimization_debug / load_kernels
    (torch_points3d/modules/KPConv/kernel_utils.py) instead.
    """
    n = n_kernel_points - 1
    i = torch.arange(n, dtype=torch.float) + 0.5
    phi = torch.acos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    pts = torch.stack([torch.cos(theta) * torch.sin(phi), torch.sin(theta) * torch.sin(phi), torch.cos(phi)], 1)
    pts = torch.cat([torch.zeros(1, 3), pts * 0.66 * radius], dim=0)
    return pts


class KPConvLayer(nn.Module):
    INFLUENCE_TO_RADIUS = 1.5  # kernel radius = 1.5 * point influence (kernels.py)

    def __init__(self, num_inputs, num_outputs, point_influence, n_kernel_points=25):
        super().__init__()
        self.point_influence = point_influence
        self.kernel_radius = self.INFLUENCE_TO_RADIUS * point_influence
        self.K_points = nn.Parameter(placeholder_kernel_points(n_kernel_points, self.kernel_radius),
                                     requires_grad=False)
        w = torch.empty(n_kernel_points, num_inputs, num_outputs)
        nn.init.xavier_normal_(w)
        self.weight = nn.Parameter(w)

    def forward(self, query_pos, support_pos, neighbors, x):
        return kpconv_op(query_pos, support_pos, neighbors, x, self.K_points, self.weight,
                         self.point_influence)

    def extra_repr(self):
        return (f"in={self.weight.shape[1]}, out={self.weight.shape[2]}, K={self.weight.shape[0]}, "
                f"influence={self.point_influence:g}, kernel_radius={self.kernel_radius:g}")


class FastBatchNorm1d(nn.Module):
    """Same parameters as torch-points3d's wrapper (stored under .batch_norm), same result on [N,C]."""

    def __init__(self, num_features, momentum=0.02):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(num_features, momentum=momentum)

    def forward(self, x):
        return self.batch_norm(x)


class SimpleBlock(nn.Module):
    """KPConv -> BatchNorm -> LeakyReLU(0.1). Strided if grid_size != prev_grid_size."""
    RIGID_DENSITY = 2.5  # neighbour search radius = 2.5 * sigma * prev_grid_size

    def __init__(self, num_inputs, num_outputs, grid_size, prev_grid_size, max_num_neighbors,
                 n_kernel_points=25, sigma=1.0, bn_momentum=0.02):
        super().__init__()
        self.kp_conv = KPConvLayer(num_inputs, num_outputs, point_influence=prev_grid_size * sigma,
                                   n_kernel_points=n_kernel_points)
        self.bn = FastBatchNorm1d(num_outputs, momentum=bn_momentum)
        self.activation = nn.LeakyReLU(negative_slope=0.1)
        self.grid_size = grid_size
        self.is_strided = grid_size != prev_grid_size
        self.search_radius = self.RIGID_DENSITY * sigma * prev_grid_size
        self.max_num_neighbors = max_num_neighbors

    def forward(self, pos, batch, x):
        if self.is_strided:
            q_pos, q_batch, _ = grid_subsample(pos, batch, self.grid_size)
        else:
            q_pos, q_batch = pos, batch
        nbrs = radius_neighbors(pos, batch, q_pos, q_batch, self.search_radius, self.max_num_neighbors)
        x = self.activation(self.bn(self.kp_conv(q_pos, pos, nbrs, x)))
        return q_pos, q_batch, x, nbrs


class ResnetBBlock(nn.Module):
    """Bottleneck ResNet block: unary_1 -> SimpleBlock -> unary_2, plus shortcut.

    As in Iris's code: the shortcut is max-pooled over the neighbourhood when strided,
    and NO activation is applied after the sum (self.activation exists but is unused there).
    """

    def __init__(self, num_inputs, num_outputs, grid_size, prev_grid_size, max_num_neighbors,
                 has_bottleneck=True, n_kernel_points=25, bn_momentum=0.02):
        super().__init__()
        d_2 = num_outputs // 4
        self.has_bottleneck = has_bottleneck
        kp_in, kp_out = (d_2, d_2) if has_bottleneck else (num_inputs, num_outputs)
        self.kp_conv = SimpleBlock(kp_in, kp_out, grid_size, prev_grid_size, max_num_neighbors,
                                   n_kernel_points=n_kernel_points, bn_momentum=bn_momentum)
        act = nn.LeakyReLU(negative_slope=0.1)
        if has_bottleneck:
            self.unary_1 = nn.Sequential(nn.Linear(num_inputs, d_2, bias=False),
                                         FastBatchNorm1d(d_2, momentum=bn_momentum), act)
            self.unary_2 = nn.Sequential(nn.Linear(d_2, num_outputs, bias=False),
                                         FastBatchNorm1d(num_outputs, momentum=bn_momentum), act)
        if num_inputs != num_outputs:
            self.shortcut_op = nn.Sequential(nn.Linear(num_inputs, num_outputs, bias=False),
                                             FastBatchNorm1d(num_outputs, momentum=bn_momentum))
        else:
            self.shortcut_op = nn.Identity()
        self.is_strided = self.kp_conv.is_strided

    def forward(self, pos, batch, x):
        shortcut = x
        h = self.unary_1(x) if self.has_bottleneck else x
        q_pos, q_batch, h, nbrs = self.kp_conv(pos, batch, h)
        if self.has_bottleneck:
            h = self.unary_2(h)
        if self.is_strided:  # max-pool the input features over each new point's neighbourhood
            shortcut = torch.cat([shortcut, shortcut.new_zeros(1, shortcut.shape[1])], dim=0)
            shortcut = shortcut.index_select(0, nbrs.reshape(-1)).view(*nbrs.shape, -1).max(dim=1)[0]
        return q_pos, q_batch, h + self.shortcut_op(shortcut), nbrs


class KPDualBlock(nn.Module):
    """One encoder layer: two blocks run one after the other (block 0 strided except in layer 0)."""

    def __init__(self, block_names, down_conv_nn, grid_size, prev_grid_size, has_bottleneck,
                 max_num_neighbors, n_kernel_points=25):
        super().__init__()
        classes = {"SimpleBlock": SimpleBlock, "ResnetBBlock": ResnetBBlock}
        self.blocks = nn.ModuleList()
        for i, name in enumerate(block_names):
            kwargs = dict(grid_size=grid_size[i], prev_grid_size=prev_grid_size[i],
                          max_num_neighbors=max_num_neighbors[i], n_kernel_points=n_kernel_points)
            if name == "ResnetBBlock":
                kwargs["has_bottleneck"] = has_bottleneck[i]
            self.blocks.append(classes[name](*down_conv_nn[i], **kwargs))

    def forward(self, pos, batch, x):
        for block in self.blocks:
            pos, batch, x, _ = block(pos, batch, x)
        return pos, batch, x
