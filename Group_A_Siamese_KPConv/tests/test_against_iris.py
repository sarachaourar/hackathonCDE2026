"""Operator test and layer-by-layer test against Iris's original code.

    git clone --depth 1 https://github.com/IdeGelis/torch-points3d-SiameseKPConv.git ../iris_ref
    python tests/test_against_iris.py ../iris_ref
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import reference_kpconv_ops as ref_ops
from siamkpconv.kpconv import kpconv_op
from siamkpconv.spatial_ops import radius_neighbors
from reference_layer_test import compare_layers


def fake_cylinder(n, seed, radius=50.0):
    g = torch.Generator().manual_seed(seed)
    r = radius * torch.sqrt(torch.rand(n, generator=g)); t = 2 * torch.pi * torch.rand(n, generator=g)
    z = torch.where(torch.rand(n, generator=g) < 0.3, 20 * torch.rand(n, generator=g), torch.zeros(n))
    return torch.stack([radius + r * torch.cos(t), radius + r * torch.sin(t), z], 1)


pos = torch.cat([fake_cylinder(3000, 1), fake_cylinder(2500, 2)])
batch = torch.cat([torch.zeros(3000, dtype=torch.long), torch.ones(2500, dtype=torch.long)])
nbrs = radius_neighbors(pos, batch, pos, batch, 2.5, 25)
x, K, W = torch.randn(len(pos), 16), torch.randn(25, 3), torch.randn(25, 16, 32)
ours = kpconv_op(pos, pos, nbrs, x, K, W, 1.0)
ref = ref_ops.KPConv_ops(pos, pos, nbrs.clone(), x, K, W, 1.0, "linear", "sum")
err, scale = (ours - ref).abs().max().item(), ref.abs().max().item()
print(f"operator: max |ours - Iris| = {err:.1e} (output scale {scale:.1f})")
assert err < 1e-3 * max(1.0, scale)
if len(sys.argv) > 1:
    compare_layers(sys.argv[1], pos, batch)
else:
    print("(pass the path of a clone of Iris's repository to also compare the 5 encoder layers)")
