"""Run the equivalence tests of our reimplementation against Iris de Gelis's own code.

    python run_reference_layer_test.py [--iris-ref PATH_OR_URL]

Without --iris-ref, clones https://github.com/IdeGelis/torch-points3d-SiameseKPConv
into ./iris_ref (shallow) if needed. The reference package is built by
reference_layer_test.py, which replaces only her compiled kernels
(torch_points_kernels) with stubs that call our own spatial ops.

Checks (same as the test notebook, sections 4 and 12):
  1. operator: our kpconv_op vs her KPConv_ops on identical inputs (~1e-5);
  2. layers: each of the 5 encoder blocks gives the same output as her
     KPDualBlock with identical weights, strict state_dict load.
"""
import argparse
import os
import subprocess
import sys

import torch

from spatial_ops import radius_neighbors
from kpconv import kpconv_op
import reference_kpconv_ops as ref_ops
from reference_layer_test import compare_layers

IRIS_URL = "https://github.com/IdeGelis/torch-points3d-SiameseKPConv.git"


def fake_cylinder(n, seed, radius=50.0):
    """Synthetic 50 m 'cylinder' of points: disc in xy, buildings on 30% of points."""
    g = torch.Generator().manual_seed(seed)
    r = radius * torch.sqrt(torch.rand(n, generator=g)); t = 2 * torch.pi * torch.rand(n, generator=g)
    z = torch.where(torch.rand(n, generator=g) < 0.3, 20 * torch.rand(n, generator=g), torch.zeros(n))
    return torch.stack([radius + r * torch.cos(t), radius + r * torch.sin(t), z], 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iris-ref", default="iris_ref", help="path to a checkout of Iris's repo (cloned if missing)")
    args = p.parse_args()

    if not os.path.isdir(os.path.join(args.iris_ref, "torch_points3d")):
        print(f"cloning reference repo into {args.iris_ref} ...")
        subprocess.check_call(["git", "clone", "-q", "--depth", "1", IRIS_URL, args.iris_ref])

    torch.manual_seed(0)
    pos = torch.cat([fake_cylinder(3000, 1), fake_cylinder(2500, 2)])
    batch = torch.cat([torch.zeros(3000, dtype=torch.long), torch.ones(2500, dtype=torch.long)])

    nbrs = radius_neighbors(pos, batch, pos, batch, radius=2.5, max_num_neighbors=25)
    x, K, W = torch.randn(len(pos), 16), torch.randn(25, 3), torch.randn(25, 16, 32)
    ours = kpconv_op(pos, pos, nbrs, x, K, W, kp_extent=1.0)
    ref = ref_ops.KPConv_ops(pos, pos, nbrs.clone(), x, K, W, 1.0, "linear", "sum")
    err = (ours - ref).abs().max().item()
    print(f"operator: max |ours - reference| = {err:.1e} (output scale {ref.abs().max().item():.1f})")
    assert err < 1e-3, "operator differs from the reference"
    print("operator matches Iris's KPConv_ops.")

    compare_layers(args.iris_ref, pos, batch)
    print("ALL REFERENCE TESTS PASSED")


if __name__ == "__main__":
    sys.exit(main())
