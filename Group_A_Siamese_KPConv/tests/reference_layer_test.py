"""Optional, stronger test: run Iris's own KPDualBlock code (blocks.py, kernels.py, convolution_ops.py,
copied unchanged from her repository) next to ours, with identical weights, on the same points.

Only the compiled parts of torch-points3d are replaced by small stubs that call our own
grid subsampling and radius search, so this test checks the block logic (bottleneck order,
strided shortcut, batch norm, activations) and that our parameter names load with strict=True.
It does NOT test the neighbour search itself against torch_points_kernels.
"""
import os, sys, shutil, tempfile
import torch

_STUBS = {
    "modules/KPConv/__init__.py": "from .blocks import *\n",
    "core/common_modules/__init__.py": "from .base_modules import *\n",
    "modules/KPConv/kernel_utils.py": (
        "import numpy as np\n"
        "def kernel_point_optimization_debug(*a, **k): raise NotImplementedError\n"
        "def load_kernels(radius, num_kpoints, num_kernels, dimension, fixed):\n"
        "    return np.random.RandomState(0).uniform(-radius, radius, (num_kernels, num_kpoints, dimension))\n"),
    "models/base_model.py": "import torch\nclass BaseInternalLossModule(torch.nn.Module): pass\n",
    "utils/enums.py": ("import enum\nclass ConvolutionFormat(enum.Enum):\n"
                       "    DENSE='dense'; PARTIAL_DENSE='partial_dense'; MESSAGE_PASSING='message_passing'\n"),
    "utils/config.py": "def is_list(e): return isinstance(e, list)\n",
    "core/base_conv/message_passing.py": "import torch\nclass GlobalBaseModule(torch.nn.Module): pass\n",
    "core/spatial_ops/__init__.py": (
        "from siamkpconv.spatial_ops import radius_neighbors\n"
        "class RadiusNeighbourFinder:\n"
        "    def __init__(self, radius, max_num_neighbors=64, conv_type=None): self.r, self.m = radius, max_num_neighbors\n"
        "    def __call__(self, x, y, batch_x=None, batch_y=None): return radius_neighbors(x, batch_x, y, batch_y, self.r, self.m)\n"),
    "core/data_transform/__init__.py": (
        "from siamkpconv.spatial_ops import grid_subsample\n"
        "class GridSampling3D:\n"
        "    def __init__(self, size, **k): self.size = size\n"
        "    def __call__(self, data):\n"
        "        out = data.__class__(); out.pos, out.batch, _ = grid_subsample(data.pos, data.batch, self.size); return out\n"),
}
_COPIED = ["modules/KPConv/blocks.py", "modules/KPConv/kernels.py", "modules/KPConv/convolution_ops.py",
           "modules/KPConv/losses.py", "core/common_modules/gathering.py", "core/common_modules/base_modules.py"]


class _Data:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def clone(self):
        return _Data(**{k: (v.clone() if torch.is_tensor(v) else v) for k, v in self.__dict__.items()})


def build_reference_package(repo_dir):
    root = tempfile.mkdtemp()
    pkg = os.path.join(root, "torch_points3d")
    for rel in _COPIED:
        os.makedirs(os.path.dirname(os.path.join(pkg, rel)), exist_ok=True)
        shutil.copy(os.path.join(repo_dir, "torch_points3d", rel), os.path.join(pkg, rel))
    for rel, text in _STUBS.items():
        os.makedirs(os.path.dirname(os.path.join(pkg, rel)), exist_ok=True)
        with open(os.path.join(pkg, rel), "w") as f:
            f.write(text)
    for d, _, _ in os.walk(pkg):
        open(os.path.join(d, "__init__.py"), "a").close()
    sys.path.insert(0, root)
    from torch_points3d.modules.KPConv import blocks
    return blocks


def compare_layers(repo_dir, pos, batch, first_subsampling=1.0):
    from siamkpconv.kpconv import KPDualBlock
    from siamkpconv.siamese_kpconv import CONFIG
    ref_blocks = build_reference_package(repo_dir)
    x = torch.ones(len(pos), 1)
    for i in range(5):
        kw = dict(block_names=CONFIG["block_names"][i], down_conv_nn=CONFIG["down_conv_nn"][i],
                  grid_size=[f * first_subsampling for f in CONFIG["grid_factor"][i]],
                  prev_grid_size=[f * first_subsampling for f in CONFIG["prev_grid_factor"][i]],
                  has_bottleneck=CONFIG["has_bottleneck"][i], max_num_neighbors=CONFIG["max_num_neighbors"][i])
        ref = ref_blocks.KPDualBlock(deformable=[False, False], add_one=False, n_kernel_points=25, **kw).eval()
        for m in ref.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.running_mean.uniform_(-0.5, 0.5); m.running_var.uniform_(0.5, 2.0)
        ours = KPDualBlock(n_kernel_points=25, **kw).eval()
        ours.load_state_dict(ref.state_dict(), strict=True)
        with torch.no_grad():
            r = ref(_Data(pos=pos, batch=batch, x=x))
            q, qb, o = ours(pos, batch, x)
        err = (o - r.x).abs().max().item()
        print(f"layer {i}: strict load ok, {len(q)} points, width {o.shape[1]}, max |ours - Iris| = {err:.1e}")
        assert torch.equal(q, r.pos) and err < 1e-3 * max(1.0, r.x.abs().max().item())
        pos, batch, x = q, qb, o
    print("All 5 encoder layers match Iris's blocks.py.")
