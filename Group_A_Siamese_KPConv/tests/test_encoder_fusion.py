"""Encoder Fusion SiamKPConv: parameter count (TGRS 2024 Table V), parameter names, and outputs against a
model assembled from Iris's own modules (blocks.py, base_modules.MLP, FastBatchNorm1d) wired like her
siamencfusionkpconv.py forward.  Usage: python tests/test_encoder_fusion.py <clone of SiamKPConvVariants>"""
import sys
from pathlib import Path
from collections import OrderedDict
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch, torch.nn.functional as F
from torch import nn

from siamkpconv.encoder_fusion import SiamEncFusionKPConv, SiamEncFusionSkipKPConv, CONFIG_EF
from siamkpconv.siamese_kpconv import count_parameters
from siamkpconv.spatial_ops import nearest_neighbor, batch_to_offset

for cls in (SiamEncFusionSkipKPConv, SiamEncFusionKPConv):
    print(f"{cls.__name__}: trainable parameters, 4 classes: {count_parameters(cls(num_classes=4))[0]:,}"
          f" | 7 classes: {count_parameters(cls(num_classes=7))[0]:,}")
assert count_parameters(SiamEncFusionSkipKPConv(num_classes=4))[0] == 39_841_152   # TGRS 2024 Table V

if len(sys.argv) < 2:
    print("(pass a clone of torch-points3d-SiamKPConvVariants to compare with Iris's modules)"); sys.exit()

from reference_layer_test import build_reference_package, _Data
blocks = build_reference_package(sys.argv[1])
from torch_points3d.core.common_modules.base_modules import MLP, FastBatchNorm1d as RefBN

dl0, C = 1.0, CONFIG_EF


def ref_encoder(down_conv_nn):
    ml = nn.ModuleList()
    for i in range(5):
        ml.append(blocks.KPDualBlock(
            block_names=C["block_names"][i], down_conv_nn=down_conv_nn[i],
            grid_size=[f * dl0 for f in C["grid_factor"][i]], prev_grid_size=[f * dl0 for f in C["prev_grid_factor"][i]],
            has_bottleneck=C["has_bottleneck"][i], max_num_neighbors=C["max_num_neighbors"][i],
            deformable=[False, False], add_one=False, n_kernel_points=25))
    return ml


class RefUp(nn.Module):  # FPModule_PD: holds MLP as .nn
    def __init__(self, up_conv_nn):
        super().__init__(); self.nn = MLP(up_conv_nn, bn_momentum=0.02, bias=False)


class RefEF(nn.Module):  # parameter layout of SiamEncFusionKPConv / SkipKPConv in Iris's code
    def __init__(self, num_classes=7, skip_concat=False):
        super().__init__()
        self.skip_concat = skip_concat
        self.down_modules_1 = ref_encoder(C["down_conv_nn_1"])
        self.down_modules_2 = ref_encoder(C["down_conv_nn_2"])
        self.inner_modules = nn.ModuleList([nn.Identity()])
        self.up_modules = nn.ModuleList([RefUp(u) for u in C["up_conv_nn_skip" if skip_concat else "up_conv_nn"]])
        self.FC_layer = nn.Sequential()
        self.FC_layer.add_module("1", nn.Sequential(nn.Linear(64, 64, bias=False), RefBN(64, momentum=0.02), nn.LeakyReLU(0.2)))
        self.FC_layer.add_module("Dropout", nn.Dropout(p=0.5))
        self.FC_layer.add_module("Class", nn.Linear(64, num_classes, bias=False))
        self.FC_layer.add_module("Softmax", nn.LogSoftmax(-1))

    def forward(self, data0, data1):  # transcription of siamencfusionkpconv.py forward (knn k=1 -> nearest_neighbor)
        stack_down = []
        for i in range(len(self.down_modules_1) - 1):
            data0 = self.down_modules_1[i](data0); data1 = self.down_modules_2[i](data1)
            nn_ = nearest_neighbor(data0.pos, data0.batch, data1.pos, data1.batch)
            diff = data1.clone(); diff.x = data1.x - data0.x[nn_, :]
            if not self.skip_concat:
                stack_down.append(diff)
            data1.x = torch.cat((data1.x, diff.x), axis=1)
            if self.skip_concat:
                stack_down.append(data1)
        data0 = self.down_modules_1[-1](data0); data1 = self.down_modules_2[-1](data1)
        nn_ = nearest_neighbor(data0.pos, data0.batch, data1.pos, data1.batch)
        data = data1.clone(); data.x = data1.x - data0.x[nn_, :]
        data.x = torch.cat((data1.x, data.x), axis=1)
        for up in self.up_modules:  # FPModule_PD: knn_interpolate(k=1) then cat with skip, then MLP
            skip = stack_down.pop()
            idx = nearest_neighbor(data.pos, data.batch, skip.pos, skip.batch)
            x = up.nn(torch.cat([data.x[idx], skip.x], dim=1))
            data = _Data(pos=skip.pos, batch=skip.batch, x=x)
        return self.FC_layer(data.x)


def fake_cylinder(n, seed):
    g = torch.Generator().manual_seed(seed)
    r = 50 * torch.sqrt(torch.rand(n, generator=g)); t = 2 * torch.pi * torch.rand(n, generator=g)
    z = torch.where(torch.rand(n, generator=g) < .3, 20 * torch.rand(n, generator=g), torch.zeros(n))
    return torch.stack([50 + r * torch.cos(t), 50 + r * torch.sin(t), z], 1)


p1 = torch.cat([fake_cylinder(1800, 1), fake_cylinder(1500, 2)]); b1 = torch.cat([torch.zeros(1800), torch.ones(1500)]).long()
p2 = torch.cat([fake_cylinder(2000, 3), fake_cylinder(1700, 4)]); b2 = torch.cat([torch.zeros(2000), torch.ones(1700)]).long()
from siamkpconv.encoder_fusion import build_from_state_dict
for skip_concat, cls in [(False, SiamEncFusionKPConv), (True, SiamEncFusionSkipKPConv)]:
    torch.manual_seed(0)
    ref = RefEF(skip_concat=skip_concat).eval()
    for m in ref.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.running_mean.uniform_(-0.3, 0.3); m.running_var.uniform_(0.5, 2.0)
    ours = build_from_state_dict(ref.state_dict()).eval()
    assert type(ours) is cls
    ours.load_state_dict(ref.state_dict(), strict=True)
    with torch.no_grad():
        r = ref(_Data(pos=p1, batch=b1, x=torch.ones(len(p1), 1)), _Data(pos=p2, batch=b2, x=torch.ones(len(p2), 1)))
        o = ours(dict(coord=p2, offset=batch_to_offset(b2), coord_t1=p1, offset_t1=batch_to_offset(b1)))
    err = (o - r).abs().max().item()
    print(f"{cls.__name__}: variant detected from weights, strict load ok ({len(ref.state_dict())} tensors), "
          f"max |ours - Iris-module reference| = {err:.1e}")
    assert err < 1e-3

ours.train()
out = ours(dict(coord=p2, offset=batch_to_offset(b2), coord_t1=p1[:1800], offset_t1=torch.tensor([1800, 1800])))
F.nll_loss(out, torch.randint(0, 7, (len(p2),))).backward()
print("train step with an empty date 1 in the second sample: ok")
print("ENCODER FUSION TESTS PASSED")
