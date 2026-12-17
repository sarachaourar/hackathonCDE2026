"""Unit tests verifying:
1. Exact numerical equivalence between our plain-PyTorch `kpconv_ops` and the
   original `KPConv_ops` from IdeGelis/torch-points3d-SiameseKPConv (across
   linear/gaussian/constant influence and sum/closest aggregation).
2. Full `SiameseKPConv` forward & backward pass on a packed Pointcept batch
   (B=2, M != N) matching `configs/interface.yaml`.
3. `torch-points3d` FastBatchNorm1d checkpoint key mapping round-trip.

Run with:
    python kpconv-pytorch/test_kpconv.py
"""

import importlib.util
import sys
from pathlib import Path

import torch

# Allow running directly even though the folder name contains a hyphen (`kpconv-pytorch`)
PKG_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "kpconv_pytorch",
    PKG_DIR / "__init__.py",
    submodule_search_locations=[str(PKG_DIR)],
)
pkg = importlib.util.module_from_spec(spec)
sys.modules["kpconv_pytorch"] = pkg
spec.loader.exec_module(pkg)

from kpconv_pytorch.kpconv_ops import KPConvLayer, kpconv_ops
from kpconv_pytorch.siamese_kpconv import SiameseKPConv
from kpconv_pytorch.spatial_ops import radius_neighbor_search
from kpconv_pytorch.weight_loader import map_tp3d_key


def _original_kpconv_ops_reference(
    query_points,
    support_points,
    neighbors_indices,
    features,
    K_points,
    K_values,
    KP_extent,
    KP_influence,
    aggregation_mode,
):
    """Verbatim reference of IdeGelis/torch-points3d-SiameseKPConv KPConv_ops."""
    shadow_point = torch.ones_like(support_points[:1, :]) * 1e6
    support_points = torch.cat([support_points, shadow_point], dim=0)
    neighbors = support_points[neighbors_indices]
    neighbors = neighbors - query_points.unsqueeze(1)
    neighbors = neighbors.unsqueeze(2)
    differences = neighbors - K_points
    sq_distances = torch.sum(differences ** 2, dim=3)

    if KP_influence == "constant":
        all_weights = torch.ones_like(sq_distances).transpose(2, 1)
    elif KP_influence == "linear":
        all_weights = torch.clamp(1 - torch.sqrt(sq_distances) / KP_extent, min=0.0).transpose(2, 1)
    elif KP_influence == "gaussian":
        sigma = KP_extent * 0.3
        all_weights = torch.exp(-sq_distances / (2 * sigma ** 2 + 1e-9)).transpose(2, 1)
    else:
        raise ValueError(KP_influence)

    if aggregation_mode == "closest":
        neighbors_1nn = torch.argmin(sq_distances, dim=-1)
        all_weights = all_weights * torch.transpose(
            torch.nn.functional.one_hot(neighbors_1nn, K_points.shape[0]), 1, 2
        )

    features = torch.cat([features, torch.zeros_like(features[:1, :])], dim=0)
    neighborhood_features = features[neighbors_indices]
    weighted_features = torch.matmul(all_weights, neighborhood_features)
    weighted_features = weighted_features.permute(1, 0, 2)
    kernel_outputs = torch.matmul(weighted_features, K_values)
    return torch.sum(kernel_outputs, dim=0)


def test_kpconv_operator_equivalence() -> None:
    torch.manual_seed(0)
    n_support, n_query, c_in, c_out, k_pts = 200, 80, 16, 32, 25
    support_pts = torch.rand(n_support, 3) * 20.0
    query_pts = torch.rand(n_query, 3) * 20.0
    sup_b = torch.zeros(n_support, dtype=torch.long)
    qry_b = torch.zeros(n_query, dtype=torch.long)

    neighbors = radius_neighbor_search(support_pts, query_pts, sup_b, qry_b, radius=2.5, max_num_neighbors=25)
    feats = torch.randn(n_support, c_in)

    layer = KPConvLayer(num_inputs=c_in, num_outputs=c_out, point_influence=1.0, n_kernel_points=k_pts)

    for influence in ("linear", "gaussian", "constant"):
        for agg in ("sum", "closest"):
            out_new = kpconv_ops(
                query_pts, support_pts, neighbors, feats,
                layer.K_points, layer.weight,
                KP_extent=1.0, KP_influence=influence, aggregation_mode=agg,
            )
            out_ref = _original_kpconv_ops_reference(
                query_pts, support_pts, neighbors, feats,
                layer.K_points, layer.weight,
                KP_extent=1.0, KP_influence=influence, aggregation_mode=agg,
            )
            max_diff = (out_new - out_ref).abs().max().item()
            assert torch.allclose(out_new, out_ref, atol=1e-5), (
                f"Mismatch for ({influence}, {agg}): max_diff={max_diff}"
            )
    print("[PASS] test_kpconv_operator_equivalence (all 6 influence/aggregation modes, max_diff < 1e-5)")


def test_siamese_kpconv_forward_backward() -> None:
    torch.manual_seed(42)
    # Packed batch of B=2 synthetic 50 m cylinders with different point counts (M != N)
    n1_t2, n2_t2 = 160, 140
    n1_t1, n2_t1 = 150, 170
    n_total = n1_t2 + n2_t2
    m_total = n1_t1 + n2_t1

    batch = {
        "coord": torch.rand(n_total, 3) * 30.0,
        "feat": torch.ones(n_total, 1),
        "offset": torch.tensor([n1_t2, n_total], dtype=torch.long),
        "coord_t1": torch.rand(m_total, 3) * 30.0,
        "feat_t1": torch.ones(m_total, 1),
        "offset_t1": torch.tensor([n1_t1, m_total], dtype=torch.long),
        "segment": torch.randint(0, 7, (n_total,), dtype=torch.long),
    }

    model = SiameseKPConv(num_classes=7, n_kernel_points=25)
    logits = model(batch)
    assert logits.shape == (n_total, 7), f"Unexpected logits shape: {logits.shape}"
    assert torch.isfinite(logits).all(), "Non-finite values in logits!"

    loss = torch.nn.functional.cross_entropy(logits, batch["segment"], ignore_index=-100)
    loss.backward()

    grad_count = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
    trainable_count = sum(1 for p in model.parameters() if p.requires_grad)
    assert grad_count == trainable_count, f"Missing gradients: {grad_count}/{trainable_count}"
    print(f"[PASS] test_siamese_kpconv_forward_backward (logits={tuple(logits.shape)}, loss={loss.item():.4f}, grads={grad_count}/{trainable_count})")


def test_tp3d_key_mapping_roundtrip() -> None:
    model = SiameseKPConv(num_classes=7, n_kernel_points=25)
    # Simulate a torch-points3d state_dict where BatchNorm1d keys have `.batch_norm.`
    fake_tp3d = {}
    for k, v in model.state_dict().items():
        if ".bn." in k or ".1.weight" in k or ".1.bias" in k or "running_" in k or "num_batches_tracked" in k:
            parts = k.rsplit(".", 1)
            tp3d_k = f"{parts[0]}.batch_norm.{parts[1]}"
        else:
            tp3d_k = k
        fake_tp3d[tp3d_k] = v.clone()

    remapped = {map_tp3d_key(k): v for k, v in fake_tp3d.items()}
    missing, unexpected = model.load_state_dict(remapped, strict=True)
    assert not missing and not unexpected
    print(f"[PASS] test_tp3d_key_mapping_roundtrip ({len(remapped)} tensors mapped cleanly)")


if __name__ == "__main__":
    test_kpconv_operator_equivalence()
    test_siamese_kpconv_forward_backward()
    test_tp3d_key_mapping_roundtrip()
    print("\nAll tests passed!")
