"""Kernel point dispositions for training from scratch, ported from KPConv / torch-points3d.

Iris repo correspondence:
  optimize_kernel_points -> torch_points3d/modules/KPConv/kernel_utils.py : kernel_point_optimization_debug
  load_kernel_points     -> same file : load_kernels (fixed="center": random 3D rotation + 1 % noise)
  init_kernel_points     -> torch_points3d/modules/KPConv/kernels.py : KPConvLayer.__init__ (num_kernels=1)

Not needed to run Iris's checkpoint (her K_points are stored in it). Needed for retraining:
the placeholder points in kpconv.py are only for smoke tests.
The disposition (unit sphere, 25 points, centre fixed) is optimised once and cached to a .npy file,
like the k_025_center.ply file the original code writes; each layer then gets its own random rotation.
"""
import os
import numpy as np
import torch


def optimize_kernel_points(num_points, num_kernels=100, dimension=3, rng=None):
    """Repulsion-potential optimisation of `num_kernels` candidate kernels (radius 1, centre point fixed).
    Same algorithm and constants as kernel_point_optimization_debug(fixed="center", ratio=1)."""
    rng = np.random.default_rng() if rng is None else rng
    radius0, diameter0 = 1.0, 2.0
    moving_factor, continuous_moving_decay, thresh, clip = 1e-2, 0.9995, 1e-5, 0.05 * radius0

    kp = rng.random((num_kernels * num_points - 1, dimension)) * diameter0 - radius0
    while kp.shape[0] < num_kernels * num_points:
        new = rng.random((num_kernels * num_points - 1, dimension)) * diameter0 - radius0
        kp = np.vstack((kp, new))
        kp = kp[np.sum(kp ** 2, axis=1) < 0.5 * radius0 ** 2, :]
    kp = kp[: num_kernels * num_points].reshape((num_kernels, num_points, -1))
    kp[:, 0, :] *= 0  # fixed centre

    saved = np.zeros((10000, num_kernels))
    old = np.zeros((num_kernels, num_points))
    for it in range(10000):
        A, B = np.expand_dims(kp, 2), np.expand_dims(kp, 1)
        interd2 = np.sum((A - B) ** 2, axis=-1)
        inter_grads = np.sum((A - B) / (np.expand_dims(interd2, -1) ** 1.5 + 1e-6), axis=1)
        grads = inter_grads + 10 * kp
        norms = np.sqrt(np.sum(grads ** 2, axis=-1))
        saved[it, :] = np.max(norms, axis=1)
        if np.max(np.abs(old[:, 1:] - norms[:, 1:])) < thresh:
            break
        old = norms
        moving = np.minimum(moving_factor * norms, clip)
        moving[:, 0] = 0
        kp -= np.expand_dims(moving, -1) * grads / np.expand_dims(norms + 1e-6, -1)
        moving_factor *= continuous_moving_decay

    r = np.sqrt(np.sum(kp ** 2, axis=-1))
    kp *= 1.0 / np.mean(r[:, 1:])          # mean distance of non-centre points = 1
    best = np.argmin(saved[-1, :])         # as in load_kernels (row -1; 0 for all if stopped early)
    return kp[best]


def load_kernel_points(radius, num_points, cache_dir=".", rng=None):
    """Unit disposition from cache (optimised once), scaled to `radius`, randomly rotated, plus noise."""
    rng = np.random.default_rng() if rng is None else rng
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"k_{num_points:03d}_center.npy")
    if os.path.exists(path):
        unit = np.load(path)
    else:
        unit = optimize_kernel_points(num_points, rng=rng)
        np.save(path, unit)

    u = v = np.ones(3)
    while abs(np.dot(u, v)) > 0.99:  # two random non-parallel unit vectors -> rotation matrix
        u = rng.random(3) * 2 - 1; u /= np.linalg.norm(u) + 1e-9
        v = rng.random(3) * 2 - 1; v /= np.linalg.norm(v) + 1e-9
    v = v - np.dot(u, v) * u
    v /= np.linalg.norm(v) + 1e-9
    R = np.stack((u, v, np.cross(u, v)), axis=-1)
    k = (radius * unit) @ R
    k = k + rng.normal(scale=radius * 0.01, size=k.shape)
    return k


@torch.no_grad()
def init_kernel_points(model, cache_dir=".", seed=0):
    """Replace every KPConvLayer's placeholder K_points with a proper disposition (call before training)."""
    from .kpconv import KPConvLayer
    rng = np.random.default_rng(seed)
    n = 0
    for m in model.modules():
        if isinstance(m, KPConvLayer):
            k = load_kernel_points(m.kernel_radius, m.K_points.shape[0], cache_dir, rng)
            m.K_points.copy_(torch.as_tensor(k, dtype=m.K_points.dtype))
            n += 1
    return n
