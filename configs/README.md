# Group A — Configuration Files Guide

This folder contains all YAML configurations needed by **Group A (Siamese KPConv family)** for:
1. Agreeing on the shared interface with **Groups B, D, and E** (`Joint_sheet.pdf`),
2. Reimplementing **Siamese KPConv** in plain PyTorch and loading Iris de Gélis's original weights,
3. Running CLI-based inference (hand-off to **Group E** & evaluation via **Group D**), and
4. Retraining from scratch on **Google Colab** (reduced budget) and the **lab GPU cluster** (full budget via Shivam Pande).

---

## Files Overview

| File | Purpose | Used By |
| :--- | :--- | :--- |
| `interface.yaml` | Shared Pointcept-style `data_dict`, `forward()` contract, and prediction file format | Groups A, B, D, E (`Joint_sheet.pdf`) |
| `model_siamesekpconv.yaml` | Exact 5-stage Siamese KPConv architecture (matching Iris's original YAML) | Group A (`model.py`), Group E (transfer) |
| `data_urb3dcd_v2.yaml` | Urb3DCD-V2 paths, `1.0 m` grid subsampling, `50 m` cylinders, class labels & augmentations | Group A, Group E |
| `eval_inference.yaml` | Loads Iris's original weights (read-only), runs cylinder inference, saves per-tile `.npy` predictions | Group A (M2 check), Group E (hand-off) |
| `train_colab.yaml` | Reduced-budget CLI training config for Colab free tier (`30` epochs, `500` cyl/epoch) | Group A |
| `train_cluster.yaml` | Full-budget CLI training config matching `defaultUrb3D.yaml` (`550` epochs, `6000` cyl/epoch) | Shivam Pande (lab GPU cluster, Thu 10:30) |

---

## Key Design Decisions & Explanations

### 1. Why `interface.yaml` uses these exact conventions
* **Joint-minimum coordinate shift (`joint_min_shift`):** In Iris's original code (`pair.py: Pair.normalise()`), both Date 1 (`coord_t1`) and Date 2 (`coord`) are shifted by the **same** `(x_min, y_min, z_min)` computed across both clouds combined, while keeping units in **metres**.
  * *Why not centre Date 1 and Date 2 separately?* That breaks spatial alignment between the two dates.
  * *Why not scale to `[-1, 1]`?* KPConv's `1.0 m` grid size and kernel radii assume metric coordinates—rescaling would break Iris's pretrained weights.
* **Default `feat` = constant `1.0` (`N × 1`):** In Iris's `siamesekpconv.yaml`, `FEAT: 0` and the first layer input width is `FEAT + 1 = 1`. Using a single column of `1.0`s guarantees direct compatibility with Iris's weights. Optional keys (`color`, `normal`) stay separate so Group B (Utonia/Sonata) can use or zero-fill them without breaking Group A.
* **`offset` / `offset_t1` (`int64`, shape `[B]`):** Standard Pointcept packed-batch convention, allowing variable point counts ($M \neq N$) per cylinder without padding.
* **`ignore_index = -100`:** Matches PyTorch's native `CrossEntropyLoss` default.
* **Inference metadata (`point_idx`, `tile_name`):** Ignored by `model.forward()`, but essential for mapping overlapping cylinder predictions back onto the full raw Date-2 `.ply` tile in the exact point order required by Group D's evaluation script.
* **Clean `forward(data_dict) -> logits`:** Returning a single `FloatTensor` of shape `(N, num_classes)` keeps training, inference, and Group E's transfer script uniform across all models.

### 2. Critical details in `model_siamesekpconv.yaml`
These were verified directly against `IdeGelis/torch-points3d-SiameseKPConv/conf/models/change_detection/siamesekpconv.yaml`:
* **`n_kernel_points: 25`** (not 15—matching this is mandatory to load the original weights!).
* **`deformable: false`** on all 5 encoder stages—every KPConv layer is **rigid**, which significantly simplifies the plain-PyTorch reimplementation.
* **5 encoder stages** with grid sizes `1m → 2m → 4m → 8m → 16m`, channel progression `1 → 64 → 128 → 256 → 512 → 1024 → 2048`, and `bn_momentum: 0.02`.
* **Late fusion:** At each scale, for every Date-2 point, find its nearest Date-1 neighbor (`nn_k: 1`) and subtract features (`f_t2 - f_t1_nn`), then pass those differences via skip connections to the 4-stage Date-2 decoder.

### 3. Training & Inference (`train_colab.yaml`, `train_cluster.yaml`, `eval_inference.yaml`)
* **Original hyperparameters preserved:** `SGD(lr=0.01, momentum=0.98, weight_decay=1e-3)`, `grad_clip=100.0`, `ExponentialLR(gamma=0.9885)` (divides LR by 10 every 200 epochs), and `CrossEntropyLoss` with class weights + class-balanced 50 m cylinder sampling (prevents predicting `"unchanged"` everywhere).
* **Colab safety:** `save_every_epoch: true` writes checkpoints to Google Drive every epoch, and `cache_dir` stores the `1.0 m` pre-subsampled clouds so disconnects never lose progress.
* **Cluster readiness:** Both training configs expose `epochs`, `cylinders_per_epoch`, and `seed` so Shivam Pande can launch full runs from the command line without editing code:
  ```bash
  python train.py --config configs/train_colab.yaml
  python train.py --config configs/train_cluster.yaml
  python eval.py  --config configs/eval_inference.yaml
  ```
* **Original weights verification:** `strict_load: true` in `eval_inference.yaml` ensures any key/shape mismatch fails immediately rather than silently degrading accuracy. Target benchmark on Urb3DCD-V2 ALS low density: **80.12% mIoU over the 6 change classes**.
