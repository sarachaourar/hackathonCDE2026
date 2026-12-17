# Group A — Siamese KPConv in Plain PyTorch (v2)

Plain-PyTorch reimplementation of **Siamese KPConv** (de Gélis, Lefèvre, Corpetti, *ISPRS J. P&RS* 2023) following Pointcept's packed-batch convention (`coord`, `feat`, `offset`, `coord_t1`, `feat_t1`, `offset_t1`, `segment`) with zero compiled C++/CUDA extensions.

---

## Repository Structure

```text
.
├── README.md
├── configs/
│   ├── README.md                 # Detailed explanation of config design & conventions
│   ├── interface.yaml            # Shared Pointcept data_dict & forward() contract
│   ├── model_siamesekpconv.yaml  # 5-stage Siamese KPConv architecture (25 rigid kernel points)
│   ├── data_urb3dcd_v2.yaml      # Urb3DCD-V2 ALS low-density (1-Lidar05) paths & preprocessing
│   ├── eval_inference.yaml       # Evaluation / inference config for Iris's original weights
│   ├── train_colab.yaml          # Training config for Google Colab Pro (150 ep × 1500 cyl/ep)
│   └── train_cluster.yaml        # Full-budget cluster config (550 ep × 6000 cyl/ep)
└── kpconv-pytorch/
    ├── __init__.py
    ├── spatial_ops.py            # Grid subsampling, radius/kNN search, offset ↔ batch utils
    ├── kernel_points.py          # Rigid KPConv kernel-point disposition (25 points)
    ├── kpconv_ops.py             # Plain-PyTorch KPConv operator & layer
    ├── blocks.py                 # SimpleBlock, ResnetBBlock, KPDualBlock, FPModule
    ├── siamese_kpconv.py         # SiameseKPConv model (forward(data_dict) -> logits)
    ├── weight_loader.py          # Read-only loader & CLI inspector for original torch-points3d weights
    ├── infer.py                  # CLI inference & evaluation (.npy predictions + metrics)
    ├── train.py                  # CLI training script (Cosine / Exponential LR, full-tile val, resume)
    ├── test_kpconv.py            # Unit tests (operator, forward pass, weight-key mapping)
    └── requirements.txt
```

---

## Setup

Requires Python 3.10+ and PyTorch 2.0+. Run all commands from the repository root:

```bash
pip install -r kpconv-pytorch/requirements.txt
```

---

## 1. Verify Installation (Unit Tests)

Run the standalone test suite (checks the KPConv operator, full SiameseKPConv forward pass with packed variable-length batches `M != N`, and parameter-key mapping):

```bash
python kpconv-pytorch/test_kpconv.py
```

To inspect an original `torch-points3d` checkpoint (`SiameseKPConv.pt`) and verify key/shape matching without modifying it:

```bash
python kpconv-pytorch/weight_loader.py \
    --checkpoint /path/to/SiameseKPConv.pt \
    --weight-key best_miou_ch
```

---

## 2. Configure Data & Output Paths

Update the paths in `configs/data_urb3dcd_v2.yaml` (`dataset.paths.root_dir`, `cache_dir`) and `configs/eval_inference.yaml` (`checkpoint.path`, `output.predictions_dir`) for your environment (Colab Drive or cluster). Alternatively, pass `--data-root`, `--output-dir`, or `--checkpoint` directly on the CLI.

Expected dataset directory layout (`1-Lidar05`):
```text
<root_dir>/
├── Train/   # Date-1 / Date-2 PLY tile pairs
├── Val/
└── Test/
```

---

## 3. Inference & Evaluation

### Evaluate Iris de Gélis's original weights (Urb3DCD-V2 Test)
```bash
python kpconv-pytorch/infer.py --config configs/eval_inference.yaml
```

You can also override paths directly from the CLI:
```bash
python kpconv-pytorch/infer.py \
    --config configs/eval_inference.yaml \
    --checkpoint /path/to/SiameseKPConv.pt \
    --data-dir /path/to/1-Lidar05/Test \
    --output-dir predictions/siamesekpconv_orig \
    --device cuda
```

### Evaluate a checkpoint trained with `train.py`
Pass `--retrained` when evaluating checkpoints saved by `kpconv-pytorch/train.py` (e.g. `best_miou_ch.pt` or `latest.pt`):

```bash
python kpconv-pytorch/infer.py \
    --checkpoint runs/siamesekpconv_colab/best_miou_ch.pt \
    --retrained \
    --data-dir /path/to/1-Lidar05/Test \
    --output-dir predictions/siamesekpconv_retrained \
    --device cuda
```

### Run on a single tile pair
```bash
python kpconv-pytorch/infer.py \
    --checkpoint runs/siamesekpconv_colab/best_miou_ch.pt \
    --retrained \
    --t1 /path/to/tile_date1.ply \
    --t2 /path/to/tile_date2.ply \
    --output-dir predictions/single_tile \
    --device cuda
```

Per-tile `.npy` predictions (`int64`, matching raw Date-2 point order) are written to `--output-dir`.

---

## 4. Training from Scratch

### Google Colab Pro (reduced budget: 150 epochs × 1,500 cylinders/epoch, CosineAnnealingLR)
```bash
python kpconv-pytorch/train.py --config configs/train_colab.yaml
```

### Lab GPU Cluster (full budget: 550 epochs × 6,000 cylinders/epoch, ExponentialLR `0.9885`)
```bash
python kpconv-pytorch/train.py --config configs/train_cluster.yaml
```

### Resuming after a disconnect / timeout
Checkpoints (`latest.pt` and `best_miou_ch.pt`) are saved to `experiment.output_dir` every epoch. Resume with:

```bash
python kpconv-pytorch/train.py \
    --config configs/train_colab.yaml \
    --resume /path/to/output_dir/latest.pt
```

### Common CLI Overrides
All budget and path parameters can be overridden without editing YAML files:

```bash
python kpconv-pytorch/train.py \
    --config configs/train_cluster.yaml \
    --data-root /path/to/1-Lidar05 \
    --output-dir runs/seed42 \
    --epochs 150 \
    --cylinders-per-epoch 1500 \
    --batch-size 8 \
    --seed 42 \
    --device cuda
```

---

## Citation

- de Gélis, I., Lefèvre, S., & Corpetti, T. (2023). *Siamese KPConv: 3D multiple change detection from raw point clouds using deep learning*. ISPRS Journal of Photogrammetry and Remote Sensing, 197, 274–291.
- Thomas, H., et al. (2019). *KPConv: Flexible and Deformable Convolution for Point Clouds*. ICCV.
