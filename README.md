# Group A — Siamese KPConv in plain PyTorch (tested against Iris de Gélis's code)

Reimplementation of **Siamese KPConv** (de Gélis, Lefèvre, Corpetti, ISPRS P&RS 2023,
Fig. 2) without torch-points3d: the model loads Iris's trained checkpoint and scores it
on the Urb3DCD-V2 low-density test set, for comparison with the published
**80.12 % mIoU over the 6 change classes** (Table 6) and the per-class IoUs of Table 8.
Training from scratch runs from the command line with a config file, so the same code
runs on Colab and on the lab cluster.

Everything was converted from the two group notebooks (`notebooks/`), which contain the
full explanations; each `.py` file keeps the same documentation in its docstrings, with an
**Iris repo:** section naming the file(s) of
[torch-points3d-SiameseKPConv](https://github.com/IdeGelis/torch-points3d-SiameseKPConv)
it corresponds to.

## Files and what they replace

| file | replaces (in Iris's repo) | what it does |
|---|---|---|
| `spatial_ops.py` | `core/data_transform/grid_transform.py`, `core/spatial_ops/neighbour_finder.py`, `torch_geometric.nn.knn` | grid subsampling, radius/kNN search, offset↔batch converters — no compiled kernels |
| `kpconv.py` | `modules/KPConv/convolution_ops.py`, `kernels.py`, `blocks.py` | the KPConv operator + the 5 `KPDualBlock` encoder levels |
| `siamese_kpconv.py` | `conf/models/change_detection/siamesekpconv.yaml`, `models/change_detection/siamesekpconv.py`, `core/base_conv/partial_dense.py` | the Siamese model: shared encoder on both dates, late fusion (nearest date-1 feature difference at each scale), decoder, head. Same parameter names as torch-points3d → her checkpoint loads with `strict=True` |
| `urb3dcd.py` | `datasets/change_detection/Urb3DSimulPairCylinder.py`, `pair.py` | reads Urb3DCD PLY pairs, 1 m subsampling, 50 m cylinders, Pointcept-style batch dict |
| `kernel_points.py` | `modules/KPConv/kernel_utils.py` | kernel point dispositions (repulsion optimisation, random rotation per layer, 1 % noise) |
| `urb3dcd_train.py` | same as `urb3dcd.py` + sampling/augmentation of the original trainer | class-balanced cylinders (∝ 1/√count), shared z-rotation, Gaussian noise σ = 1 cm |
| `train.py` | `trainSiamKPConv.py` + trainer loop + `conf/training/*` | SGD lr 0.01, momentum 0.98, wd 1e-3, grad clip 100, ×0.9885/epoch, 6000 cylinders/epoch, val on 3000, checkpoints `latest`+`best_miou_ch`, early stop 50, budget as CLI/config parameters |
| `evaluate.py` | `eval_SiamKPConv.py` + `conf/evalSiamKPConv.yaml` | scores a checkpoint on the test set at full resolution |
| `reference_kpconv_ops.py` | copied unchanged from her repo (BSD notice kept) | her own operator, for the equivalence test |
| `reference_layer_test.py` | builds her `blocks.py`/`kernels.py` with stubs replacing only the compiled kernels | layer-by-layer equivalence check |
| `run_reference_layer_test.py` | — | CLI runner for both equivalence tests (replaces the notebook driver cells) |
| `configs/siamkpconv_urb3dcd.yaml` | her four config files in one place | edit the three data paths, everything else matches her values |
| `notebooks/` | — | the original Colab exports (`.py`), full documentation and drivers |

## Verified (this session, CPU, before pushing)

- operator: our `kpconv_op` vs her `KPConv_ops` on identical inputs → **max difference 7.8e-05**;
- all 5 encoder layers vs her `KPDualBlock` with identical weights, `strict=True` load → **max difference ≤ 4.8e-07**;
- all modules compile; config yaml valid.

Run it yourself:
```bash
pip install -r requirements.txt
python run_reference_layer_test.py            # clones her repo to ./iris_ref if missing
```
The notebooks also report: 18,441,152 trainable parameters with 4 classes (TGRS 2024
Table V). Not checked yet (needs the real files + GPU): loading her checkpoint, score on
the real test set, training speed/memory.

## Usage

Inference with Iris's weights (see the test notebook, sections 6–13):
```python
import torch, siamese_kpconv
model = siamese_kpconv.SiameseKPConv(num_classes=7)
ck = torch.load("SiameseKPConv.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ck["models"]["best_miou_ch"], strict=True)  # same parameter names
```
Training from scratch (config file + budget parameters, runnable on the cluster):
```bash
python train.py --config configs/siamkpconv_urb3dcd.yaml --seed 0 --epochs 10 --out runs/seed0
python evaluate.py --checkpoint runs/seed0/best_miou_ch.pt --config configs/eval_inference.yaml
```
Edit `configs/siamkpconv_urb3dcd.yaml`: the three `data/*_dir` paths and `output.dir`
(use a Drive path on Colab so checkpoints survive disconnects).

### Optimised v2 configs (`configs/`)
* `configs/siamkpconv_colab_v2.yaml` — Colab Pro / Kaggle preset (150 ep × 2000 cyl, `CosineAnnealingLR`, anti-overfitting XY flips / mild scale / 5% dropout, deterministic `val_mode: full_tiles`, 1 m tile caching, `time_limit_hours: 11.0`, `grad_accum_steps` support, `training_log.csv`).
* `configs/siamkpconv_cluster_v2.yaml` — Lab GPU cluster preset (550 ep × 6000 cyl, `ExponentialLR 0.9885`, deterministic full-tile val, 1 m tile caching).
* `configs/eval_inference.yaml` — Config-driven evaluation for `evaluate.py --config configs/eval_inference.yaml` (supports `--precise_distances` and Iris / v1 / v2 checkpoints).
* `configs/interface.yaml` — Shared Pointcept / `Joint_sheet.pdf` interface contract.

## Group E's loader (`data-lidar`)

`use_data_lidar.py` runs the same model on group E's loader
(https://github.com/modiius/data-lidar): it downloads the 1 m tiles from HuggingFace,
cuts the same 50 m cylinders, and its batches already follow the Pointcept convention —
so this is a plain adapter, no format conversion. Three checks: a short training run
(NLL + class weights + L2, as in the original loss), full test-time scoring of one tile
with cylinder voting (log-probabilities index-added per tile point), per-class IoU,
mIoU over the 6 change classes and over all.

```bash
pip install "git+https://github.com/modiius/data-lidar.git"
python use_data_lidar.py                 # urb3dcd_v2, downloads tiles on first use
python use_data_lidar.py --dataset klagenfurt   # real-data transfer test (2 classes)
python use_data_lidar.py --quick         # sparse test stride for CPU smoke tests
```
Verified in this session (CPU): 18.44 M parameters (TGRS 2024 Table V), 5 training steps
on real cylinders (loss 2.098 -> 1.972), full vote scoring of LyonS.npz (159 cylinders)
with the mIoU computation running. With untrained weights the absolute scores are
meaningless — the check is that both pipelines speak the same format end to end.

## Training & evaluation notebook (hand-off)

`notebooks/colab_train.ipynb` — a Colab notebook for the whole training + evaluation
hand-off: one cell to edit (`DATASET`, with automatic path verification and a
Drive-discovery fallback if the path is wrong), a 1-epoch speed check to plan the budget,
the training run (auto-resumes after Colab disconnects via `latest.pt` on Drive), and
`evaluate.py` on the Test tiles (mIoU over the 6 change classes + over all, 1 m and full
resolution, `metrics.json`). The notebook only wires paths and budgets; the code is the
repository's command-line scripts, so the cluster runs the same thing without the notebook.

## Deliberate differences (to mention in the paper section)

- validation cylinders are drawn once (fixed seed) and reused each epoch; hers are redrawn;
- the budget is reduced (she trained up to 550 epochs on a V100); report the exact budget next to every number;
- neighbour search via one matrix product (≈10× faster on GPU); `spatial_ops.PRECISE_DISTANCES = True` switches to float64 for exact-reproduction checks.

## Licence

`reference_kpconv_ops.py` is copied from torch-points3d (BSD, notice kept in the file).
Everything else is written from the papers and her code as the specification (MIT, like
Pointcept). Cite: de Gélis, Lefèvre, Corpetti, ISPRS J. P&RS 197 (2023) 274–291.
