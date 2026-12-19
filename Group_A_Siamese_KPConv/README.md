# Group A - Siamese KPConv and Encoder Fusion SiamKPConv in modern PyTorch: do they still reproduce?

## 0. What this is
This folder reimplements two of Iris de Gélis's change detection models in plain PyTorch, with no compiled extensions:
- Siamese KPConv (ISPRS P&RS 2023);
- Encoder Fusion SiamKPConv (IEEE TGRS 2024).

Both load her original weights with `strict=True` and reproduce her published test scores on Urb3DCD-V2 (low-density ALS, `1-Lidar05`). The same code retrains either model from scratch.

| Model | Ours, original weights (mIoU_ch) | Published | Δ |
|---|---|---|---|
| Siamese KPConv | **80.68** | 80.12 (ISPRS 2023, Table 6) | +0.56 |
| Encoder Fusion SiamKPConv | **85.85** | 85.19 (TGRS 2024) | +0.66 |
| Siamese KPConv retrained, 3 seeds × 35 epochs | 78.18 ± 0.57 | – | reduced budget |

mIoU_ch is the mean IoU over the 6 change classes, scored on every point of the test tiles.

## 1. Setup
```
# 1. install PyTorch for your GPU: https://pytorch.org (RTX 50-series: CUDA 12.8 or newer)
# 2. from the repository root:
pip install -e Group_A_Siamese_KPConv          # package "siamkpconv" + numpy scipy plyfile pyyaml omegaconf
```
Tested with Python 3.10 and PyTorch 2.12 (CUDA 13.0) on an RTX 5070 laptop GPU, Windows 11.

If Python aborts with `OMP: Error #15` (Windows, conda), run `conda env config vars set KMP_DUPLICATE_LIB_OK=TRUE` in that environment.

## 2. Data and weights
Unzip the shared Drive files into these folders at the repository root (both are gitignored):
```
data/1-Lidar05/{Train,Val,Test}/<tile>/pointCloud0.ply, pointCloud1.ply   # from 1-Lidar05.zip
weights/SiameseKPConv.pt                                                  # Iris's checkpoints
weights/SiamEncFusionSkipKPConv.pt
```
All commands below find these folders themselves, from the repository root or from `Group_A_Siamese_KPConv/`.

## 3. Reproduce the published scores with Iris's weights
```
python Group_A_Siamese_KPConv/scripts/reproduce.py
```
This runs both models: about 4 min each on an RTX 5070, about 15 min on a T4. For each model it prints the per-class IoU next to the published values. It ends with PASS or FAIL per model (mIoU_ch within 1 point of the paper) and exits with code 0 only if both pass. It writes `results/<checkpoint>/metrics.json` and one `<tile>.npy` per test tile.

One model at a time:
```
python Group_A_Siamese_KPConv/scripts/evaluate.py --checkpoint weights/SiameseKPConv.pt             # 80.68
python Group_A_Siamese_KPConv/scripts/evaluate.py --checkpoint weights/SiamEncFusionSkipKPConv.pt   # 85.85
```
The architecture is read from the checkpoint's tensors.

To see what a checkpoint contains, and whether it matches our model tensor by tensor without loading it into a run:
```
python Group_A_Siamese_KPConv/scripts/inspect_checkpoint.py --checkpoint weights/SiameseKPConv.pt   # 239/239 tensors, STRICT LOAD OK
```
It prints the stored weight sets and Iris's `run_config`. Add `--list` for every tensor name and shape.

Expected per-class output for Siamese KPConv. The paper column is ISPRS 2023, Table 8:

| | ours, full resolution | ours, 1 m | paper | Δ |
|---|---|---|---|---|
| unchanged | 96.03 | 96.02 | 95.82 | +0.21 |
| new building | 87.42 | 87.15 | 86.68 | +0.74 |
| demolition | 78.83 | 78.56 | 78.66 | +0.17 |
| new vegetation | 93.85 | 93.81 | 93.16 | +0.69 |
| vegetation growth | 65.62 | 65.55 | 65.17 | +0.45 |
| missing vegetation | 65.89 | 65.06 | 65.46 | +0.43 |
| mobile object | 92.47 | 92.54 | 91.55 | +0.92 |
| **mIoU_ch** | **80.68** | 80.45 | 80.12 | +0.56 |

Expected per-class output for Encoder Fusion SiamKPConv. The paper column is TGRS 2024, Table III, the mean of 3 runs:

| | ours, full resolution | ours, 1 m | paper | Δ |
|---|---|---|---|---|
| unchanged | 97.50 | 97.50 | 97.47 | +0.03 |
| new building | 96.83 | 96.75 | 96.68 | +0.15 |
| demolition | 82.33 | 82.11 | 82.29 | +0.04 |
| new vegetation | 96.95 | 96.97 | 96.52 | +0.43 |
| vegetation growth | 69.41 | 69.62 | 67.76 | +1.65 |
| missing vegetation | 74.76 | 74.29 | 73.50 | +1.26 |
| mobile object | 94.81 | 94.86 | 94.37 | +0.44 |
| **mIoU_ch** | **85.85** | 85.77 | 85.19 | +0.66 |

The paper's standard deviations over its 3 runs are in `results/published_iris.csv`. For vegetation growth it is 1.51, so our +1.65 is only slightly more than one standard deviation.

## 4. Retrain from scratch (full budget)
One config per model. Each config holds Iris's settings: SGD with lr 0.01, 6000 cylinders per epoch, up to 550 epochs, and early stopping after 50 epochs without validation improvement.
```
python Group_A_Siamese_KPConv/scripts/train.py --config Group_A_Siamese_KPConv/configs/siamkpconv.yaml --seed 0
python Group_A_Siamese_KPConv/scripts/train.py --config Group_A_Siamese_KPConv/configs/encoder_fusion.yaml --seed 0
```
Use `--seed 1` and `--seed 2` for the other seeds. Each run writes to `runs/<model>_seed<N>/`, which holds:
- `latest.pt`, saved every epoch;
- `best_miou_ch.pt`, the best validation epoch;
- `history.json` and `config.yaml`.

**Resume:** rerun the same command after an interruption. To cap a run, add `--time_limit_hours H` and rerun later to continue.

**Speed on an RTX 5070:**

| | Siamese KPConv | Encoder Fusion |
|---|---|---|
| Time per epoch (training + validation) | about 4.5 min | about 7 min |
| Upper bound, 550 epochs | about 41 h | about 64 h |

Early stopping usually ends a run sooner.

**Score a trained model:**
```
python Group_A_Siamese_KPConv/scripts/evaluate.py --checkpoint runs/siamese_kpconv_seed0/best_miou_ch.pt
python Group_A_Siamese_KPConv/scripts/export_results.py --metrics results/siamese_kpconv_seed0/metrics.json --run siamese_kpconv_seed0 --weights "retrained, full budget, seed 0"
```
For Encoder Fusion, add `--model "Encoder Fusion SiamKPConv"` to `export_results.py`.

## 5. Details

### Conventions shared with groups B, D and E (joint integration sheet)
- **Batch dict**, Pointcept's packed format:

  | Key | Meaning |
  |---|---|
  | `coord`, `feat`, `offset` | date 2 (the newer cloud) |
  | `coord_t1`, `feat_t1`, `offset_t1` | date 1 |
  | `segment` | date-2 labels |
  | `offset`, `offset_t1` | cumulative point counts per sample (int64 `[B]`), so the two dates can have different numbers of points without padding |

  Iris's Fig. 2 calls date 1 "T0" and date 2 "T1"; don't mix them up.
- **Labels:** 0 unchanged, 1 new building, 2 demolition, 3 new vegetation, 4 vegetation growth, 5 missing vegetation, 6 mobile object. Points to ignore are labelled **−1**: the training loss ignores them, and so do the metrics. Urb3DCD has none.
- **`forward(batch)`** returns log-probabilities `[N_date2, 7]` for the date-2 points, in input order; the last layer is Iris's `LogSoftmax`. Use `NLLLoss` for training, or `argmax` for labels.
- **Coordinates are in metres.** Both dates are shifted by the same minimum, computed over both clouds, so they stay aligned. Nothing is centred per date or scaled: KPConv's 1 m grid and kernel radii assume metric coordinates.
- **Input feature:** the constant 1. Iris's weights take one input channel, `FEAT: 0` plus 1, so `feat`/`feat_t1` are ignored and colour or normals are not used.
- **Predictions for group D:** one `<tile>.npy` per test tile. Each holds an int64 label for every point of `pointCloud1.ply`, in file order.

### Which data loader, and why
Both scripts take `--loader ours|group_e`, and `ours` is the default. `group_e` uses group E's [data-lidar](https://github.com/modiius/data-lidar) tiles and cylinders. It needs `pip install "git+https://github.com/modiius/data-lidar.git"`, and it downloads the tiles from Hugging Face unless you pass `--e_data_dir`. For example: `python Group_A_Siamese_KPConv/scripts/reproduce.py --loader group_e`.

Group E's test tiles are the same 1 m points as ours: the coordinates are identical and all labels agree on the 3 test tiles. The loaders differ in how they use them:

| | Ours (default) | Group E |
|---|---|---|
| Training augmentation | Iris's: rotation about z, 1 cm noise | none |
| Test cylinder centres | Iris's: date-2 points on a 25 m grid | regular 25 m grid |
| Score | every original point, and 1 m points | 1 m points only |
| Iris's Siamese weights, 1 m points | 80.45 | 80.33 |

Ours is the default because it follows Iris's pipeline, and it gives the full-resolution score that the paper reports.

Training with `--loader group_e` runs without augmentation, so it is not Iris's recipe. Don't compare those runs with runs on our loader. The adapter normalises E's sampling weights into loss weights and reseeds the training cylinders per epoch, so runs are repeatable. Validation cylinders are the same every epoch, as in ours.

### Our retraining results (reduced budget: 35 epochs per seed, about 2.5 h each)
| Run | mIoU_ch (full) | mIoU all | Best validation mIoU_ch (epoch) |
|---|---|---|---|
| seed 0 | 77.66 | 80.18 | 75.85 (28) |
| seed 1 | 78.10 | 80.58 | 76.52 (11) |
| seed 2 | 78.79 | 81.21 | 77.03 (31) |
| **mean ± std** | **78.18 ± 0.57** | **80.66 ± 0.52** | |

These runs are 2.5 points below Iris's weights. The largest gap is mobile object: 87.27 ± 1.42 against 92.47. Two things explain most of the gap:
- the budget: 35 epochs, against early stopping after 50 epochs without improvement;
- noisy validation: seed 1 moved between 64.6 and 76.5 after epoch 10.

Per-class values for every run are in `results/ours_urb3dcd_v2_test.csv`; ours against the paper is in `results/comparison_urb3dcd_v2.csv`.

Coordinates are read in float64 and shifted by a 100 m-aligned offset before the float32 cast. An earlier float32 read gave 80.73; it is kept in the CSV as superseded.

### Encoder Fusion variants
`siamkpconv/encoder_fusion.py` ports both variants in github.com/IdeGelis/torch-points3d-SiamKPConvVariants. In both, the two encoders share no weights, and the date-2 encoder receives `[x2, x2 - x1[nn]]` after every layer.

| Variant | Skips | Parameters (4 classes) | `model:` |
|---|---|---|---|
| `SiamEncFusionSkipKPConv` | `[x2, diff]` | 39,841,152 = TGRS 2024 Table V | `encoder_fusion` |
| `SiamEncFusionKPConv` | `diff` | 39,144,832 | `encoder_fusion_diff_skips` |

### For group E: transfer to other datasets
`predict.py` runs either checkpoint on any pair of point clouds, with or without labels:
```
python Group_A_Siamese_KPConv/scripts/predict.py --checkpoint weights/SiameseKPConv.pt --data_dir DATA --out OUT --label_field none --save_logprobs
python Group_A_Siamese_KPConv/scripts/predict.py --checkpoint weights/SiameseKPConv.pt --t1 date1.ply --t2 date2.ply --out OUT --label_field none --save_logprobs
```
`--data_dir` takes every sub-folder with `pointCloud0.ply` (date 1) and `pointCloud1.ply` (date 2). For every date-2 point, in file order, it writes:
- `<name>.npy`: int64 label, using the 7 Urb3DCD classes (0 unchanged, 1 new building, 2 demolition, 3 new vegetation, 4 vegetation growth, 5 missing vegetation, 6 mobile object).
- `<name>_logprobs.npy`: float32 `[N, 7]`. To map to unchanged / removed / added, sum `exp(logprobs)` over each target label's classes.
- `predictions.json`; when labels are present, `metrics.json` instead.

From your own loader:
```python
from siamkpconv import load_model
model = load_model("weights/SiameseKPConv.pt", "cuda")   # or SiamEncFusionSkipKPConv.pt
logp = model(batch)   # coord/offset = date 2, coord_t1/offset_t1 = date 1 -> [N_date2, 7] log-probs
```
What the original weights expect:
- xyz only, with the constant 1 as input feature;
- 1 m grid points;
- 50 m vertical cylinders, shifted by the common minimum of both dates;
- metres.

`predict.py` handles georeferenced coordinates in float64.

### Files
| Path | Purpose |
|---|---|
| `siamkpconv/spatial_ops.py`, `kpconv.py` | grid subsampling, neighbour search; KPConv operator and blocks (parameter names = torch-points3d) |
| `siamkpconv/siamese_kpconv.py`, `encoder_fusion.py`, `models.py` | the two models; registry and architecture detection from a checkpoint |
| `siamkpconv/checkpoint.py` | `load_model`: Iris's torch-points3d checkpoints, ours, or a plain state_dict |
| `siamkpconv/urb3dcd.py`, `urb3dcd_train.py` | our data pipeline: PLY reading, test cylinders, voting, full resolution, metrics; training cylinders and augmentation |
| `siamkpconv/group_e.py` | optional adapter for group E's loader (`--loader group_e`) |
| `siamkpconv/published.py`, `paths.py` | published scores and the side-by-side table; repository-root paths |
| `scripts/reproduce.py`, `evaluate.py`, `train.py`, `predict.py`, `export_results.py`, `inspect_checkpoint.py` | command-line entry points |
| `configs/siamkpconv.yaml`, `configs/encoder_fusion.yaml` | full-budget training configs |
| `results/*.csv` | Iris's published scores (to verify against the PDFs), our runs, ours vs paper |
| `tests/` | synthetic pipeline, training, prediction and group E loader tests; checks against Iris's code |
| `notebooks/` | the Colab notebooks this code was developed in, kept as the record of the reasoning (with their Colab config). The scripts above are the reference. |

Tests, from `Group_A_Siamese_KPConv/`:
- `python tests/test_pipeline.py`
- `python tests/test_predict.py`
- `python tests/test_training.py`
- `python tests/test_encoder_fusion.py [clone of SiamKPConvVariants]`
- `python tests/test_against_iris.py <clone of torch-points3d-SiameseKPConv>`
- `python tests/test_group_e_loader.py` (needs data-lidar)

### Credits and licence
MIT. `tests/reference_kpconv_ops.py` is copied from IdeGelis/torch-points3d-SiameseKPConv and keeps its BSD notice; it is used in tests only. The other files were written from the papers, using Iris's code as the specification; each docstring names the original file it corresponds to.

References:
- I. de Gélis, S. Lefèvre, T. Corpetti, "Siamese KPConv: 3D multiple change detection from raw point clouds using deep learning", ISPRS J. Photogramm. Remote Sens. 197, 274-291, 2023.
- I. de Gélis, T. Corpetti, S. Lefèvre, "Change detection needs change information: improving deep 3D point cloud change detection", IEEE TGRS, 2024.
- H. Thomas et al., "KPConv: Flexible and deformable convolution for point clouds", ICCV 2019.
- Urb3DCD dataset (CC BY 4.0).
