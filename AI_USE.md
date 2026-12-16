# AI use declaration

## Tools
1. Claude (Anthropic) — the two group notebooks (`notebooks/`) were drafted with it.
2. Mistral AI coding agent (Vibe Code session, model zai-glm-5-3) — converted the two
   Colab notebooks into this repository layout: extracted every `%%writefile` module
   unchanged, wrote `run_reference_layer_test.py` (CLI runner for the tests the notebook
   driver cells performed), `configs/siamkpconv_urb3dcd.yaml`, `requirements.txt`,
   `README.md` and this file.

## How the output was verified
- Every extracted module compiles (`py_compile`).
- `run_reference_layer_test.py` executed against a real checkout of
  IdeGelis/torch-points3d-SiameseKPConv: operator difference 7.8e-05, all 5 encoder
  layers within 4.8e-07 with strict state_dict loading (outputs in the session log,
  reproducible with the commands in the README).
- The conversion changed no notebook code: modules are byte-for-byte the `%%writefile`
  cells (only the Colab export's "Commented out IPython magic" markers were removed).

- `use_data_lidar.py` (Group E's `data-lidar` loader): executed end-to-end on the real
  downloaded tiles (CPU): training steps with decreasing loss, full test-tile scoring
  with cylinder voting and mIoU over the 6 change classes. Absolute scores meaningless
  with untrained weights.

## Not checked yet (needs the real data / GPU)
Loading the checkpoint, the real test-set score with her trained weights (80.12 %
target), training speed and memory on a GPU. Every group member must be able to explain any line (orals).
