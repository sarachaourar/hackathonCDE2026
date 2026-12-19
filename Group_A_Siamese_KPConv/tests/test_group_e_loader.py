"""Our model with group E's data-lidar loader: batch format, empty date 1, train step, test voting."""
import sys, tempfile, os
sys.path[:0] = [str(__import__("pathlib").Path(__file__).resolve().parents[1])]
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from data_lidar import TestCylinders, TrainCylinders, collate
from siamkpconv import SiameseKPConv, URB3DCD_CLASSES
from siamkpconv.urb3dcd import confusion, summarize

rng = np.random.default_rng(0)
root = Path(tempfile.mkdtemp())
names = np.array(URB3DCD_CLASSES)
for split, n_tiles in [("Train", 2), ("Test", 1)]:
    (root / split).mkdir()
    for t in range(n_tiles):
        c1 = np.c_[rng.uniform(0, 200, (9000, 2)), rng.uniform(0, 10, 9000) * (rng.random(9000) < .3)].astype(np.float32)
        c0 = np.c_[rng.uniform(0, 120, (5000, 2)), rng.uniform(0, 10, 5000) * (rng.random(5000) < .3)].astype(np.float32)
        np.savez(root / split / f"Lyon{t}.npz", coord=c1, coord_t1=c0, segment=rng.integers(0, 7, 9000).astype(np.int8),
                 segment_t1=np.full(5000, -1, np.int8), origin=np.zeros(3), label_names=names, grid_size=1.0)

model = SiameseKPConv()
# 1) training batches from E's TrainCylinders, including cylinders where date 1 is empty (x > 170 m has no date 1)
torch.manual_seed(0)
train = TrainCylinders(root / "Train", samples=12)
n_empty = 0
for batch in DataLoader(train, batch_size=4, collate_fn=collate):
    counts_t1 = torch.diff(batch["offset_t1"], prepend=torch.zeros(1, dtype=torch.long))
    n_empty += int((counts_t1 == 0).sum())
    model.train()
    loss = F.nll_loss(model(batch), batch["segment"])
    loss.backward()
    assert torch.isfinite(loss)
print("train batches ok, cylinders with empty date 1 seen:", n_empty)

# 2) force a batch where one sample has no date-1 points at all
s = [train.tiles[0], train.tiles[0]]
from data_lidar.dataset import cut_cylinder
a, b = cut_cylinder(s[0], (60.0, 60.0), 50), cut_cylinder(s[0], (195.0, 100.0), 50)
b["coord_t1"], b["feat_t1"] = b["coord_t1"][:0], b["feat_t1"][:0]
batch = collate([a, b])
out = model(batch); F.nll_loss(out, batch["segment"]).backward()
print("explicit empty date-1 sample ok:", tuple(out.shape), torch.isfinite(out).all().item())

# 3) the cross-check cell (section 13 of the inference notebook)
model.eval()
cm_e = np.zeros((7, 7), dtype=np.int64)
for tile_path in sorted((root / "Test").glob("*.npz")):
    test = TestCylinders(tile_path, step=25)
    n = len(test.tile["coord"])
    votes, count = torch.zeros(n, 7), torch.zeros(n)
    for batch in DataLoader(test, batch_size=8, collate_fn=collate):
        with torch.no_grad():
            out = model(batch)
        votes.index_add_(0, batch["index"], out); count.index_add_(0, batch["index"], torch.ones(len(out)))
    gt = torch.as_tensor(test.tile["segment"]).long()
    keep = (count > 0) & (gt >= 0)
    cm_e += confusion(votes.argmax(1)[keep].numpy(), gt[keep].numpy())
    print(f"{tile_path.stem}: {len(test)} cylinders, {int((count == 0).sum())} points never covered")
print("cross-check mIoU_ch (random weights): %.2f" % summarize(cm_e, URB3DCD_CLASSES)[1])
print("GROUP E LOADER TESTS PASSED")
