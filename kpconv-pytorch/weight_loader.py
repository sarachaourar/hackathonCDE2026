"""Checkpoint inspection and read-only weight mapping from Iris de Gélis's torch-points3d weights.

Usage (CLI inspection on Tuesday afternoon):
    python -m kpconv_pytorch.weight_loader --checkpoint /path/to/checkpoint.pt
    # or:
    python kpconv-pytorch/weight_loader.py --checkpoint /path/to/checkpoint.pt
"""

import argparse
from typing import Dict, Tuple

import torch
import torch.nn as nn


def extract_state_dict(raw_ckpt: object, weight_key: str = "best_miou_ch") -> Dict[str, torch.Tensor]:
    """Extract the model state_dict from a torch-points3d checkpoint object without modifying weights."""
    if isinstance(raw_ckpt, dict):
        # torch-points3d checkpoints store nested dicts under 'models' -> weight_key
        if "models" in raw_ckpt and isinstance(raw_ckpt["models"], dict):
            models_dict = raw_ckpt["models"]
            if weight_key in models_dict:
                return models_dict[weight_key]
            # Fallback to first available key (e.g., 'latest' or 'best_miou')
            first_key = next(iter(models_dict.keys()))
            print(f"[weight_loader] '{weight_key}' not found in ckpt['models']; using '{first_key}'")
            return models_dict[first_key]
        if "state_dict" in raw_ckpt:
            return raw_ckpt["state_dict"]
        if "model_state_dict" in raw_ckpt:
            return raw_ckpt["model_state_dict"]
        return raw_ckpt
    raise TypeError(f"Unsupported checkpoint format: {type(raw_ckpt)}")


def map_tp3d_key(key: str) -> str:
    """Map a torch-points3d SiameseKPConv state_dict key to our plain-PyTorch SiameseKPConv key.

    torch-points3d wraps nn.BatchNorm1d inside FastBatchNorm1d (`*.batch_norm.*`),
    whereas our plain-PyTorch model uses nn.BatchNorm1d directly.
    """
    mapped = key
    if mapped.startswith("module."):
        mapped = mapped[len("module."):]
    # FastBatchNorm1d wraps nn.BatchNorm1d under `.batch_norm.`
    mapped = mapped.replace(".batch_norm.", ".")
    return mapped


def load_original_weights(
    model: nn.Module,
    checkpoint_path: str,
    weight_key: str = "best_miou_ch",
    strict: bool = True,
) -> Tuple[list, list]:
    """Load Iris de Gélis's original torch-points3d weights into SiameseKPConv (read-only).

    Never edits or rescales any tensor values—only renames FastBatchNorm1d wrapper keys.
    """
    raw_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    src_state = extract_state_dict(raw_ckpt, weight_key=weight_key)

    mapped_state: Dict[str, torch.Tensor] = {}
    for k, v in src_state.items():
        new_k = map_tp3d_key(k)
        mapped_state[new_k] = v

    incompatible = model.load_state_dict(mapped_state, strict=strict)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)


def inspect_checkpoint(checkpoint_path: str, weight_key: str = "best_miou_ch") -> None:
    """Print every parameter name and shape inside a checkpoint."""
    raw_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(raw_ckpt, dict):
        print(f"Top-level keys: {list(raw_ckpt.keys())}")
        if "models" in raw_ckpt and isinstance(raw_ckpt["models"], dict):
            print(f"Available model weights: {list(raw_ckpt['models'].keys())}")
    state = extract_state_dict(raw_ckpt, weight_key=weight_key)
    print(f"\nTotal tensors: {len(state)}")
    for k, v in state.items():
        shape = tuple(v.shape) if isinstance(v, torch.Tensor) else type(v)
        dtype = v.dtype if isinstance(v, torch.Tensor) else ""
        print(f"  {k:75s}  {str(shape):22s}  {dtype}  ->  {map_tp3d_key(k)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a torch-points3d SiameseKPConv checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--weight-key", type=str, default="best_miou_ch", help="Key inside ckpt['models']")
    args = parser.parse_args()
    inspect_checkpoint(args.checkpoint, weight_key=args.weight_key)
