from pathlib import Path
from typing import Any

import torch
from torch import Tensor


def build_weights() -> dict[str, Tensor]:
    """Return the authored model weights; edit these tensors to program it."""
    return {
        "classifier.weight": torch.zeros((10, 28 * 28), dtype=torch.float32),
        "classifier.bias": torch.zeros(10, dtype=torch.float32),
    }


def load_weight_checkpoint(path: Path) -> dict[str, Tensor]:
    loaded: Any = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError(f"Invalid weight checkpoint: {path}")

    weights: dict[str, Tensor] = {}
    for name, value in loaded.items():
        if not isinstance(name, str) or not isinstance(value, Tensor):
            raise ValueError(f"Invalid weight checkpoint: {path}")
        weights[name] = value
    return weights
