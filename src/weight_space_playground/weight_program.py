from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from weight_space_playground.model import MnistClassifier


def build_weights(model: MnistClassifier | None = None) -> dict[str, Tensor]:
    """Return the authored model weights; edit these tensors to program it."""
    initialized_model = model or MnistClassifier()
    return {
        name: torch.zeros_like(value)
        for name, value in initialized_model.state_dict().items()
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
