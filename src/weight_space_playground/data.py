from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

Split = Literal["validation", "test"]
VALIDATION_SIZE = 10_000
SPLIT_SEED = 42


def make_dataloader(
    split: Split,
    data_dir: Path,
    batch_size: int = 256,
) -> DataLoader:
    dataset = MNIST(
        root=str(data_dir),
        train=split == "validation",
        download=True,
        transform=ToTensor(),
    )

    if split == "validation":
        generator = torch.Generator().manual_seed(SPLIT_SEED)
        indices = torch.randperm(len(dataset), generator=generator)[:VALIDATION_SIZE]
        dataset = Subset(dataset, indices.tolist())

    return DataLoader(dataset, batch_size=batch_size, shuffle=False)
