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
        dataset = Subset(dataset, _validation_indices(len(dataset)).tolist())

    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def make_train_dataloader(
    data_dir: Path,
    batch_size: int = 128,
    seed: int = SPLIT_SEED,
) -> DataLoader:
    dataset = MNIST(
        root=str(data_dir),
        train=True,
        download=True,
        transform=ToTensor(),
    )
    validation_indices = _validation_indices(len(dataset))
    validation_index_set = set(validation_indices.tolist())
    train_indices = [
        index for index in range(len(dataset)) if index not in validation_index_set
    ]
    return DataLoader(
        Subset(dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )


def _validation_indices(dataset_size: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    return torch.randperm(dataset_size, generator=generator)[:VALIDATION_SIZE]
