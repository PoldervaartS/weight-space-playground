import argparse
import math
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from weight_space_playground.data import make_train_dataloader
from weight_space_playground.evaluate import evaluate_and_report
from weight_space_playground.model import MnistClassifier, MnistModelConfig


def train_model(
    model: MnistClassifier,
    batches: DataLoader,
    epochs: int,
    learning_rate: float,
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for images, labels in batches:
            optimizer.zero_grad()
            loss = loss_function(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_examples += labels.size(0)

        if total_examples == 0:
            raise RuntimeError("The training dataset contained no examples.")
        print(
            f"Epoch {epoch}/{epochs}: "
            f"training_loss={total_loss / total_examples:.4f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train an MNIST classifier with gradient descent."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory used by torchvision to cache MNIST.",
    )
    parser.add_argument(
        "--weights-file",
        type=Path,
        help=(
            "Where to save the trained state dict. By default, use "
            "artifacts/mnist_<architecture>_trained_weights.pt."
        ),
    )
    parser.add_argument(
        "--architecture",
        choices=("cnn", "mlp"),
        default="cnn",
        help="Train the CNN or the one-hidden-layer fully connected network.",
    )
    parser.add_argument(
        "--fc1-features",
        type=int,
        default=128,
        help="Hidden width for the MLP or fc1 width for the CNN.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be a positive finite number")
    if args.fc1_features < 1:
        parser.error("--fc1-features must be at least 1")

    torch.manual_seed(args.seed)
    model = MnistClassifier(
        MnistModelConfig(
            architecture=args.architecture,
            fc1_features=args.fc1_features,
        )
    )
    weights_file = args.weights_file or Path(
        f"artifacts/mnist_{args.architecture}_trained_weights.pt"
    )
    train_model(
        model,
        make_train_dataloader(args.data_dir, args.batch_size, args.seed),
        args.epochs,
        args.learning_rate,
    )

    weights_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_file)
    print(f"Saved trained weights to {weights_file}")
    print("Validation evaluation:")
    evaluate_and_report(
        model,
        args.data_dir,
        "validation",
        weights=model.state_dict(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
