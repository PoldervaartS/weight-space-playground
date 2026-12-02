import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor

from weight_space_playground.data import Split, make_dataloader
from weight_space_playground.model import MnistClassifier, MnistModelConfig
from weight_space_playground.weight_program import build_weights, load_weight_checkpoint


@dataclass(frozen=True)
class ClassPerformance:
    label: int
    correct: int
    total: int
    accuracy_percent: float | None
    most_confused_prediction: int | None
    confusion_count: int


def evaluate(
    model: MnistClassifier,
    data_dir: Path,
    split: Split,
    max_examples: int | None = None,
    weights: Mapping[str, Tensor] | None = None,
) -> tuple[int, int]:
    model.eval()
    model.load_state_dict(build_weights(model) if weights is None else weights)
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in make_dataloader(split, data_dir):
            if max_examples is not None:
                remaining = max_examples - total
                if remaining <= 0:
                    break
                images = images[:remaining]
                labels = labels[:remaining]

            predictions = model(images).argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            total += labels.numel()

    return correct, total


def evaluate_per_class(
    model: MnistClassifier,
    data_dir: Path,
    split: Split,
    weights: Mapping[str, Tensor] | None = None,
    max_examples: int | None = None,
) -> list[ClassPerformance]:
    model.eval()
    model.load_state_dict(build_weights(model) if weights is None else weights)
    class_totals = torch.zeros(10, dtype=torch.long)
    class_correct = torch.zeros(10, dtype=torch.long)
    confusion = torch.zeros((10, 10), dtype=torch.long)
    total_seen = 0

    with torch.inference_mode():
        for images, labels in make_dataloader(split, data_dir):
            if max_examples is not None:
                remaining = max_examples - total_seen
                if remaining <= 0:
                    break
                images = images[:remaining]
                labels = labels[:remaining]

            predictions = model(images).argmax(dim=1)
            class_totals += torch.bincount(labels, minlength=10)
            class_correct += torch.bincount(
                labels[predictions == labels],
                minlength=10,
            )
            confusion += torch.bincount(
                labels * 10 + predictions,
                minlength=100,
            ).reshape(10, 10)
            total_seen += labels.numel()

    results: list[ClassPerformance] = []
    for label in range(10):
        total = int(class_totals[label].item())
        correct = int(class_correct[label].item())
        misclassifications = confusion[label].clone()
        misclassifications[label] = 0
        confusion_count = int(misclassifications.sum().item())
        most_confused_prediction = (
            int(misclassifications.argmax().item()) if confusion_count else None
        )
        results.append(
            ClassPerformance(
                label=label,
                correct=correct,
                total=total,
                accuracy_percent=100 * correct / total if total else None,
                most_confused_prediction=most_confused_prediction,
                confusion_count=confusion_count,
            )
        )

    results.sort(
        key=lambda result: (
            result.accuracy_percent is None,
            result.accuracy_percent if result.accuracy_percent is not None else 0.0,
        )
    )
    return results


def evaluate_and_report(
    model: MnistClassifier,
    data_dir: Path,
    split: Split,
    weights: Mapping[str, Tensor] | None = None,
    max_examples: int | None = None,
) -> list[ClassPerformance]:
    results = evaluate_per_class(model, data_dir, split, weights, max_examples)
    correct = sum(result.correct for result in results)
    total = sum(result.total for result in results)
    if total == 0:
        raise RuntimeError("The selected dataset contained no examples.")

    print(f"Split: {split}")
    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {100 * correct / total:.2f}%")
    print("Per-class accuracy (worst first):")
    for result in results:
        accuracy = (
            "n/a"
            if result.accuracy_percent is None
            else f"{result.accuracy_percent:.2f}%"
        )
        line = f"Digit {result.label}: {accuracy} ({result.correct}/{result.total})"
        if result.most_confused_prediction is not None:
            line += (
                f"; most confused with {result.most_confused_prediction} "
                f"({result.confusion_count})"
            )
        print(line)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the directly authored MNIST model weights."
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="Use held-out training data for iteration or the official test set.",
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
        help="Evaluate a saved direct-weight checkpoint instead of build_weights().",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        help="Evaluate only the first N examples for faster iterations.",
    )
    parser.add_argument(
        "--architecture",
        choices=("cnn", "mlp"),
        default="cnn",
        help="Evaluate the CNN or the one-hidden-layer fully connected network.",
    )
    parser.add_argument(
        "--fc1-features",
        type=int,
        default=4,
        help="Hidden width for the MLP or fc1 width for the CNN.",
    )
    args = parser.parse_args(argv)
    if args.max_examples is not None and args.max_examples <= 0:
        parser.error("--max-examples must be positive")

    config = MnistModelConfig(
        architecture=args.architecture,
        fc1_features=args.fc1_features,
    )
    model = MnistClassifier(config)
    weights = (
        None
        if args.weights_file is None
        else load_weight_checkpoint(args.weights_file)
    )
    evaluate_and_report(
        model,
        args.data_dir,
        args.split,
        weights,
        args.max_examples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
