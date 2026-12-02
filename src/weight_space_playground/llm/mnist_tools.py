import math
import re
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from weight_space_playground.data import make_dataloader
from weight_space_playground.evaluate import evaluate_per_class
from weight_space_playground.llm.tools import ToolDefinition, ToolRegistry
from weight_space_playground.model import (
    MnistClassifier,
    MnistModelConfig,
    describe_model,
)
from weight_space_playground.weight_program import (
    build_weights,
    load_weight_checkpoint,
)

MAX_WEIGHT_SLICE = 1024
MAX_CHECKPOINT_NAME_LENGTH = 64


class MnistWeightTools:
    def __init__(
        self,
        data_dir: Path = Path("data"),
        weights_file: Path = Path("artifacts/mnist_cnn_weights.pt"),
        model_config: MnistModelConfig | None = None,
        checkpoint_dir: Path = Path("artifacts/mnist_checkpoints"),
    ) -> None:
        self.data_dir = data_dir
        self.weights_file = weights_file
        self.checkpoint_dir = checkpoint_dir
        self.model = MnistClassifier(model_config)
        self.model.load_state_dict(self._load_weights())

    def register(self, registry: ToolRegistry) -> None:
        parameter_names = list(self._named_parameters())
        registry.register(
            ToolDefinition(
                name="inspect_model",
                description="Get the MNIST model architecture and parameter shapes.",
                parameters=_object_schema({}),
                handler=self._inspect_model,
            )
        )
        registry.register(
            ToolDefinition(
                name="read_weight_slice",
                description="Read up to 1024 flattened values from a model parameter.",
                parameters=_object_schema(
                    {
                        "parameter": {
                            "type": "string",
                            "enum": parameter_names,
                        },
                        "start": {"type": "integer"},
                        "count": {"type": "integer"},
                    }
                ),
                handler=self._read_weight_slice,
            )
        )
        registry.register(
            ToolDefinition(
                name="write_weight_slice",
                description=(
                    "Directly write up to 1024 consecutive model weights. "
                    "Values are saved to the configured weights file."
                ),
                parameters=_object_schema(
                    {
                        "parameter": {
                            "type": "string",
                            "enum": parameter_names,
                        },
                        "start": {"type": "integer"},
                        "values": {"type": "array", "items": {"type": "number"}},
                    }
                ),
                handler=self._write_weight_slice,
            )
        )
        registry.register(
            ToolDefinition(
                name="save_model_checkpoint",
                description=(
                    "Save an immutable named checkpoint of the current model "
                    "before risky edits. Existing checkpoint names are not "
                    "overwritten."
                ),
                parameters=_object_schema(
                    {
                        "checkpoint_name": {
                            "type": "string",
                            "description": (
                                "A unique name using letters, numbers, underscores, "
                                "or hyphens."
                            ),
                        },
                    }
                ),
                handler=self._save_model_checkpoint,
            )
        )
        registry.register(
            ToolDefinition(
                name="load_model_checkpoint",
                description=(
                    "Restore the model from a named checkpoint and update the "
                    "configured weights file. The checkpoint must match this "
                    "model's architecture."
                ),
                parameters=_object_schema(
                    {
                        "checkpoint_name": {
                            "type": "string",
                            "description": "The name passed to save_model_checkpoint.",
                        },
                    }
                ),
                handler=self._load_model_checkpoint,
            )
        )
        registry.register(
            ToolDefinition(
                name="evaluate_validation",
                description="Evaluate the current weights on the MNIST validation split.",
                parameters=_object_schema({}),
                handler=self._evaluate_validation,
            )
        )
        registry.register(
            ToolDefinition(
                name="inspect_validation_example",
                description=(
                    "Run one validation image of the requested true digit through "
                    "the model. sample_index is a zero-based offset among examples "
                    "with that label."
                ),
                parameters=_object_schema(
                    {
                        "label": {"type": "integer"},
                        "sample_index": {"type": "integer"},
                    }
                ),
                handler=self._inspect_validation_example,
            )
        )

    def _load_weights(self) -> dict[str, Tensor]:
        if not self.weights_file.exists():
            return build_weights(self.model)
        return load_weight_checkpoint(self.weights_file)

    def _named_parameters(self) -> dict[str, Tensor]:
        return dict(self.model.named_parameters())

    def _inspect_model(self, _: dict[str, Any]) -> dict[str, Any]:
        return describe_model(self.model)

    def _read_weight_slice(self, arguments: dict[str, Any]) -> dict[str, Any]:
        parameter = self._get_parameter(arguments["parameter"])
        start = _as_integer(arguments["start"], "start")
        count = _as_integer(arguments["count"], "count")
        if count < 1 or count > MAX_WEIGHT_SLICE:
            raise ValueError(f"count must be between 1 and {MAX_WEIGHT_SLICE}")
        end = start + count
        flat = parameter.reshape(-1)
        if start < 0 or end > flat.numel():
            raise ValueError("Requested weight slice is out of bounds")
        return {
            "parameter": arguments["parameter"],
            "start": start,
            "values": flat[start:end].tolist(),
        }

    def _write_weight_slice(self, arguments: dict[str, Any]) -> dict[str, Any]:
        name = arguments["parameter"]
        parameter = self._get_parameter(name)
        start = _as_integer(arguments["start"], "start")
        values = arguments["values"]
        if not isinstance(values, list) or not 1 <= len(values) <= MAX_WEIGHT_SLICE:
            raise ValueError(
                f"values must contain between 1 and {MAX_WEIGHT_SLICE} numbers"
            )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise ValueError("values must contain only finite numbers")

        end = start + len(values)
        flat = parameter.reshape(-1)
        if start < 0 or end > flat.numel():
            raise ValueError("Requested weight slice is out of bounds")
        replacement = torch.tensor(values, dtype=parameter.dtype)
        with torch.no_grad():
            flat[start:end].copy_(replacement)
        self._save_weights()
        return {
            "parameter": name,
            "updated_values": len(values),
            "start": start,
            "saved_to": str(self.weights_file),
        }

    def _save_model_checkpoint(self, arguments: dict[str, Any]) -> dict[str, Any]:
        name, path = self._checkpoint_path(arguments["checkpoint_name"])
        if path.exists():
            raise FileExistsError(f"Checkpoint already exists: {path}")
        _save_state_dict(path, self.model.state_dict())
        return {"checkpoint_name": name, "saved_to": str(path)}

    def _load_model_checkpoint(self, arguments: dict[str, Any]) -> dict[str, Any]:
        name, path = self._checkpoint_path(arguments["checkpoint_name"])
        checkpoint = load_weight_checkpoint(path)
        candidate = MnistClassifier(self.model.config)
        candidate.load_state_dict(checkpoint)
        restored_state = candidate.state_dict()
        _save_state_dict(self.weights_file, restored_state)
        self.model.load_state_dict(restored_state)
        return {
            "checkpoint_name": name,
            "loaded_from": str(path),
            "saved_to": str(self.weights_file),
        }

    def _checkpoint_path(self, value: Any) -> tuple[str, Path]:
        if (
            not isinstance(value, str)
            or len(value) > MAX_CHECKPOINT_NAME_LENGTH
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value) is None
        ):
            raise ValueError(
                "checkpoint_name must start with a letter or number and contain "
                f"only letters, numbers, underscores, or hyphens (max "
                f"{MAX_CHECKPOINT_NAME_LENGTH} characters)"
            )
        return value, self.checkpoint_dir / f"{value}.pt"

    def _evaluate_validation(self, _: dict[str, Any]) -> dict[str, Any]:
        results = evaluate_per_class(
            self.model,
            self.data_dir,
            "validation",
            weights=self.model.state_dict(),
        )
        correct = sum(result.correct for result in results)
        total = sum(result.total for result in results)
        if total == 0:
            raise RuntimeError("The validation split contained no examples.")
        accuracy_percent = 100 * correct / total
        print(
            f"Current validation score: {accuracy_percent:.2f}% "
            f"({correct}/{total})"
        )
        print("Per-class validation accuracy (worst first):")
        for result in results:
            score = (
                "n/a"
                if result.accuracy_percent is None
                else f"{result.accuracy_percent:.2f}%"
            )
            print(
                f"Digit {result.label}: {score} "
                f"({result.correct}/{result.total})"
            )
        return {
            "correct": correct,
            "total": total,
            "accuracy_percent": accuracy_percent,
            "class_performance": [
                {
                    "label": result.label,
                    "correct": result.correct,
                    "total": result.total,
                    "accuracy_percent": result.accuracy_percent,
                    "most_confused_prediction": result.most_confused_prediction,
                    "confusion_count": result.confusion_count,
                }
                for result in results
            ],
        }

    def _inspect_validation_example(
        self,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        label = _as_integer(arguments["label"], "label")
        sample_index = _as_integer(arguments["sample_index"], "sample_index")
        if not 0 <= label < 10:
            raise ValueError("label must be between 0 and 9")
        if sample_index < 0:
            raise ValueError("sample_index must be non-negative")

        seen = 0
        for images, labels in make_dataloader("validation", self.data_dir):
            matches = torch.nonzero(labels == label, as_tuple=True)[0]
            if sample_index < seen + matches.numel():
                batch_index = int(matches[sample_index - seen].item())
                image = images[batch_index : batch_index + 1]
                true_label = int(labels[batch_index].item())
                activations: dict[str, Tensor] = {}
                handles = [
                    module.register_forward_hook(
                        _activation_hook(name, activations)
                    )
                    for name, module in self.model.named_modules()
                    if name and not any(module.children())
                ]
                self.model.eval()
                try:
                    with torch.inference_mode():
                        logits = self.model(image)
                        probabilities = torch.softmax(logits, dim=1)
                finally:
                    for handle in handles:
                        handle.remove()
                return {
                    "label": label,
                    "sample_index": sample_index,
                    "true_label": true_label,
                    "predicted_label": int(logits.argmax(dim=1).item()),
                    "input_pixels": image[0, 0].tolist(),
                    "activations": {
                        name: {
                            "shape": list(value.shape[1:]),
                            "values": value[0].tolist(),
                        }
                        for name, value in activations.items()
                    },
                    "class_probabilities": probabilities[0].tolist(),
                }
            seen += int(matches.numel())

        raise ValueError(
            f"No validation example at offset {sample_index} for label {label}"
        )

    def _get_parameter(self, name: Any) -> Tensor:
        parameters = self._named_parameters()
        if not isinstance(name, str) or name not in parameters:
            raise ValueError(f"parameter must be one of {tuple(parameters)}")
        return parameters[name]

    def _save_weights(self) -> None:
        _save_state_dict(self.weights_file, self.model.state_dict())


def _object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _save_state_dict(path: Path, state_dict: Mapping[str, Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        name: value.detach().cpu()
        for name, value in state_dict.items()
    }
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f"{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(state, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _as_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _activation_hook(
    name: str,
    activations: dict[str, Tensor],
) -> Callable[[nn.Module, tuple[Any, ...], Tensor], None]:
    def save_activation(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        output: Tensor,
    ) -> None:
        activations[name] = output.detach()

    return save_activation
