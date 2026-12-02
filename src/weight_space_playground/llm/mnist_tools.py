import math
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from weight_space_playground.data import make_dataloader, make_train_dataloader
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

class MnistWeightTools:
    def __init__(
        self,
        data_dir: Path = Path("data"),
        weights_file: Path | None = None,
        model_config: MnistModelConfig | None = None,
        start_zero: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.model = MnistClassifier(model_config)
        self.weights_file = weights_file or Path(
            f"artifacts/mnist_{self.model.config.architecture}_weights.pt"
        )
        initial_weights = build_weights(self.model) if start_zero else self._load_weights()
        self.model.load_state_dict(initial_weights)
        if start_zero:
            self._save_weights()

    def register(self, registry: ToolRegistry) -> None:
        parameter_names = list(self._named_parameters())
        registry.register(
            ToolDefinition(
                name="inspect_model",
                description=(
                    "Inspect the active MNIST classifier before planning weight "
                    "edits. Returns the configured architecture, each layer's "
                    "output shape, parameter names and shapes, per-layer counts, "
                    "and the total parameter count. Takes no arguments."
                ),
                parameters=_object_schema({}),
                handler=self._inspect_model,
            )
        )
        registry.register(
            ToolDefinition(
                name="read_weight_slice",
                description=(
                    "Read a contiguous range of values from one flattened model "
                    "parameter. Use this to inspect current weights at specific "
                    "offsets before deciding what to edit; the range must stay "
                    "within the parameter. Example: parameter='fc1.weight', "
                    "start=0, count=4 reads the first four values."
                ),
                parameters=_object_schema(
                    {
                        "parameter": {
                            "type": "string",
                            "description": "Exact parameter name from the model, such as 'fc1.weight'.",
                            "enum": parameter_names,
                        },
                        "start": {
                            "type": "integer",
                            "description": "Zero-based offset in the flattened parameter.",
                        },
                        "count": {
                            "type": "integer",
                            "description": "Positive number of consecutive values to read; must fit within the parameter.",
                        },
                    }
                ),
                handler=self._read_weight_slice,
            )
        )
        registry.register(
            ToolDefinition(
                name="write_weight_slices",
                description=(
                    "Write one or more contiguous ranges of weights, including "
                    "ranges from different layers, in one call. Each update "
                    "specifies a parameter name, zero-based flattened start "
                    "offset, and ordered finite values; every range must fit "
                    "within its parameter. There is no tool-imposed value-count "
                    "cap. The entire batch is validated before any values change, "
                    "then saved once to the configured weights file. Prefer "
                    "batching related layer edits rather than making one call "
                    "per slice. Example (two short slices): "
                    "{\"updates\":[{\"parameter\":\"conv1.weight\",\"start\":0,"
                    "\"values\":[0.1,-0.1]},{\"parameter\":\"classifier.bias\","
                    "\"start\":2,\"values\":[0.25,-0.25]}]}."
                ),
                parameters=_object_schema(
                    {
                        "updates": {
                            "type": "array",
                            "description": "Non-empty list of parameter ranges to apply and save together.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "parameter": {
                                        "type": "string",
                                        "description": "Exact parameter name from the model, such as 'conv1.weight'.",
                                        "enum": parameter_names,
                                    },
                                    "start": {
                                        "type": "integer",
                                        "description": "Zero-based offset in the flattened parameter.",
                                    },
                                    "values": {
                                        "type": "array",
                                        "description": "Finite numbers written in order starting at start; use the complete list for the desired range.",
                                        "items": {"type": "number"},
                                    },
                                },
                                "required": ["parameter", "start", "values"],
                                "additionalProperties": False,
                            },
                        }
                    }
                ),
                handler=self._write_weight_slices,
            )
        )
        registry.register(
            ToolDefinition(
                name="evaluate_validation",
                description=(
                    "Measure the active model on the MNIST validation split "
                    "without changing weights. Call after a coherent batch of "
                    "edits to check whether accuracy improved. Returns overall "
                    "accuracy and per-digit results sorted from weakest to "
                    "strongest. Takes no arguments."
                ),
                parameters=_object_schema({}),
                handler=self._evaluate_validation,
            )
        )
        registry.register(
            ToolDefinition(
                name="inspect_validation_example",
                description=(
                    "Inspect one validation image and the active model's forward "
                    "pass for that example. Use this to diagnose a digit class "
                    "after checking aggregate validation accuracy. label selects "
                    "the true digit (0-9); sample_index is its zero-based offset "
                    "among validation examples with that true label. Returns the "
                    "28x28 input pixels, predicted label, class probabilities, "
                    "and layer activations. Example: label=3, sample_index=0 "
                    "inspects the first validation example whose true digit is 3."
                ),
                parameters=_object_schema(
                    {
                        "label": {
                            "type": "integer",
                            "description": "True digit label, from 0 through 9.",
                        },
                        "sample_index": {
                            "type": "integer",
                            "description": "Zero-based offset among validation examples with that true label.",
                        },
                    }
                ),
                handler=self._inspect_validation_example,
            )
        )
        registry.register(
            ToolDefinition(
                name="inspect_failing_example",
                description=(
                    "Inspect one currently misclassified image from the MNIST "
                    "training subset and the active model's forward pass. This "
                    "subset excludes the validation and official test examples. "
                    "label selects the true digit (0-9); sample_index is its "
                    "zero-based offset among currently failing training examples "
                    "with that true label. The failing examples are recomputed "
                    "from the current weights on every call. Returns the 28x28 "
                    "input pixels, predicted label, class probabilities, and "
                    "layer activations. Example: label=3, sample_index=0 "
                    "inspects the first currently misclassified training example "
                    "whose true digit is 3."
                ),
                parameters=_object_schema(
                    {
                        "label": {
                            "type": "integer",
                            "description": "True digit label, from 0 through 9.",
                        },
                        "sample_index": {
                            "type": "integer",
                            "description": "Zero-based offset among currently misclassified training examples with that true label.",
                        },
                    }
                ),
                handler=self._inspect_failing_example,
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
        if count < 1:
            raise ValueError("count must be at least 1")
        end = start + count
        flat = parameter.reshape(-1)
        if start < 0 or end > flat.numel():
            raise ValueError("Requested weight slice is out of bounds")
        return {
            "parameter": arguments["parameter"],
            "start": start,
            "values": flat[start:end].tolist(),
        }

    def _write_weight_slices(self, arguments: dict[str, Any]) -> dict[str, Any]:
        updates = arguments.get("updates")
        if not isinstance(updates, list) or not updates:
            raise ValueError("updates must be a non-empty list")

        prepared_updates: list[tuple[str, int, Tensor, Tensor]] = []
        for index, update in enumerate(updates):
            if not isinstance(update, dict):
                raise ValueError(f"updates[{index}] must be an object")
            name = update.get("parameter")
            if not isinstance(name, str):
                raise ValueError(f"updates[{index}].parameter must be a string")
            parameter = self._get_parameter(name)
            start = _as_integer(update.get("start"), f"updates[{index}].start")
            values = update.get("values")
            if not isinstance(values, list) or not values:
                raise ValueError(f"updates[{index}].values must be a non-empty list")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in values
            ):
                raise ValueError(
                    f"updates[{index}].values must contain only finite numbers"
                )

            end = start + len(values)
            flat = parameter.reshape(-1)
            if start < 0 or end > flat.numel():
                raise ValueError(f"updates[{index}] is out of bounds")
            replacement = torch.tensor(values, dtype=parameter.dtype)
            prepared_updates.append((name, start, flat, replacement))

        with torch.no_grad():
            for _, start, flat, replacement in prepared_updates:
                flat[start : start + replacement.numel()].copy_(replacement)
        self._save_weights()
        return {
            "update_count": len(prepared_updates),
            "updated_values": sum(
                replacement.numel()
                for _, _, _, replacement in prepared_updates
            ),
            "updates": [
                {
                    "parameter": name,
                    "start": start,
                    "updated_values": replacement.numel(),
                }
                for name, start, _, replacement in prepared_updates
            ],
            "saved_to": str(self.weights_file),
        }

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
        return self._inspect_example(
            arguments,
            lambda: make_dataloader("validation", self.data_dir),
            "validation",
        )

    def _inspect_failing_example(
        self,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        return self._inspect_example(
            arguments,
            lambda: make_train_dataloader(self.data_dir),
            "failing training",
            failing_only=True,
        )

    def _inspect_example(
        self,
        arguments: dict[str, Any],
        batch_factory: Callable[[], Iterable[tuple[Tensor, Tensor]]],
        example_type: str,
        failing_only: bool = False,
    ) -> dict[str, Any]:
        label = _as_integer(arguments["label"], "label")
        sample_index = _as_integer(arguments["sample_index"], "sample_index")
        if not 0 <= label < 10:
            raise ValueError("label must be between 0 and 9")
        if sample_index < 0:
            raise ValueError("sample_index must be non-negative")

        seen = 0
        if failing_only:
            self.model.eval()
        for images, labels in batch_factory():
            matching_labels = labels == label
            if failing_only:
                with torch.inference_mode():
                    predictions = self.model(images).argmax(dim=1)
                matching_labels &= predictions != labels
            matches = torch.nonzero(matching_labels, as_tuple=True)[0]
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
            f"No {example_type} example at offset {sample_index} for label {label}"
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
