import math
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from weight_space_playground.data import make_dataloader
from weight_space_playground.evaluate import evaluate_per_class
from weight_space_playground.model import (
    MnistClassifier,
    MnistModelConfig,
    describe_model,
)
from weight_space_playground.weight_program import (
    build_weights,
    load_weight_checkpoint,
)
from weight_space_playground.llm.tools import ToolDefinition, ToolRegistry

MAX_WEIGHT_SLICE = 1024


class MnistWeightTools:
    def __init__(
        self,
        data_dir: Path = Path("data"),
        weights_file: Path = Path("artifacts/mnist_cnn_weights.pt"),
        model_config: MnistModelConfig | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.weights_file = weights_file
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
        self.weights_file.parent.mkdir(parents=True, exist_ok=True)
        state = {
            name: value.detach().cpu()
            for name, value in self.model.state_dict().items()
        }
        with tempfile.NamedTemporaryFile(
            dir=self.weights_file.parent,
            prefix=f"{self.weights_file.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            torch.save(state, temporary_path)
            temporary_path.replace(self.weights_file)
        finally:
            temporary_path.unlink(missing_ok=True)


def _object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _as_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _activation_hook(
    name: str,
    activations: dict[str, Tensor],
):
    def save_activation(
        _: nn.Module,
        __: tuple[Any, ...],
        output: Tensor,
    ) -> None:
        activations[name] = output.detach()

    return save_activation
