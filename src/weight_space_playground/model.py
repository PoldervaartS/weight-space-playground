from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp


@dataclass(frozen=True)
class MnistModelConfig:
    conv1_channels: int = 4
    conv2_channels: int = 8
    fc1_features: int = 4
    architecture: Literal["cnn", "mlp"] = "cnn"

    def __post_init__(self) -> None:
        if self.architecture not in ("cnn", "mlp"):
            raise ValueError("architecture must be 'cnn' or 'mlp'")
        if min(self.conv1_channels, self.conv2_channels, self.fc1_features) < 1:
            raise ValueError("Model layer sizes must all be positive")


class MnistClassifier(nn.Module):
    """Configurable CNN or one-hidden-layer MLP for 28x28 MNIST images."""

    def __init__(self, config: MnistModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or MnistModelConfig()
        if self.config.architecture == "mlp":
            self.flatten = nn.Flatten(start_dim=1)
            self.fc1 = nn.Linear(28 * 28, self.config.fc1_features)
            self.relu3 = nn.ReLU()
            self.classifier = nn.Linear(self.config.fc1_features, 10)
            return

        self.conv1 = nn.Conv2d(1, self.config.conv1_channels, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(
            self.config.conv1_channels,
            self.config.conv2_channels,
            kernel_size=3,
            padding=1,
        )
        self.relu2 = nn.ReLU()
        self.flatten = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(self.config.conv2_channels * 14 * 14, self.config.fc1_features)
        self.relu3 = nn.ReLU()
        self.classifier = nn.Linear(self.config.fc1_features, 10)

    def forward(self, images: Tensor) -> Tensor:
        if self.config.architecture == "mlp":
            activations = self.flatten(images)
            activations = self.relu3(self.fc1(activations))
            return self.classifier(activations)

        activations = self.pool(self.relu1(self.conv1(images)))
        activations = self.relu2(self.conv2(activations))
        activations = self.flatten(activations)
        activations = self.relu3(self.fc1(activations))
        return self.classifier(activations)


def describe_model(model: MnistClassifier) -> dict[str, Any]:
    """Describe module outputs and parameter shapes using PyTorch FX."""
    traced = symbolic_trace(model)
    with torch.inference_mode():
        ShapeProp(traced).propagate(torch.zeros((1, 1, 28, 28)))

    layers: list[dict[str, Any]] = []
    for node in traced.graph.nodes:
        if node.op != "call_module":
            continue
        module = traced.get_submodule(str(node.target))
        tensor_meta = node.meta.get("tensor_meta")
        layer_parameters = {
            name: {"shape": list(parameter.shape), "count": parameter.numel()}
            for name, parameter in module.named_parameters(recurse=False)
        }
        layers.append(
            {
                "name": str(node.target),
                "type": type(module).__name__,
                "output_shape": (
                    list(tensor_meta.shape) if tensor_meta is not None else None
                ),
                "parameters": layer_parameters,
                "parameter_count": sum(
                    parameter.numel()
                    for parameter in module.parameters(recurse=False)
                ),
            }
        )

    output_node = next(node for node in traced.graph.nodes if node.op == "output")
    output_meta = output_node.meta.get("tensor_meta")
    return {
        "input_shape": [1, 1, 28, 28],
        "output_shape": list(output_meta.shape) if output_meta is not None else None,
        "config": asdict(model.config),
        "layers": layers,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
