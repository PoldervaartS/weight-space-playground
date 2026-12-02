import argparse
from pathlib import Path
from typing import Sequence

from weight_space_playground.evaluate import evaluate_and_report
from weight_space_playground.llm.mnist_tools import MnistWeightTools
from weight_space_playground.llm.openai_provider import OpenAIProvider
from weight_space_playground.llm.tools import ToolRegistry
from weight_space_playground.llm.trace import ToolTrace
from weight_space_playground.model import MnistModelConfig, describe_model

DEFAULT_INSTRUCTIONS = (
    "You are programming a small MNIST classifier by directly inspecting and "
    "editing its weights. Do not use gradient descent, optimizers, or training "
    "loops. Use the validation tool to measure changes, and do not request the "
    "official test set. Only use the provided tools to inspect, edit, and "
    "evaluate the model. Before risky weight edits, save a named checkpoint. "
    "After edits, evaluate validation performance; if it gets worse, reload the "
    "checkpoint to restore the prior weights."
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ask an OpenAI model to inspect and directly edit MNIST weights."
    )
    parser.add_argument("--model", required=True, help="OpenAI model ID to call.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory used by torchvision to cache MNIST.",
    )
    parser.add_argument(
        "--weights-file",
        type=Path,
        default=Path("artifacts/mnist_cnn_weights.pt"),
        help="File where direct weight edits are saved.",
    )
    parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=12,
        help="Maximum number of tool-call round trips.",
    )
    parser.add_argument("--conv1-channels", type=int, default=4)
    parser.add_argument("--conv2-channels", type=int, default=8)
    parser.add_argument("--fc1-features", type=int, default=32)
    parser.add_argument(
        "--trace-file",
        type=Path,
        help="JSONL trace output path (must not already exist).",
    )
    parser.add_argument("prompt", help="Task for the model.")
    args = parser.parse_args(argv)
    if args.max_tool_rounds < 1:
        parser.error("--max-tool-rounds must be at least 1")

    model_config = MnistModelConfig(
        conv1_channels=args.conv1_channels,
        conv2_channels=args.conv2_channels,
        fc1_features=args.fc1_features,
    )
    experiment_tools = MnistWeightTools(
        args.data_dir,
        args.weights_file,
        model_config,
    )
    registry = ToolRegistry()
    experiment_tools.register(registry)

    trace = ToolTrace.create(args.trace_file)
    provider = OpenAIProvider(args.model, args.max_tool_rounds)
    answer = provider.respond(
        args.prompt,
        DEFAULT_INSTRUCTIONS,
        registry,
        trace,
        model_description=describe_model(experiment_tools.model),
    )
    print(answer)
    print("Final evaluation on the official test split:")
    evaluate_and_report(
        experiment_tools.model,
        args.data_dir,
        "test",
        weights=experiment_tools.model.state_dict(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
