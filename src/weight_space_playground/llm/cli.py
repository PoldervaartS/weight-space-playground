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
    "loops. Use the validation tool to measure changes. Only use the provided "
    "tools to inspect, edit, and evaluate the model. Batch related changes "
    "across parameters in one write_weight_slices call; avoid separate calls "
    "for each parameter slice. Evaluate after a coherent batch of edits."
)

FROM_SCRATCH_INSTRUCTIONS = (
    "You are writing a small MNIST classifier entirely from scratch, with all "
    "weights initialized to zero. Use the architecture provided in the model "
    "description and reason about the digits while directly editing weights; "
    "do not use gradient descent, optimizers, or training loops. MNIST inputs "
    "are one 28x28 grayscale image with pixels normalized to [0, 1]. The 10 "
    "output logits correspond to digits 0 through 9. Use the validation tool "
    "to measure forward-pass behavior. Only use the provided tools to inspect, "
    "edit, and evaluate the model. Batch related changes across parameters in "
    "one write_weight_slices call; avoid separate calls for each parameter "
    "slice. Evaluate after a coherent batch of edits."
)

DEFAULT_FROM_SCRATCH_PROMPT = (
    "Design and write the network weights from scratch for MNIST digit "
    "classification. Start with the zero-initialized network and improve "
    "validation accuracy by directly editing parameter slices. No gradients, "
    "training loops, or data fitting are allowed."
)

ITERATIVE_TOOL_GUIDANCE = (
    "Work iteratively to maximize validation accuracy. First inspect the model "
    "and measure a baseline. Use per-digit results and, when useful, example "
    "activations to choose a concrete change. Batch related edits in one "
    "write_weight_slices call, evaluate after each coherent batch, and use the "
    "measured results to plan the next change. Continue iterating while useful "
    "rounds remain; stop early only when no promising improvement remains. "
    "Use validation tools for evaluation. inspect_failing_example selects "
    "currently misclassified examples from the training subset and does not "
    "expose validation or official test data. "
    "The configured maximum is "
    "{max_tool_rounds} tool-call rounds. If this initial assistant response "
    "includes tool calls, it counts as round 1, leaving up to "
    "{additional_tool_rounds} additional tool-call "
    "rounds afterward; the CLI allows one final response without tool calls."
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
        help=(
            "File where direct weight edits are saved. By default, a separate "
            "artifacts/mnist_<architecture>_weights.pt file is used."
        ),
    )
    parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=12,
        help="Maximum number of tool-call round trips.",
    )
    parser.add_argument("--fc1-features", type=int, default=4)
    parser.add_argument(
        "--trace-file",
        type=Path,
        help="JSONL trace output path (must not already exist).",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Reset the active weights to zero before the run.",
    )
    parser.add_argument(
        "--architecture",
        choices=("cnn", "mlp"),
        default="cnn",
        help="Use the CNN or a fully connected network with one hidden layer.",
    )
    parser.add_argument("prompt", nargs="?", help="Task for the model.")
    args = parser.parse_args(argv)
    if args.max_tool_rounds < 1:
        parser.error("--max-tool-rounds must be at least 1")
    if args.prompt is None and not args.from_scratch:
        parser.error("prompt is required unless --from-scratch is used")

    model_config = MnistModelConfig(
        architecture=args.architecture,
        fc1_features=args.fc1_features,
    )
    if args.from_scratch:
        experiment_tools = MnistWeightTools(
            args.data_dir,
            args.weights_file,
            model_config,
            start_zero=True,
        )
    else:
        experiment_tools = MnistWeightTools(
            args.data_dir,
            args.weights_file,
            model_config,
        )
    registry = ToolRegistry()
    experiment_tools.register(registry)

    trace = ToolTrace.create(args.trace_file)
    provider = OpenAIProvider(args.model, args.max_tool_rounds)
    instructions = DEFAULT_INSTRUCTIONS
    if args.from_scratch:
        prompt = (
            args.prompt
            if isinstance(args.prompt, str)
            else DEFAULT_FROM_SCRATCH_PROMPT
        )
        instructions = FROM_SCRATCH_INSTRUCTIONS
    else:
        prompt = args.prompt
        if not isinstance(prompt, str):
            parser.error("prompt is required unless --from-scratch is used")

    round_guidance = ITERATIVE_TOOL_GUIDANCE.format(
        max_tool_rounds=args.max_tool_rounds,
        additional_tool_rounds=args.max_tool_rounds - 1,
    )
    instructions = f"{instructions} {round_guidance}"

    answer = provider.respond(
        prompt,
        instructions,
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
