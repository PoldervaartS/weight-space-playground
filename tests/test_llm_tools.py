import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from weight_space_playground.evaluate import (
    ClassPerformance,
    evaluate_per_class,
    main as evaluate_main,
)
from weight_space_playground.llm import cli as llm_cli
from weight_space_playground.llm.mnist_tools import MnistWeightTools
from weight_space_playground.llm.openai_provider import OpenAIProvider
from weight_space_playground.llm.tools import ToolDefinition, ToolRegistry
from weight_space_playground.llm.trace import ToolTrace
from weight_space_playground.model import (
    MnistClassifier,
    MnistModelConfig,
    describe_model,
)
from weight_space_playground.weight_program import load_weight_checkpoint


class ToolRegistryTests(unittest.TestCase):
    def test_registers_strict_function_and_executes_json_arguments(self) -> None:
        registry = ToolRegistry()
        registry.register(
            ToolDefinition(
                name="echo_value",
                description="Echo a value.",
                parameters={
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
                handler=lambda arguments: arguments["value"],
            )
        )

        schema = registry.openai_tools()[0]
        self.assertEqual(schema["type"], "function")
        self.assertTrue(schema["strict"])
        self.assertEqual(registry.execute("echo_value", '{"value":"ok"}'), '"ok"')

    def test_rejects_unknown_tool_and_non_object_arguments(self) -> None:
        registry = ToolRegistry()
        with self.assertRaisesRegex(KeyError, "unregistered tool"):
            registry.execute("missing", "{}")
        registry.register(
            ToolDefinition(
                name="noop",
                description="Does nothing.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
                handler=lambda _: None,
            )
        )
        with self.assertRaisesRegex(ValueError, "JSON object"):
            registry.execute("noop", "[]")


class MnistWeightToolsTests(unittest.TestCase):
    def test_default_model_uses_four_fc1_features(self) -> None:
        model = MnistClassifier()

        self.assertEqual(model.config.fc1_features, 4)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 6662)

    def test_one_hidden_layer_mlp_architecture(self) -> None:
        model = MnistClassifier(MnistModelConfig(architecture="mlp"))

        description = describe_model(model)
        layers = {layer["name"]: layer for layer in description["layers"]}

        self.assertEqual(description["output_shape"], [1, 10])
        self.assertEqual(layers["flatten"]["output_shape"], [1, 784])
        self.assertEqual(layers["fc1"]["output_shape"], [1, 4])
        self.assertEqual(layers["classifier"]["output_shape"], [1, 10])
        self.assertNotIn("conv1", layers)
        self.assertEqual(description["total_parameters"], 3190)

    def test_from_scratch_resets_and_saves_zero_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            weights_file = Path(directory) / "weights.pt"
            torch.save(
                {
                    name: torch.ones_like(parameter)
                    for name, parameter in MnistClassifier().named_parameters()
                },
                weights_file,
            )

            experiment = MnistWeightTools(
                weights_file=weights_file,
                start_zero=True,
            )

            self.assertTrue(
                all(
                    torch.count_nonzero(parameter).item() == 0
                    for parameter in experiment.model.parameters()
                )
            )
            saved = load_weight_checkpoint(weights_file)
            self.assertTrue(
                all(torch.count_nonzero(parameter).item() == 0 for parameter in saved.values())
            )

    def test_modular_cnn_description_reports_layer_shapes_and_parameters(self) -> None:
        model = MnistClassifier(
            MnistModelConfig(
                conv1_channels=2,
                conv2_channels=3,
                fc1_features=5,
            )
        )

        description = describe_model(model)
        layers = {layer["name"]: layer for layer in description["layers"]}

        self.assertEqual(layers["conv1"]["output_shape"], [1, 2, 28, 28])
        self.assertEqual(layers["pool"]["output_shape"], [1, 2, 14, 14])
        self.assertEqual(layers["conv2"]["output_shape"], [1, 3, 14, 14])
        self.assertEqual(layers["fc1"]["output_shape"], [1, 5])
        self.assertEqual(layers["classifier"]["output_shape"], [1, 10])
        self.assertEqual(
            description["total_parameters"],
            sum(parameter.numel() for parameter in model.parameters()),
        )

    def test_weight_tools_expose_configured_cnn_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = MnistWeightTools(
                weights_file=Path(directory) / "weights.pt",
                model_config=MnistModelConfig(
                    conv1_channels=2,
                    conv2_channels=3,
                    fc1_features=5,
                ),
            )
            registry = ToolRegistry()
            experiment.register(registry)

            write_tool = next(
                tool
                for tool in registry.openai_tools()
                if tool["name"] == "write_weight_slices"
            )
            registered_names = {tool["name"] for tool in registry.openai_tools()}
            update_schema = write_tool["parameters"]["properties"]["updates"][
                "items"
            ]
            parameter_enum = update_schema["properties"]["parameter"]["enum"]

        self.assertEqual(
            set(parameter_enum),
            set(dict(experiment.model.named_parameters())),
        )
        self.assertIn("updates", write_tool["parameters"]["required"])
        self.assertNotIn("maxItems", write_tool["parameters"]["properties"]["updates"])
        self.assertIn("conv2.weight", parameter_enum)
        self.assertNotIn("save_model_checkpoint", registered_names)
        self.assertNotIn("load_model_checkpoint", registered_names)

    def test_validation_evaluation_prints_current_score(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = MnistWeightTools(
                weights_file=Path(directory) / "weights.pt"
            )
            registry = ToolRegistry()
            experiment.register(registry)
            results = [
                ClassPerformance(7, 0, 100, 0.0, 3, 100),
                ClassPerformance(3, 42, 100, 42.0, 7, 58),
            ]
            output = StringIO()
            with patch(
                "weight_space_playground.llm.mnist_tools.evaluate_per_class",
                return_value=results,
            ), redirect_stdout(output):
                result = json.loads(registry.execute("evaluate_validation", "{}"))

            registered_names = {tool["name"] for tool in registry.openai_tools()}

        self.assertIn("Current validation score: 21.00% (42/200)", output.getvalue())
        self.assertIn("Digit 7: 0.00% (0/100)", output.getvalue())
        self.assertEqual(result["accuracy_percent"], 21.0)
        self.assertEqual(result["class_performance"][0]["label"], 7)
        self.assertNotIn("get_class_performance", registered_names)

    def test_per_class_evaluation_sorts_worst_first(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = MnistWeightTools(
                weights_file=Path(directory) / "weights.pt"
            )
            dataset = TensorDataset(
                torch.zeros((10, 1, 28, 28)),
                torch.arange(10),
            )
            loader = DataLoader(dataset, batch_size=10)
            with patch(
                "weight_space_playground.evaluate.make_dataloader",
                return_value=loader,
            ):
                results = evaluate_per_class(
                    experiment.model,
                    Path(directory),
                    "validation",
                    weights=experiment.model.state_dict(),
                )

        self.assertEqual(results[0].label, 1)
        self.assertEqual(results[0].accuracy_percent, 0.0)
        self.assertEqual(results[-1].label, 0)
        self.assertEqual(results[-1].accuracy_percent, 100.0)

    def test_evaluator_displays_classes_worst_first_by_default(self) -> None:
        results = [
            ClassPerformance(7, 0, 100, 0.0, 3, 100),
            ClassPerformance(3, 42, 100, 42.0, 7, 58),
        ]
        output = StringIO()
        with patch(
            "weight_space_playground.evaluate.evaluate_per_class",
            return_value=results,
        ), redirect_stdout(output):
            exit_code = evaluate_main([])

        text = output.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertLess(text.index("Digit 7:"), text.index("Digit 3:"))
        self.assertIn("Per-class accuracy (worst first)", text)

    def test_selected_class_example_returns_pixels_and_activations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = MnistWeightTools(
                weights_file=Path(directory) / "weights.pt"
            )
            registry = ToolRegistry()
            experiment.register(registry)
            labels = torch.arange(10)
            images = (
                labels.to(torch.float32)
                .reshape(10, 1, 1, 1)
                .expand(10, 1, 28, 28)
                / 10
            )
            loader = DataLoader(TensorDataset(images, labels), batch_size=4)

            with patch(
                "weight_space_playground.llm.mnist_tools.make_dataloader",
                return_value=loader,
            ):
                result = json.loads(
                    registry.execute(
                        "inspect_validation_example",
                        '{"label":3,"sample_index":0}',
                    )
                )

        self.assertEqual(result["true_label"], 3)
        self.assertEqual(result["predicted_label"], 0)
        self.assertAlmostEqual(result["input_pixels"][0][0], 0.3, places=6)
        self.assertEqual(
            len(result["activations"]["classifier"]["values"]),
            10,
        )
        self.assertIn("conv1", result["activations"])
        self.assertAlmostEqual(
            sum(result["class_probabilities"]),
            1.0,
            places=6,
        )

    def test_inspect_failing_example_selects_training_misclassifications(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = MnistWeightTools(
                weights_file=Path(directory) / "weights.pt"
            )
            registry = ToolRegistry()
            experiment.register(registry)
            images = (
                torch.arange(1, 5, dtype=torch.float32)
                .reshape(4, 1, 1, 1)
                .expand(4, 1, 28, 28)
                / 10
            )
            labels = torch.tensor([3, 0, 3, 3])
            loader = DataLoader(TensorDataset(images, labels), batch_size=2)

            with patch(
                "weight_space_playground.llm.mnist_tools.make_train_dataloader",
                return_value=loader,
            ) as make_train_loader:
                result = json.loads(
                    registry.execute(
                        "inspect_failing_example",
                        '{"label":3,"sample_index":1}',
                    )
                )
                with self.assertRaisesRegex(ValueError, "No failing training example"):
                    registry.execute(
                        "inspect_failing_example",
                        '{"label":0,"sample_index":0}',
                    )

        self.assertEqual(make_train_loader.call_count, 2)
        self.assertEqual(make_train_loader.call_args.args, (Path("data"),))
        self.assertEqual(result["true_label"], 3)
        self.assertEqual(result["predicted_label"], 0)
        self.assertAlmostEqual(result["input_pixels"][0][0], 0.3, places=6)

    def test_weight_edits_persist_and_can_be_read_back(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            weights_file = Path(directory) / "weights.pt"
            experiment = MnistWeightTools(weights_file=weights_file)
            registry = ToolRegistry()
            experiment.register(registry)

            result = json.loads(
                registry.execute(
                    "write_weight_slices",
                    json.dumps(
                        {
                            "updates": [
                                {
                                    "parameter": "fc1.weight",
                                    "start": 1,
                                    "values": [0.25] * 1025,
                                },
                                {
                                    "parameter": "classifier.bias",
                                    "start": 2,
                                    "values": [0.25, -0.5],
                                },
                            ]
                        }
                    ),
                )
            )

            checkpoint = load_weight_checkpoint(weights_file)
            self.assertEqual(result["update_count"], 2)
            self.assertEqual(result["updated_values"], 1027)
            self.assertEqual(
                checkpoint["fc1.weight"].reshape(-1)[1:1026].tolist(),
                [0.25] * 1025,
            )
            self.assertEqual(checkpoint["classifier.bias"][2:4].tolist(), [0.25, -0.5])
            reloaded = MnistWeightTools(weights_file=weights_file)
            reloaded_registry = ToolRegistry()
            reloaded.register(reloaded_registry)
            result = json.loads(
                reloaded_registry.execute(
                    "read_weight_slice",
                    '{"parameter":"fc1.weight","start":1,"count":1025}',
                )
            )
            self.assertEqual(result["values"], [0.25] * 1025)

    def test_batch_weight_write_validates_all_updates_before_mutating(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = MnistWeightTools(
                weights_file=Path(directory) / "weights.pt"
            )
            registry = ToolRegistry()
            experiment.register(registry)

            with self.assertRaisesRegex(ValueError, "out of bounds"):
                registry.execute(
                    "write_weight_slices",
                    json.dumps(
                        {
                            "updates": [
                                {
                                    "parameter": "classifier.bias",
                                    "start": 0,
                                    "values": [1.0],
                                },
                                {
                                    "parameter": "classifier.bias",
                                    "start": 10,
                                    "values": [2.0],
                                },
                            ]
                        }
                    ),
                )

            self.assertEqual(experiment.model.classifier.bias[0].item(), 0.0)

class OpenAIProviderTests(unittest.TestCase):
    def test_executes_function_call_and_returns_final_response_text(self) -> None:
        registry = ToolRegistry()
        registry.register(
            ToolDefinition(
                name="inspect",
                description="Inspect.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
                handler=lambda _: {"ok": True},
            )
        )
        first_response = SimpleNamespace(
            id="resp_1",
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="inspect",
                    arguments="{}",
                    call_id="call_1",
                )
            ],
            output_text="",
        )
        final_response = SimpleNamespace(id="resp_2", output=[], output_text="Done.")

        with tempfile.TemporaryDirectory() as directory:
            trace = ToolTrace.create(Path(directory) / "trace.jsonl")
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
                provider = OpenAIProvider("test-model", max_tool_rounds=3)
            output = StringIO()
            with patch.object(
                provider._client.responses,
                "create",
                side_effect=[first_response, final_response],
            ) as create:
                with redirect_stdout(output):
                    answer = provider.respond(
                        "Do a task.",
                        "Use the tool.",
                        registry,
                        trace,
                        model_description={"total_parameters": 123},
                    )

            self.assertEqual(answer, "Done.")
            self.assertIn("Model response 1 of 4", output.getvalue())
            self.assertIn("Calling tool(s) at response 1: inspect", output.getvalue())
            self.assertIn("Model response 2 of 4", output.getvalue())
            self.assertIn(
                '"total_parameters": 123',
                create.call_args_list[0].kwargs["input"],
            )
            second_request = create.call_args_list[1].kwargs
            self.assertEqual(second_request["previous_response_id"], "resp_1")
            self.assertEqual(
                second_request["input"],
                [
                    {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": '{"ok": true}',
                    }
                ],
            )
            events = [
                json.loads(line)
                for line in trace.path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(
            [event["event"] for event in events],
            [
                "run_started",
                "model_response",
                "tool_result",
                "model_response",
                "run_completed",
            ],
        )
        self.assertEqual(events[1]["step"], 1)
        self.assertEqual(events[1]["tool_calls"][0]["name"], "inspect")
        self.assertEqual(events[2]["result"], {"ok": True})
        self.assertTrue(events[3]["final"])

    def test_cli_runs_test_evaluation_after_provider_finishes(self) -> None:
        events: list[str] = []
        captured_instructions: list[str] = []
        captured_model_configs: list[MnistModelConfig] = []
        trace_sentinel = object()

        class FakeExperimentTools:
            def __init__(
                self,
                data_dir: Path,
                weights_file: Path,
                model_config: object,
                start_zero: bool = False,
            ) -> None:
                _ = start_zero
                if not isinstance(model_config, MnistModelConfig):
                    raise AssertionError("CLI passed an invalid model config")
                captured_model_configs.append(model_config)
                self.model = SimpleNamespace(state_dict=lambda: {})
                self.data_dir = data_dir
                self.weights_file = weights_file

            def register(self, registry: ToolRegistry) -> None:
                events.append(f"tools registered: {len(registry.openai_tools())}")

        class FakeProvider:
            def __init__(self, model: str, max_tool_rounds: int) -> None:
                self.model = model
                self.max_tool_rounds = max_tool_rounds

            def respond(
                self,
                prompt: str,
                instructions: str,
                tools: ToolRegistry,
                trace: object,
                model_description: dict[str, object] | None = None,
            ) -> str:
                _ = prompt, tools
                captured_instructions.append(instructions)
                if trace is not trace_sentinel:
                    raise AssertionError("CLI passed a different trace instance")
                if model_description != {"architecture": "test"}:
                    raise AssertionError("CLI passed an unexpected model description")
                events.append("tool-calling finished")
                return "Final answer"

        def fake_evaluation(*args: object, **_: object) -> None:
            events.append("test evaluation")
            self.assertEqual(args[2], "test")

        output = StringIO()
        with (
            patch.object(llm_cli, "MnistWeightTools", FakeExperimentTools),
            patch.object(llm_cli, "OpenAIProvider", FakeProvider),
            patch.object(
                llm_cli,
                "describe_model",
                return_value={"architecture": "test"},
            ),
            patch.object(llm_cli, "evaluate_and_report", fake_evaluation),
            patch.object(ToolTrace, "create", return_value=trace_sentinel),
            redirect_stdout(output),
        ):
            exit_code = llm_cli.main(
                [
                    "--model",
                    "test-model",
                    "--max-tool-rounds",
                    "50",
                    "--architecture",
                    "mlp",
                    "--from-scratch",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(captured_model_configs[0].architecture, "mlp")
        self.assertIn("configured maximum is 50 tool-call rounds", captured_instructions[0])
        self.assertIn(
            "leaving up to 49 additional tool-call rounds",
            captured_instructions[0],
        )
        self.assertIn("evaluate after each coherent batch", captured_instructions[0])
        self.assertLess(
            events.index("tool-calling finished"),
            events.index("test evaluation"),
        )
        self.assertIn("Final evaluation on the official test split:", output.getvalue())
        self.assertNotIn("not an unbiased held-out estimate", output.getvalue())


if __name__ == "__main__":
    unittest.main()
