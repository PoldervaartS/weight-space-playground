import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from weight_space_playground.data import make_dataloader, make_train_dataloader
from weight_space_playground.llm.mnist_tools import MnistWeightTools
from weight_space_playground.model import MnistClassifier, MnistModelConfig
from weight_space_playground.train import main as train_main
from weight_space_playground.weight_program import load_weight_checkpoint


class TrainingTests(unittest.TestCase):
    def test_training_split_excludes_validation_examples(self) -> None:
        dataset = TensorDataset(
            torch.zeros((10_020, 1)),
            torch.arange(10_020),
        )
        with patch("weight_space_playground.data.MNIST", return_value=dataset):
            train_loader = make_train_dataloader(Path("data"))
            validation_loader = make_dataloader("validation", Path("data"))

        train_subset = train_loader.dataset
        validation_subset = validation_loader.dataset
        assert isinstance(train_subset, Subset)
        assert isinstance(validation_subset, Subset)
        train_indices = set(train_subset.indices)
        validation_indices = set(validation_subset.indices)
        self.assertEqual(len(train_indices), 20)
        self.assertEqual(len(validation_indices), 10_000)
        self.assertTrue(train_indices.isdisjoint(validation_indices))
        self.assertEqual(len(train_indices | validation_indices), 10_020)

    def test_trained_checkpoint_loads_in_llm_weight_tools(self) -> None:
        model_config = MnistModelConfig(architecture="mlp", fc1_features=3)
        torch.manual_seed(42)
        initial_weights = {
            name: value.detach().clone()
            for name, value in MnistClassifier(model_config).state_dict().items()
        }
        train_loader = DataLoader(
            TensorDataset(
                torch.ones((2, 1, 28, 28)),
                torch.tensor([1, 2]),
            ),
            batch_size=2,
        )

        with tempfile.TemporaryDirectory() as directory:
            weights_file = Path(directory) / "trained" / "weights.pt"
            with (
                patch(
                    "weight_space_playground.train.make_train_dataloader",
                    return_value=train_loader,
                ),
                patch("weight_space_playground.train.evaluate_and_report"),
                redirect_stdout(StringIO()),
            ):
                result = train_main(
                    [
                        "--architecture",
                        "mlp",
                        "--fc1-features",
                        "3",
                        "--epochs",
                        "1",
                        "--weights-file",
                        str(weights_file),
                    ]
                )

            checkpoint = load_weight_checkpoint(weights_file)
            llm_tools = MnistWeightTools(
                weights_file=weights_file,
                model_config=model_config,
            )

        self.assertEqual(result, 0)
        self.assertTrue(
            any(
                not torch.equal(initial_weights[name], checkpoint[name])
                for name in initial_weights
            )
        )
        self.assertTrue(
            all(
                torch.equal(checkpoint[name], value)
                for name, value in llm_tools.model.state_dict().items()
            )
        )


if __name__ == "__main__":
    unittest.main()
