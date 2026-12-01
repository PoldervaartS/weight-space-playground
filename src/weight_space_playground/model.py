from torch import Tensor, nn


class MnistClassifier(nn.Module):
    """Linear classifier with directly interpretable per-digit weight maps."""

    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(28 * 28, 10)

    def forward(self, images: Tensor) -> Tensor:
        return self.classifier(images.flatten(start_dim=1))
