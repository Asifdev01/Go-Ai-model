import pytest
import torch

from image_classifier.model import SUPPORTED_MODELS, build_model


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_build_model(model_name):
    model = build_model(model_name, num_classes=3, pretrained=False)
    assert model is not None
    output = model(torch.randn(1, 3, 224, 224))
    assert output.shape == (1, 3)


def test_accuracy_calculation():
    predictions = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
    targets = torch.tensor([1, 0])
    assert (predictions.argmax(dim=1) == targets).float().mean().item() == 1.0
