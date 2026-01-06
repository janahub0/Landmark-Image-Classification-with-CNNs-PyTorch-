import os
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
from torchvision import datasets
import torchvision.transforms as T
from .helpers import get_data_location, compute_mean_and_std


class Predictor(nn.Module):
    """
    Wraps a model for inference, applying transforms and softmax.
    """
    def __init__(self, model, class_names, mean, std):
        super().__init__()

        self.model = model.eval()  # Make sure model is in eval mode
        self.class_names = class_names

        # Use nn.Sequential because it's TorchScript compatible
        self.transforms = nn.Sequential(
            T.Resize([256]),  # single int value in list due to TorchScript type restrictions
            T.CenterCrop(224),
            T.ConvertImageDtype(torch.float),
            T.Normalize(mean.tolist(), std.tolist())
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            # Apply transforms
            x = self.transforms(x)
            # Get logits from the model
            x = self.model(x)
            # Apply softmax across classes
            x = F.softmax(x, dim=1)
            return x


def predictor_test(test_dataloader, model_reloaded):
    """
    Test the predictor on the given dataloader.
    Uses softmax outputs to determine predictions.
    """
    folder = get_data_location()
    test_data = datasets.ImageFolder(os.path.join(folder, "test"), transform=T.ToTensor())

    pred = []
    truth = []

    for x in tqdm(test_data, total=len(test_dataloader.dataset), leave=True, ncols=80):
        # x[0] is image, x[1] is label
        softmax = model_reloaded(x[0].unsqueeze(dim=0))  # add batch dimension
        idx = softmax.squeeze().argmax()  # predicted class index

        pred.append(int(idx))
        truth.append(int(x[1]))

    pred = np.array(pred)
    truth = np.array(truth)

    accuracy = (pred == truth).sum() / pred.shape[0]
    print(f"Accuracy: {accuracy:.4f}")

    return truth, pred


######################################################################################
#                                     TESTS
######################################################################################
import pytest


@pytest.fixture(scope="session")
def data_loaders():
    from .data import get_data_loaders
    return get_data_loaders(batch_size=2)


def test_model_construction(data_loaders):
    from .model import MyModel

    mean, std = compute_mean_and_std()
    model = MyModel(num_classes=3, dropout=0.3)

    dataiter = iter(data_loaders["train"])
    images, labels = next(dataiter)

    predictor = Predictor(model, class_names=['a', 'b', 'c'], mean=mean, std=std)
    out = predictor(images)

    assert isinstance(out, torch.Tensor), "Output should be a Tensor"
    assert out.shape == torch.Size([2, 3]), f"Expected shape (2,3), got {out.shape}"
    assert torch.isclose(out[0].sum(), torch.tensor(1.0)), "Softmax output should sum to 1"
