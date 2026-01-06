import math
import torch
import torch.utils.data
from pathlib import Path
from torchvision import datasets, transforms
import multiprocessing

from .helpers import compute_mean_and_std, get_data_location
import matplotlib.pyplot as plt


def get_data_loaders(
    batch_size: int = 32, valid_size: float = 0.2, num_workers: int = 1, limit: int = -1
):
    """
    Create and return the train, validation, and test data loaders.
    """

    data_loaders = {"train": None, "valid": None, "test": None}
    base_path = Path(get_data_location())

    # Compute mean and std of the dataset
    mean, std = compute_mean_and_std()
    print(f"Dataset mean: {mean}, std: {std}")

    # --------------------------------------------------------
    # FIXED DATA TRANSFORMS 
    # --------------------------------------------------------
    data_transforms = {
        "train": transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandAugment(
                num_ops=2,
                magnitude=15,
                interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]),

        "valid": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]),

        "test": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]),
    }

    # --------------------------------------------------------
    # TRAIN & VALIDATION DATASETS
    # --------------------------------------------------------
    train_data = datasets.ImageFolder(base_path / "train", transform=data_transforms["train"])
    valid_data = datasets.ImageFolder(base_path / "train", transform=data_transforms["valid"])

    # Split indices for validation
    n_tot = len(train_data)
    indices = torch.randperm(n_tot)

    if limit > 0:
        indices = indices[:limit]
        n_tot = limit

    split = int(math.ceil(valid_size * n_tot))
    train_idx, valid_idx = indices[split:], indices[:split]

    train_sampler = torch.utils.data.SubsetRandomSampler(train_idx)
    valid_sampler = torch.utils.data.SubsetRandomSampler(valid_idx)

    # --------------------------------------------------------
    # DATALOADERS
    # --------------------------------------------------------
    data_loaders["train"] = torch.utils.data.DataLoader(
        train_data,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
    )

    data_loaders["valid"] = torch.utils.data.DataLoader(
        valid_data,
        batch_size=batch_size,
        sampler=valid_sampler,
        num_workers=num_workers
    )

    # --------------------------------------------------------
    # TEST SET
    # --------------------------------------------------------
    test_data = datasets.ImageFolder(base_path / "test", transform=data_transforms["test"])
    test_sampler = torch.utils.data.SubsetRandomSampler(torch.arange(limit)) if limit > 0 else None

    data_loaders["test"] = torch.utils.data.DataLoader(
        test_data,
        batch_size=batch_size,
        sampler=test_sampler,
        num_workers=num_workers,
        shuffle=False
    )

    return data_loaders


# --------------------------------------------------------
# VISUALIZATION FUNCTION
# --------------------------------------------------------
def visualize_one_batch(data_loaders, max_n: int = 5):
    dataiter = iter(data_loaders["train"])
    images, labels = next(dataiter)

    # Class names
    class_names = data_loaders["train"].dataset.classes

    # Undo normalization
    mean, std = compute_mean_and_std()
    invTrans = transforms.Compose([
        transforms.Normalize(mean=[0.0, 0.0, 0.0], std=1 / std),
        transforms.Normalize(mean=-mean, std=[1.0, 1.0, 1.0]),
    ])
    images = invTrans(images)

    images = torch.permute(images, (0, 2, 3, 1)).clip(0, 1)

    fig = plt.figure(figsize=(25, 4))
    for idx in range(max_n):
        ax = fig.add_subplot(1, max_n, idx + 1, xticks=[], yticks=[])
        ax.imshow(images[idx])
        ax.set_title(class_names[labels[idx].item()])


######################################################################################
#                                     TESTS
######################################################################################
import pytest

@pytest.fixture(scope="session")
def data_loaders():
    return get_data_loaders(batch_size=2, num_workers=0)


def test_data_loaders_keys(data_loaders):
    assert set(data_loaders.keys()) == {"train", "valid", "test"}


def test_data_loaders_output_type(data_loaders):
    dataiter = iter(data_loaders["train"])
    images, labels = next(dataiter)
    assert isinstance(images, torch.Tensor)
    assert isinstance(labels, torch.Tensor)
    assert images[0].shape[-1] == 224


def test_data_loaders_output_shape(data_loaders):
    dataiter = iter(data_loaders["train"])
    images, labels = next(dataiter)
    assert len(images) == 2
    assert len(labels) == 2


def test_visualize_one_batch(data_loaders):
    visualize_one_batch(data_loaders, max_n=2)
