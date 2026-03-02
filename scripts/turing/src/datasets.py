"""Datasets for our experiments."""

import torch
import torch.utils.data
import torchvision
import sklearn
import sklearn.datasets
import sklearn.model_selection
import sklearn.preprocessing
import numpy as np

import uci_datasets
from medmnist import OCTMNIST


def normalise_features(x_train, x_test):
    """Normalise the features to the range [0, 1]."""
    mu, std = x_train.mean(axis=0), x_train.std(axis=0)
    x_train = (x_train - mu) / std
    x_test = (x_test - mu) / std
    return x_train, x_test


def add_features(x):
    """Add polynomial features to the data."""
    poly = sklearn.preprocessing.PolynomialFeatures(degree=3, interaction_only=False, include_bias=False)
    return poly.fit_transform(x)


def get_blobs(batchsize, n_batches, seed, test_size=300, cluster_std=0.75, cluster_pos=1.0):
    """
    Get dataloaders for the blobs dataset using sklearn.datasets.
    """
    stds = [cluster_std, cluster_std]
    centers = np.array([[cluster_pos, cluster_pos], [-cluster_pos, -cluster_pos]])
    x, y, *_ = sklearn.datasets.make_blobs(
        centers=centers, cluster_std=stds, random_state=seed, n_samples=n_batches * batchsize + test_size, n_features=2
    )
    x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(
        x, y, test_size=test_size / (n_batches * batchsize + test_size), random_state=seed
    )
    # convert to pytorch tensors
    train_dataset = torch.utils.data.TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train))
    test_dataset = torch.utils.data.TensorDataset(torch.from_numpy(x_test).float(), torch.from_numpy(y_test))
    return train_dataset, test_dataset


def get_uci_houseelectric():
    """Get the uci-houseelectric dataset."""
    data = uci_datasets.Dataset("houseelectric")
    x_train, y_train, x_test, y_test = data.get_split(split=0)

    # Normalise the features and labels
    x_train_mu, x_train_std = x_train.mean(axis=0), x_train.std(axis=0)
    x_train = (x_train - x_train_mu) / x_train_std
    x_test = (x_test - x_train_mu) / x_train_std

    # Normalise in the range [0, 1]
    y_train_mu, y_train_std = y_train.mean(axis=0), y_train.std(axis=0)
    y_train = (1 + y_train - y_train_mu) / (2 * y_train_std)
    y_test = (1 + y_test - y_train_mu) / (2 * y_train_std)

    # Form datasets and dataloaders
    train_data = torch.utils.data.TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float())
    test_data = torch.utils.data.TensorDataset(torch.from_numpy(x_test).float(), torch.from_numpy(y_test).float())
    return train_data, test_data


def get_halfmoons(batchsize, n_batches, seed, test_size=300, noise=0.1, sep=0.2, normalise=True):
    """
    Get dataloaders for the halfmoons dataset using sklearn.datasets, and adding quadratic and cubic features.
    """
    # get the dataset
    x, y = sklearn.datasets.make_moons(noise=noise, random_state=seed, n_samples=n_batches * batchsize + test_size)
    # add separation to the moons
    x[y == 0, 1] += sep
    # split the dataset and add polynomial features
    x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(
        x, y, test_size=test_size, random_state=seed
    )
    x_train = add_features(x_train)
    x_test = add_features(x_test)
    x_train, x_test = normalise_features(x_train, x_test) if normalise else (x_train, x_test)

    train_dataset = torch.utils.data.TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train))
    test_dataset = torch.utils.data.TensorDataset(torch.from_numpy(x_test).float(), torch.from_numpy(y_test))

    return train_dataset, test_dataset


def get_octmnist(exclude_classes=None, balanced=False, encode: torch.nn.Sequential | None = None):
    """
    Get OCT MedMNIST dataset as a binary classification problem of class 3 (normal) vs classes 0, 1, 2.
    """

    # get the datasets
    train_dataset = OCTMNIST(split="train", transform=torchvision.transforms.ToTensor())
    test_dataset = OCTMNIST(split="test", transform=torchvision.transforms.ToTensor())
    train_imgs, train_labels = train_dataset.imgs, train_dataset.labels
    test_imgs, test_labels = test_dataset.imgs, test_dataset.labels

    # filter out excluded classes
    if exclude_classes is not None:
        for e in exclude_classes:
            train_imgs = train_imgs[(train_labels != e).squeeze()]
            train_labels = train_labels[(train_labels != e).squeeze()]
            test_imgs = test_imgs[(test_labels != e).squeeze()]
            test_labels = test_labels[(test_labels != e).squeeze()]

    # convert to a binary classification problem
    train_labels = train_labels != 3  # i.e. 0 = normal, 1 = abnormal
    test_labels = test_labels != 3

    # apply the appropriate scaling and transposition
    train_imgs = torch.tensor(train_imgs, dtype=torch.float32).unsqueeze(1) / 255
    test_imgs = torch.tensor(test_imgs, dtype=torch.float32).unsqueeze(1) / 255
    train_labels = torch.tensor(train_labels, dtype=torch.int64)
    test_labels = torch.tensor(test_labels, dtype=torch.int64)

    # balance the training dataset such that the number of samples in each class is equal
    if balanced:
        n_ones = int(train_labels.sum().item())
        n_zeros = len(train_labels) - n_ones
        n_samples = min(n_ones, n_zeros)
        # find the indices of the ones, and then randomly sample n_samples from them
        idx_ones = torch.where(train_labels == 1)[0]
        ones_selection = torch.randperm(n_ones)
        idx_ones = idx_ones[ones_selection][:n_samples]
        # find the indices of the zeros, and then randomly sample n_samples from them
        idx_zeros = torch.where(train_labels == 0)[0]
        zeros_selection = torch.randperm(n_zeros)
        idx_zeros = idx_zeros[zeros_selection][:n_samples]
        idx = torch.cat([idx_ones, idx_zeros])
        train_imgs, train_labels = train_imgs[idx], train_labels[idx]

    if encode:
        with torch.no_grad():
            train_imgs, test_imgs = train_imgs.to(encode[0].weight.device), test_imgs.to(encode[0].weight.device)
            train_imgs = encode(train_imgs)
            test_imgs = encode(test_imgs)
        train_imgs, test_imgs = train_imgs.cpu(), test_imgs.cpu()

    # form dataloaders
    train_dataset = torch.utils.data.TensorDataset(train_imgs, train_labels.squeeze())
    test_dataset = torch.utils.data.TensorDataset(test_imgs, test_labels.squeeze())
    return train_dataset, test_dataset
