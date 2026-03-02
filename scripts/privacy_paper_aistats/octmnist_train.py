"""
Train a model on the OCT-MNIST dataset using abstract gradient training for a wide range of `k_private` values.
We use the following setting:
- The model is first pre-trained on the dataset with the drusen class removed, i.e. trained to distinguish normal vs.
    (choroidal neovascularization, diabetic macular edem) classes.
- We'll then fine-tune the model on the full dataset (including the drusen class) using Abstract Gradient Training for
    privacy-safe certification.
- The model is a convolutional network with 3 convolutional layers and 2 fully connected layers. The pre-training will
    train all the layers, while the fine-tuning only trains the dense layers using AGT.
"""

import os
import copy

import tqdm
import torch
import torch.utils.data
import torchvision

from medmnist import OCTMNIST  # python -m pip install git+https://github.com/MedMNIST/MedMNIST.git
import abstract_gradient_training as agt
from abstract_gradient_training import AGTConfig
from abstract_gradient_training.bounded_models import IntervalBoundedModel
from script_utils import make_dirs

SEED = 1
USE_CACHED = True  # whether to run results from scratch or load previous runs

# pretraining hyperparameters
PRETRAIN_BATCHSIZE = 100
PRETRAIN_N_EPOCHS = 20
PRETRAIN_LEARNING_RATE = 0.001

# fine-tuning (with AGT) hyperparameters
BATCHSIZE = 5000
NOMINAL_CONFIG = AGTConfig(
    fragsize=2000,
    learning_rate=0.2,
    n_epochs=2,
    device="cuda:1",
    loss="binary_cross_entropy",
    log_level="ERROR",
    lr_decay=2.0,
    clip_gamma=1.0,
    lr_min=0.001,
)


# k_private values to sweep over
K_PRIVATE_VALS = list(range(0, 50, 1)) + list(range(50, 201, 5))
K_UNLEARNING_VALS = list(range(0, 2001, 100))


def get_dataset(exclude_classes=None, balanced=False):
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

    # form dataloaders
    train_dataset = torch.utils.data.TensorDataset(train_imgs, train_labels)
    test_dataset = torch.utils.data.TensorDataset(test_imgs, test_labels)
    return train_dataset, test_dataset


def get_pretrained_model():
    """Get the pretrained OCT MedMNIST model. If it doesn't exist, pretrain one."""
    _, model_dir, _, _ = make_dirs()
    model_path = f"{model_dir}/medmnist_{SEED}.ckpt"
    torch.manual_seed(SEED)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 16, 4, 2, 0),
        torch.nn.ReLU(),
        torch.nn.Conv2d(16, 32, 4, 1, 0),
        torch.nn.ReLU(),
        torch.nn.Flatten(),
        torch.nn.Linear(3200, 100),
        torch.nn.ReLU(),
        torch.nn.Linear(100, 1),
    )
    device = torch.device(NOMINAL_CONFIG.device)
    # check if a pre-trained model exists
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model = model.to(device)
        return model

    # else train the model
    dataset_pretrain, _ = get_dataset(exclude_classes=[2], balanced=True)
    dl_pretrain = torch.utils.data.DataLoader(dataset_pretrain, batch_size=PRETRAIN_BATCHSIZE, shuffle=True)
    model = model.to(device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=PRETRAIN_LEARNING_RATE)  # type: ignore
    progress_bar = tqdm.trange(
        PRETRAIN_N_EPOCHS,
        desc="Epoch",
    )
    for _ in progress_bar:
        for i, (x, u) in enumerate(dl_pretrain):
            # Forward pass
            u, x = u.to(device), x.to(device)
            output = model(x)
            loss = criterion(output.squeeze().float(), u.squeeze().float())
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if i % 100 == 0:
                progress_bar.set_postfix(loss=loss.item())
    # save the model
    with open(model_path, "wb") as file:
        torch.save(model.state_dict(), file)

    return model


def run_with_config(config, model, dataset_train, dataset_test_drusen, results_path, privacy=True):
    """If results for this configuration are already computed, load them from disk. Otherwise, run the certified
    training using AGT, then save and return the results."""
    fname = f"{results_path}_{config.hash()}"
    if os.path.isfile(fname) and USE_CACHED:  # run exists, so return the previous results
        conv_bounded_model = IntervalBoundedModel(model[0:5], trainable=False)
        bounded_model = IntervalBoundedModel(model[5:], transform=conv_bounded_model)
        bounded_model.load_params(fname)
    else:
        # check whether the given config should be either unlearning or privacy training
        assert not (config.k_unlearn and config.k_private)
        torch.manual_seed(SEED)
        dl_train = torch.utils.data.DataLoader(dataset_train, batch_size=BATCHSIZE, shuffle=True)
        dl_test_drusen = torch.utils.data.DataLoader(dataset_test_drusen, batch_size=BATCHSIZE, shuffle=False)
        conv_bounded_model = IntervalBoundedModel(model[0:5], trainable=False)
        bounded_model = IntervalBoundedModel(model[5:], transform=conv_bounded_model)
        if privacy:
            agt.privacy_certified_training(bounded_model, config, dl_train, dl_test_drusen)
        else:
            agt.unlearning_certified_training(bounded_model, config, dl_train, dl_test_drusen)
        bounded_model.save_params(fname)
    return bounded_model


def get_privacy_sweep(k_private_vals=None, gamma=NOMINAL_CONFIG.clip_gamma):
    """Perform a sweep of runs, for various values of k_private and return the results as a dict of k: BoundedModel."""
    results_dir, model_dir, _, _ = make_dirs()
    model_path = f"{model_dir}/medmnist_{SEED}.ckpt"
    results_path = f"{results_dir}/octmnist_{SEED}"
    torch.manual_seed(SEED)
    dataset_train, _ = get_dataset(exclude_classes=[0, 1], balanced=True)  # a mix of drusen (2) and normal (3)
    _, dataset_test_drusen = get_dataset(exclude_classes=[0, 1, 3])  # drusen only (class 2)
    model = get_pretrained_model()
    privacy_results = {}  # the results dictionary will be indexed by results[k_private]
    if k_private_vals is None:
        k_private_vals = K_PRIVATE_VALS

    config = copy.deepcopy(NOMINAL_CONFIG)
    config.clip_gamma = gamma
    config.metadata = f"model={model_path}, seed={SEED}, batchsize={BATCHSIZE}"
    # do one run with k_private = 0 logging everything
    config.log_level = "INFO"
    privacy_results[0] = run_with_config(config, model, dataset_train, dataset_test_drusen, results_path)
    config.log_level = "ERROR"

    print("Getting privacy sweep results...")
    for k_private in (pbar := tqdm.tqdm(k_private_vals)):
        pbar.set_postfix_str(f"{k_private = }")
        config.k_private = k_private
        privacy_results[k_private] = run_with_config(config, model, dataset_train, dataset_test_drusen, results_path)
    return privacy_results


def get_unlearning_sweep(k_unlearning_vals=None, gamma=NOMINAL_CONFIG.clip_gamma):
    """Perform a sweep of runs, for various values of k_unlearn and return the results as a dict of k: BoundedModel."""
    results_dir, model_dir, _, _ = make_dirs()
    model_path = f"{model_dir}/medmnist_{SEED}.ckpt"
    results_path = f"{results_dir}/octmnist_{SEED}"
    torch.manual_seed(SEED)
    dataset_train, _ = get_dataset(exclude_classes=[0, 1], balanced=True)  # a mix of drusen (2) and normal (3)
    _, dataset_test_drusen = get_dataset(exclude_classes=[0, 1, 3])  # drusen only (class 2)
    model = get_pretrained_model()
    unlearning_results = {}  # the results dictionary will be indexed by results[k_private]
    if k_unlearning_vals is None:
        k_unlearning_vals = K_UNLEARNING_VALS

    config = copy.deepcopy(NOMINAL_CONFIG)
    config.clip_gamma = gamma
    config.metadata = f"model={model_path}, seed={SEED}, batchsize={BATCHSIZE}, unlearning"
    # do one run with k_private = 0 logging everything
    config.log_level = "INFO"
    unlearning_results[0] = run_with_config(
        config, model, dataset_train, dataset_test_drusen, results_path, privacy=False
    )
    config.log_level = "ERROR"

    print("Getting unlearning sweep results...")
    for k_unlearn in (pbar := tqdm.tqdm(k_unlearning_vals)):
        pbar.set_postfix_str(f"{k_unlearn = }")
        config.k_unlearn = k_unlearn
        unlearning_results[k_unlearn] = run_with_config(
            config, model, dataset_train, dataset_test_drusen, results_path, privacy=False
        )
    return unlearning_results


if __name__ == "__main__":
    get_privacy_sweep()
    get_unlearning_sweep()
