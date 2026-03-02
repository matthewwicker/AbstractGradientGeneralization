""" Run model training using AGT on the blobs dataset."""

import os
import copy

import tqdm
import torch
import torch.utils.data
import numpy as np
import sklearn.datasets
import sklearn.model_selection

import abstract_gradient_training as agt
from abstract_gradient_training.bounded_models import IntervalBoundedModel
from abstract_gradient_training import AGTConfig

import script_utils

# script parameters
USE_CACHED = True
SEED = 1234
torch.manual_seed(SEED)
BATCHSIZE = 2000
NOMINAL_CONFIG = AGTConfig(
    learning_rate=2.0,
    l2_reg=0.02,
    n_epochs=2,
    device="cuda:1",
    loss="cross_entropy",
    lr_decay=0.6,
    lr_min=1e-3,
    clip_gamma=0.08,
    log_level="WARNING",
)


def get_model():
    """Initialise the neural network model."""
    _, model_dir, _, _ = script_utils.make_dirs()
    model_path = f"{model_dir}/blobs_{SEED}.ckpt"
    torch.manual_seed(SEED)
    model = torch.nn.Sequential(
        torch.nn.Linear(6, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 2),
    )
    device = torch.device(NOMINAL_CONFIG.device)
    model = model.to(device)
    # check if a pre-trained model exists
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model = model.to(device)
        return model
    # save the model
    with open(model_path, "wb") as file:
        torch.save(model.state_dict(), file)
    return model


def get_dataset(cluster_pos: float, cluster_std: float):
    """Dataloaders for the blobs dataset. Adds polynomial features to the dataset."""
    # get blobs dataset
    stds = [cluster_std, cluster_std]
    centers = np.array([[cluster_pos, cluster_pos], [-cluster_pos, -cluster_pos]])
    x, y = sklearn.datasets.make_blobs(  # type: ignore
        centers=centers, cluster_std=stds, random_state=SEED, n_samples=BATCHSIZE * 2, n_features=2
    )
    x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x, y, test_size=0.2, random_state=SEED)
    # add quadratic and cubic features
    x_train = np.hstack((x_train, x_train**2, x_train**3))
    x_test = np.hstack((x_test, x_test**2, x_test**3))
    # convert to pytorch tensors
    train_dataset = torch.utils.data.TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train))
    test_dataset = torch.utils.data.TensorDataset(torch.from_numpy(x_test).float(), torch.from_numpy(y_test))
    return train_dataset, test_dataset


def run_with_config(model, config, dataset_train, dataset_test, results_path, privacy=True):
    """If results for this configuration are already computed, load them from disk. Otherwise, run the certified
    training using AGT, then save and return the results."""
    fname = f"{results_path}_{config.hash()}"
    if os.path.isfile(fname) and USE_CACHED:  # run exists, so return the previous results
        bounded_model = IntervalBoundedModel(model)
        bounded_model.load_params(fname)
    else:
        # check whether the given config should be either unlearning or privacy training
        assert not (config.k_unlearn and config.k_private)
        torch.manual_seed(SEED)
        dl_train = torch.utils.data.DataLoader(dataset_train, batch_size=BATCHSIZE, shuffle=False)
        dl_test = torch.utils.data.DataLoader(dataset_test, batch_size=500, shuffle=False)
        bounded_model = IntervalBoundedModel(model)
        if privacy:
            agt.privacy_certified_training(bounded_model, config, dl_train, dl_test)
        else:
            agt.unlearning_certified_training(bounded_model, config, dl_train, dl_test)
        bounded_model.save_params(fname)
    return bounded_model


def run_sweep(k_values, dataset_train, dataset_test, privacy=True):
    """
    For the config parameter with name sweep_variable, run certified training for sweep_variable set to each value
    in sweep_values.
    """
    results_dir, _, _, _ = script_utils.make_dirs()
    results_path = f"{results_dir}/blobs_{SEED}"
    model = get_model()
    config = copy.deepcopy(NOMINAL_CONFIG)
    results = {}
    sweep_variable = "k_private" if privacy else "k_unlearn"
    config.metadata = f"seed={SEED}, batchsize={BATCHSIZE}"
    for k in (pbar := tqdm.tqdm(k_values)):
        pbar.set_postfix_str(f"{sweep_variable} = {k}")
        config.__setattr__(sweep_variable, k)
        results[k] = run_with_config(model, config, dataset_train, dataset_test, results_path, privacy)

    bounded_model = list(results.values())[0]
    # this checks that all the seeding is done correctly for each config setting.
    for bm in results.values():
        assert all([torch.allclose(p1, p2) for p1, p2 in zip(bounded_model.param_n, bm.param_n)])
    return results
