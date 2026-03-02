"""
Run model training using AGT on the GPT-2 embeddings of the IMDB dataset.
Run imdb_gpt2_encoding.py before this script to generate the dataset.
"""

import os
import copy

import tqdm
import torch
import torch.utils.data
from sklearn.model_selection import train_test_split

import abstract_gradient_training as agt
from abstract_gradient_training.bounded_models import IntervalBoundedModel
from abstract_gradient_training import AGTConfig
from abstract_gradient_training import test_metrics

import script_utils

# script parameters
USE_CACHED = True
SEED = 123
torch.manual_seed(SEED)
BATCHSIZE = 10000
HIDDEN_DIM = 100
EMBEDDING_DIM = 768
NOMINAL_CONFIG = AGTConfig(
    fragsize=5000,
    learning_rate=0.004,
    n_epochs=10,
    device="cuda:0",
    clip_gamma=0.1,
    loss="binary_cross_entropy",
)


def get_model():
    """Initialise the neural network model."""
    _, model_dir, _, _ = script_utils.make_dirs()
    model_path = f"{model_dir}/imdb_{SEED}.ckpt"
    torch.manual_seed(SEED)
    model = torch.nn.Sequential(
        torch.nn.Linear(EMBEDDING_DIM, HIDDEN_DIM),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_DIM, 1),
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


def get_dataset():
    """Dataloaders for the imdb dataset."""
    _, _, data_dir, _ = script_utils.make_dirs()
    X = torch.load(f"{data_dir}/GPT2_IMDB_X_test", weights_only=True)
    y = torch.load(f"{data_dir}/GPT2_IMDB_Y_test", weights_only=True)
    X_train = torch.load(f"{data_dir}/GPT2_IMDB_X_train", weights_only=True)[10000 - 1 :]
    y_train = torch.load(f"{data_dir}/GPT2_IMDB_Y_train", weights_only=True)[10000 - 1 :]
    X = torch.concatenate((X, X_train), axis=0)
    y = torch.concatenate((y, y_train), axis=0)
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42, shuffle=True)
    train_dataset = torch.utils.data.TensorDataset(x_train, y_train)
    test_dataset = torch.utils.data.TensorDataset(x_test, y_test)
    return train_dataset, test_dataset


def run_with_config(config, model, dataset_train, dataset_test, results_path, privacy=True):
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
        dl_train = torch.utils.data.DataLoader(dataset_train, batch_size=BATCHSIZE, shuffle=True)
        dl_test = torch.utils.data.DataLoader(dataset_test, batch_size=1001, shuffle=True)
        bounded_model = IntervalBoundedModel(model)
        if privacy:
            agt.privacy_certified_training(bounded_model, config, dl_train, dl_test)
        else:
            agt.unlearning_certified_training(bounded_model, config, dl_train, dl_test)
        bounded_model.save_params(fname)
    return bounded_model


def get_privacy_sweep(k_private_vals):
    """Perform a sweep of runs, for various values of k_private and return the results as a dict of k: BoundedModel."""
    results_dir, model_dir, _, _ = script_utils.make_dirs()
    model_path = f"{model_dir}/imdb_{SEED}.ckpt"
    results_path = f"{results_dir}/imdb_{SEED}"
    torch.manual_seed(SEED)
    dataset_train, dataset_test = get_dataset()
    model = get_model()
    privacy_results = {}  # the results dictionary will be indexed by results[k_private]

    config = copy.deepcopy(NOMINAL_CONFIG)
    config.metadata = f"model={model_path}, seed={SEED}, batchsize={BATCHSIZE}"
    # do one run with k_private = 0 logging everything
    config.log_level = "INFO"
    privacy_results[0] = run_with_config(config, model, dataset_train, dataset_test, results_path)
    config.log_level = "ERROR"

    print("Getting privacy sweep results...")
    for k_private in (pbar := tqdm.tqdm(k_private_vals)):
        pbar.set_postfix_str(f"{k_private = }")
        config.k_private = k_private
        privacy_results[k_private] = run_with_config(config, model, dataset_train, dataset_test, results_path)
    return privacy_results


def get_training_bounds(k, n_epochs=20, privacy=True):
    """Perform a training run with AGT and save the bounds at each iteration."""
    torch.manual_seed(SEED)
    results_dir, model_dir, _, _ = script_utils.make_dirs()
    model_path = f"{model_dir}/imdb_{SEED}.ckpt"
    results_path = f"{results_dir}/imdb_{SEED}_training"
    dataset_train, dataset_test = get_dataset()
    config = copy.deepcopy(NOMINAL_CONFIG)
    config.n_epochs = n_epochs
    config.log_level = "INFO"
    config.metadata = f"model={model_path}, seed={SEED}, batchsize={BATCHSIZE}"
    if privacy:
        config.k_private = k
    else:
        config.k_unlearn = k
    fname = f"{results_path}_{config.hash()}"
    if os.path.isfile(fname) and USE_CACHED:  # run exists, so return the previous results
        return torch.load(fname, weights_only=True)

    model = get_model()
    torch.manual_seed(SEED)
    dl_train = torch.utils.data.DataLoader(dataset_train, batch_size=BATCHSIZE, shuffle=True)
    dl_test = torch.utils.data.DataLoader(dataset_test, batch_size=1001, shuffle=True)
    test_point, test_labels = next(iter(dl_test))

    results = []

    def log(bounded_model):
        """Log the loss bounds at this iteration."""
        cert_preds = test_metrics.certified_predictions(bounded_model, test_point)
        nom_acc = test_metrics.test_accuracy(bounded_model, test_point, test_labels)[1]
        results.append((nom_acc, cert_preds))

    config.on_iter_end_callback = log

    bounded_model = IntervalBoundedModel(model)
    if privacy:
        config.k_private = k
        agt.privacy_certified_training(bounded_model, config, dl_train, dl_test)
    else:
        config.k_unlearn = k
        agt.unlearning_certified_training(bounded_model, config, dl_train, dl_test)

    torch.save(results, fname)

    return results
