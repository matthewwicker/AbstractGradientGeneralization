"""
Utilities for training models and ensemebles using vanilla pytorch or abstract gradient training
while hashing results from previous runs.
"""

# %%

import copy
import os
import logging
import random
from collections.abc import Callable

import tqdm
import torch
import torch.utils.data
from multiprocess import Pool, set_start_method  # type: ignore

import abstract_gradient_training as agt

from . import attacks
from . import tracking
from . import configuration
from . import models


LOGGER = logging.getLogger(__name__)


def get_early_stopping_callback(n_iters: int) -> Callable:
    """Get an early stopping callback that returns true once more than n_iters iterations have passed."""
    iters = 0

    def early_stopping(bm: agt.bounded_models.BoundedModel) -> bool:
        """Early stopping callback."""
        nonlocal iters
        iters += 1
        if iters > n_iters:
            return True
        return False

    return early_stopping


def apply_poisoning_callback(config: configuration.Config, test_dataset: torch.utils.data.TensorDataset) -> None:
    """Get the appropriate poisoning callback."""
    test_data, test_labels = test_dataset.tensors
    # set up poisoning callback
    if config.poisoning_type == "uniform":
        config.batch_perturbation_callback = attacks.get_uniform_poisoning_callback(config, config.poisoning_scale)
    elif config.poisoning_type == "cluster":
        config.batch_perturbation_callback = attacks.get_cluster_poisoning_callback(
            test_data, test_labels, config, config.poisoning_scale
        )
    elif config.poisoning_type == "feature_collision":
        config.batch_perturbation_callback = attacks.get_feature_collision_poisoning_callback(
            test_data, test_labels, config.poisoning_target_idx, config, config.poisoning_scale
        )
    elif config.poisoning_type == "dataset_cluster":
        config.dataset_perturbation_callback = attacks.get_dataset_cluster_poisoning_callback(
            test_data, test_labels, config, config.poisoning_scale
        )
    elif config.poisoning_type == "noisy_cluster":
        config.batch_perturbation_callback = attacks.get_noisy_cluster_poisoning_callback(
            test_data, test_labels, config, config.poisoning_scale
        )
    elif config.poisoning_type == "none":
        config.batch_perturbation_callback = config.batch_perturbation_callback
    else:
        raise ValueError("Unknown poisoning type.")


def run_experiment(
    config: configuration.Config,
    dataset_train: torch.utils.data.TensorDataset,
    dataset_test: torch.utils.data.TensorDataset,
    use_cache: bool = True,
) -> None:
    """
    Run an experiment with the given configuration and dataset using abstract gradient training.
    """
    config = copy.deepcopy(config)
    if config.ttype != "poison":
        # to avoid re-runing certified training for the same configs, reset the poisoning params
        config.poisoning_scale = 10.0
        config.poisoning_type = "feature_collision"
        config.poisoning_target_idx = 0

    uuid = tracking.get_uuid(dataset_train, config)
    fname = f"{tracking.make_dirs()[1]}/{config.cache_path}_{uuid}"

    if os.path.isfile(fname) and use_cache and config.cache_path:  # we've already run this experiment
        return

    # otherwise, run the certified training and save the mdoel
    torch.manual_seed(config.seed)
    model = models.get_model_from_config(config)
    bounded_model = agt.bounded_models.IntervalBoundedModel(model)

    dataloader = torch.utils.data.DataLoader(dataset_train, batch_size=config.batchsize, shuffle=True)
    if config.log_level == "DEBUG":
        dataloader_test = torch.utils.data.DataLoader(dataset_test, batch_size=config.batchsize, shuffle=False)
    else:
        dataloader_test = None

    config.early_stopping_callback = get_early_stopping_callback(config.n_iters)
    if config.ttype == "poison":
        apply_poisoning_callback(config, dataset_test)
        agt.uncertified_training(bounded_model, config, dataloader, dataloader_test)
    elif config.ttype == "cert_privacy":
        agt.privacy_certified_training(bounded_model, config, dataloader, dataloader_test)
    elif config.ttype == "cert_poison":
        agt.poison_certified_training(bounded_model, config, dataloader, dataloader_test)
    elif config.ttype == "cert_unlearn":
        agt.unlearning_certified_training(bounded_model, config, dataloader, dataloader_test)
    else:
        raise ValueError(f"Unknown training type {config.ttype}")

    if config.cache_path:
        bounded_model.save_params(fname)


def run_experiments_in_parallel(
    configs: list[configuration.Config],
    train_dataset: torch.utils.data.TensorDataset,
    test_dataset: torch.utils.data.TensorDataset,
    num_workers: int = 4,
    use_cache: bool = True,
) -> None:
    """
    Run multiple training runs in parallel using a multiprocessing Pool.
    """
    num_tasks = len(configs)
    quiet = num_tasks < 10  # no need for a progress bar
    num_workers = min(num_workers, num_tasks)
    set_start_method("spawn", force=True)

    if isinstance(train_dataset, list) and len(train_dataset) != len(configs):
        raise ValueError("Number of training datasets doesn't match number of configurations")

    if num_workers == 1 or num_tasks == 1:
        for config in tqdm.tqdm(configs, desc="Running experiments", disable=quiet):
            run_experiment(config, train_dataset, test_dataset, use_cache)
        return

    pbar = tqdm.tqdm(total=len(configs), desc=f"Running experiments in parallel (N={num_workers})", disable=quiet)

    def experiment_wrapper(config):
        return run_experiment(config, train_dataset, test_dataset, use_cache)  # type: ignore

    def update(*args):
        pbar.update(1)

    def error_callback(*args):
        raise ValueError("Error in experiment: ", args)

    configs = copy.copy(configs)
    random.shuffle(configs)

    with Pool(num_workers) as pool:
        for config in configs:
            pool.apply_async(experiment_wrapper, (config,), callback=update, error_callback=error_callback)
        pool.close()
        pool.join()
    pbar.close()
