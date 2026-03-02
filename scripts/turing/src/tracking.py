"""
Utilities for tracking runs using sklearn_evaluation.tracker.SQLiteTracker.
"""

import copy
import os
import logging
import hashlib

import torch
import torch.utils.data
import sklearn_evaluation.tracker
from sklearn_evaluation.tracker import SQLiteTracker

import abstract_gradient_training as agt

from . import models
from . import configuration


LOGGER = logging.getLogger(__name__)


def dataset_hash(dataset: torch.utils.data.TensorDataset) -> str:
    """
    Roughly hash the dataset to a string.
    """
    features, labels = dataset.tensors
    str_repr = f"{features}_{labels}"
    return hashlib.md5(str_repr.encode()).hexdigest()


def hash_model(
    model: torch.nn.Sequential | agt.bounded_models.BoundedModel,
) -> str:
    """
    Roughly hash the model to a string.
    """
    params = model.parameters() if isinstance(model, torch.nn.Sequential) else model.param_n
    str_repr = f"{model}_{[str(p.detach().cpu().numpy()) for p in params]}"
    return hashlib.md5(str_repr.encode()).hexdigest()


def make_dirs():
    """Make the required directories"""
    dirname = os.path.dirname(__file__)
    dirs = [".results", ".models", ".data", ".figures"]
    dirs = [os.path.join(dirname, d) for d in dirs]
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)
    return dirs


def get_bounded_model_from_experiment(
    experiment: sklearn_evaluation.tracker.Experiment,
) -> agt.bounded_models.BoundedModel:
    """Get the bounded model from the experiment."""
    fname = f"{make_dirs()[1]}/{experiment['cache_path']}_{experiment.uuid}"
    model = models.get_model_from_config(experiment)
    bounded_model = agt.bounded_models.IntervalBoundedModel(model)
    try:
        bounded_model.load_params(fname)
    except FileNotFoundError as e:
        LOGGER.error("Model not found: %s", fname)
        raise e
    bounded_model.to(experiment["device"])  # type: ignore
    return bounded_model


def get_uuid(dataset: torch.utils.data.TensorDataset, config: configuration.Config) -> str:
    """Get the unique identifier for the experiment."""
    dataset_hash_ = dataset_hash(dataset)[0:7]
    config_hash_ = config.hash()[0:7]
    return f"{dataset_hash_}_{config_hash_}"


def get_experiment(
    dataset: torch.utils.data.TensorDataset,
    config: configuration.Config,
    tracker: SQLiteTracker,
) -> sklearn_evaluation.tracker.Experiment:
    """
    Start an experiment and return the unique identifier.
    """
    config = copy.deepcopy(config)
    if config.ttype != "poison":
        # to avoid re-runing certified training for the same configs, reset the poisoning params
        config.poisoning_scale = 10.0
        config.poisoning_type = "feature_collision"
        config.poisoning_target_idx = 0

    dataset_hash_ = dataset_hash(dataset)[0:7]
    config_hash_ = config.hash()[0:7]
    uuid = f"{dataset_hash_}_{config_hash_}"
    experiment_params = {"dataset_hash": dataset_hash_, "config_hash": config_hash_}
    experiment_params.update(config.asdict())
    try:
        experiment = tracker.get(uuid)
        LOGGER.debug("Experiment %s already exists.", uuid)
    except ValueError:
        LOGGER.debug("Starting experiment %s", uuid)
        tracker.insert(uuid, experiment_params)
        experiment = tracker.get(uuid)

    tracker.upsert(uuid, experiment_params)
    experiment.log("device", config.device)
    experiment._data["device"] = config.device
    return experiment
