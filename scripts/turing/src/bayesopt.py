"""Hyperparameter optimization using Bayesian optimization."""

import copy

import yaml
import torch
import torch.utils.data
import pandas as pd
import numpy as np
from sklearn_evaluation.tracker import SQLiteTracker

from bofire.data_models.features.api import ContinuousInput, ContinuousOutput, AnyInput, AnyOutput
from bofire.data_models.objectives.api import MinimizeObjective, MaximizeObjective
from bofire.data_models.domain.api import Domain
from bofire.data_models.acquisition_functions.api import qLogEI
from bofire.data_models.strategies.api import SoboStrategy, QparegoStrategy
from bofire.utils.multiobjective import get_pareto_front
import bofire.strategies.api as strategies

from src import training, metrics, configuration, tracking

import abstract_gradient_training as agt

# pylint: disable=unnecessary-dunder-call


def bo_input_features(feature_dict: dict[str, list[float]]) -> list[AnyInput]:
    """
    Define the input features to optimize using BO.
    """
    # let's define the training hyperparameters we want to tune, and their ranges
    inputs = []
    for feature, range_ in feature_dict.items():
        inputs.append(ContinuousInput(key=feature, bounds=range_))
    return inputs


def bo_output_features() -> dict[str, AnyOutput]:
    """
    Define the output features to optimize using BO.
    """
    outputs = {}
    outputs["training_loss"] = ContinuousOutput(key="training_loss", objective=MinimizeObjective())
    outputs["certified_loss"] = ContinuousOutput(key="certified_loss", objective=MinimizeObjective())
    outputs["test_accuracy"] = ContinuousOutput(key="test_accuracy", objective=MaximizeObjective())
    outputs["certified_accuracy"] = ContinuousOutput(key="certified_accuracy", objective=MaximizeObjective())
    outputs["agt_bound_width"] = ContinuousOutput(key="agt_bound_width", objective=MinimizeObjective())
    outputs["bo_run_id"] = ContinuousOutput(key="bo_run_id", objective=MinimizeObjective())
    return outputs


def get_pareto(samples: pd.DataFrame, objectives: list[str], feature_dict: dict[str, list[float]]) -> pd.DataFrame:
    """
    Get the pareto front of the multi-objective optimization.
    """
    for objective in objectives:
        samples[f"valid_{objective}"] = 1
    inputs = bo_input_features(feature_dict)
    outputs = bo_output_features()
    domain = Domain.from_lists(inputs=inputs, outputs=list(outputs.values()), constraints=[])
    return get_pareto_front(domain, samples, objectives)


def construct_bo(
    objectives_idx: list[str], seed: int, feature_dict: dict[str, list[float]]
) -> tuple[Domain, strategies.Strategy]:
    """Construct a bo strategy."""
    # define the domain
    inputs = bo_input_features(feature_dict)
    outputs = bo_output_features()
    objectives = [outputs[idx] for idx in objectives_idx]
    domain = Domain.from_lists(inputs=inputs, outputs=objectives, constraints=[])

    # define the strategy
    if len(objectives_idx) == 1:
        strategy_data_model = SoboStrategy(domain=domain, seed=seed, acquisition_function=qLogEI())
    else:
        strategy_data_model = QparegoStrategy(domain=domain, seed=seed, acquisition_function=qLogEI())
    strategy = strategies.map(strategy_data_model)
    return domain, strategy


def dataframe_to_config(
    df: pd.Series, nom_config: configuration.Config, poison_percentage: float, FEATURE_DICT: dict[str, list[float]]
) -> configuration.Config:
    """Convert the sample dataframe row to an AGT run configuration."""
    conf = copy.deepcopy(nom_config)

    for feature in FEATURE_DICT:
        if "log_" in feature:
            val = 10 ** df[feature]
            if isinstance(conf.__getattribute__(feature[4:]), int):  # type: ignore
                val = int(val)
            conf.__setattr__(feature[4:], val)  # type: ignore
        else:
            # if the feature is not log, we can just set it directly
            conf.__setattr__(feature, df[feature])  # type: ignore
    conf.k_private = int(conf.batchsize * poison_percentage)

    return conf


def experiments_to_dataframe(experiments: pd.DataFrame, feature_dict: dict[str, list[float]]) -> pd.DataFrame:
    """
    Convert the experiments from the tracker to a dataframe.
    """
    keys = [
        "training_loss",
        "certified_loss",
        "test_accuracy",
        "certified_accuracy",
        "agt_bound_width",
    ]
    df = pd.DataFrame(columns=keys)
    loader = yaml.SafeLoader
    for _, row in experiments.iterrows():
        # get the parameters from the experiment
        parameters = row["parameters"]
        parameters = yaml.load(parameters, Loader=loader)

        row_vals = {}
        for key in keys:
            row_vals[key] = parameters.get(key, None)
        for feature, _ in feature_dict.items():
            if "log_" in feature:
                row_vals[feature] = np.log10(parameters[feature[4:]])
            else:
                row_vals[feature] = parameters.get(feature, None)

        df = pd.concat([df, pd.DataFrame([row_vals])], ignore_index=True)

    return df


def run_experiment(
    samples: pd.DataFrame,
    dataset_train: torch.utils.data.TensorDataset,
    dataset_test: torch.utils.data.TensorDataset,
    n_workers: int,
    poison_percentage: float,
    bo_run_id: str,
    tracker: SQLiteTracker,
    nominal_config: configuration.Config,
    feature_dict: dict[str, list[float]],
) -> pd.DataFrame:
    """
    Implement the objective function for the hyperparameter optimization.
    """
    if len(samples) >= 5:
        configs = []
        for _, row in samples.iterrows():
            conf = dataframe_to_config(row, nominal_config, poison_percentage, feature_dict)
            configs.append(conf)
        training.run_experiments_in_parallel(configs, dataset_train, dataset_test, n_workers)
    test_data, test_labels = dataset_test.tensors
    for index, row in samples.iterrows():
        # set up config for the experiment
        conf = dataframe_to_config(row, nominal_config, poison_percentage, feature_dict)

        # perform the training runs
        experiment = tracking.get_experiment(dataset_train, conf, tracker)
        if "training_loss" in experiment._data:
            agt_bound_width = experiment._data["agt_bound_width"]
            training_loss = experiment._data["training_loss"]
            certified_loss = experiment._data["certified_loss"]
            test_accuracy = experiment._data["test_accuracy"]
            certified_accuracy = experiment._data["certified_accuracy"]
        else:
            training.run_experiment(conf, dataset_train, dataset_test)
            bounded_model = tracking.get_bounded_model_from_experiment(experiment)
            # evaluate the training run with some test metrics
            agt_bound_width = metrics.get_agt_bound_width(bounded_model)
            if "cross_entropy" in conf.loss:
                certified_loss, training_loss, _ = agt.test_metrics.test_cross_entropy(
                    bounded_model, test_data, test_labels
                )
                certified_accuracy, test_accuracy, _ = agt.test_metrics.test_accuracy(
                    bounded_model, test_data, test_labels
                )
            else:
                certified_loss, training_loss, _ = agt.test_metrics.test_mse(bounded_model, test_data, test_labels)
                certified_accuracy, test_accuracy = certified_loss, training_loss  # dummy values
        certified_loss = np.minimum(certified_loss, 2.0)
        # log the results
        samples.at[index, "training_loss"] = training_loss
        samples.at[index, "certified_loss"] = certified_loss
        samples.at[index, "test_accuracy"] = test_accuracy
        samples.at[index, "certified_accuracy"] = certified_accuracy
        samples.at[index, "agt_bound_width"] = agt_bound_width
        experiment.log_dict(
            {
                "agt_bound_width": agt_bound_width,
                "test_accuracy": test_accuracy,
                "certified_accuracy": certified_accuracy,
                "training_loss": training_loss,
                "certified_loss": certified_loss,
                "bo_run_id": bo_run_id,
            }
        )

    return samples
