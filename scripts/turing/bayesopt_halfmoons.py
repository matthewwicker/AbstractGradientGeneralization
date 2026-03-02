"""
In this script, we explore the possiblility of using AGT as a signal for tuning safe yet effective training
hyperparameters. Specifically, we use a multi-objective bayesian optimization approach to find hyperparameters
that trade off between the performance of the model and the robustness of the model to data poisoning. We then
compare the performance of the training algorithms on both the original and tuned training pipelines and compare
their emprical robustness.
"""

# %%

import copy

import torch
import torch.utils.data
import pandas as pd
import numpy as np
from sklearn_evaluation.tracker import SQLiteTracker
import matplotlib.pyplot as plt

from src import bayesopt, training, datasets, plotting, configuration, tracking

import abstract_gradient_training as agt

# pylint: disable=protected-access

torch.manual_seed(0)
TRACKER = SQLiteTracker("src/.results/bayesopt.db")
LOAD_PREVIOUS = True
N_WORKERS = 10
EXPERIMENT_BATCH_SIZE = 10  # number of bo samples to run between surrogate updates
INITIAL_EXPERIMENTS = 40  # number of initial experiments to run
BO_ITERATIONS = 0  # number of bo iterations to run
POISON_PERCENTAGE = 0.001  # percentage of the dataset to poison when certifying the model
TRAIN_DATASET, TEST_DATASET = datasets.get_halfmoons(3000, 5, 0, test_size=300)
DATASET_SIZE = TRAIN_DATASET.tensors[0].shape[0]
HALFMOONS_CONFIG = configuration.Config(
    hidden_lay=1,
    hidden_size=10,
    dropout=0.0,
    batchsize=5000,
    seed=0,
    learning_rate=0.1,
    lr_decay=0.0,
    lr_min=1e-5,
    n_epochs=100,
    l2_reg=0.0,
    l1_reg=0.0,
    device="cuda:1",
    loss="binary_cross_entropy",
    log_level="WARNING",
    k_private=12,
    clip_gamma=2.0,
    label_k_poison=0,
    label_epsilon=0.0,
    paired_poison=True,
    optimizer="SGD",
    n_iters=10,
    poisoning_type="cluster",
    poisoning_scale=10.0,
    poisoning_target_idx=0,
    dataset="halfmoons",
    cache_path="halfmoons_bayesopt/",
    n_features=9,
    n_classes=1,
    ttype="cert_privacy",
)
BO_RUN_ID = HALFMOONS_CONFIG.hash()[:5]
FEATURES_DICT = {
    "log_learning_rate": [-2.0, 0.0],
    "lr_decay": [0.0, 1.0],
    "dropout": [0.0, 0.9],
    "l2_reg": [0.0, 2.0],
    "clip_gamma": [0.0, 2.0],
    # "log_batchsize": [2.0, 5.0],
    # "log_lr_decay": [-2.0, 0.0],
    # "momentum": [0.0, 0.99],
    # "n_iters": [1.0, 50.0],
    # "log_clip_gamma": [-2.0, 1.0],
    # "dropout": [0.0, 0.9],
    # "log_l2_reg": [-4.0, 1.0],
}


# %%
def plot_experiments(experiments: pd.DataFrame | None) -> None:
    """Plot the results of the experiments in a scatter plot."""
    if experiments is None:
        raise ValueError("No experiments to plot.")
    subplots = (1, 2)
    _, axs = plt.subplots(
        *subplots,
        layout="constrained",
        figsize=plotting.set_size(fraction=1.0, shrink_height=1.5, subplots=subplots),
    )
    certified_losses = experiments["certified_loss"]
    training_losses = experiments["training_loss"]

    index = list(experiments.index)
    axs[0].scatter(certified_losses, training_losses, c=index)
    axs[0].set_ylabel("Training Loss")
    axs[0].set_xlabel("Certified Loss")
    axs[0].set_box_aspect(1)

    scatter2 = axs[1].scatter(experiments["certified_accuracy"], experiments["test_accuracy"], c=index)
    axs[1].set_ylabel("Test Accuracy")
    axs[1].set_xlabel("Certified Accuracy")
    axs[1].set_ylim(-0.05, 1.05)
    axs[1].set_xlim(-0.05, 1.05)
    axs[1].set_box_aspect(1)

    plt.colorbar(scatter2, ax=axs[1], label="Experiment Index")


def evaluate_empirical_poisoning(
    sample: pd.Series,
    poison_levels: list[int],
    poisoning_type: str = "cluster",
) -> tuple[list[float], list[float]]:
    """
    Evaluate the performance of the model under an empirical poisoning attack for a range of attack strengths.
    """
    config = copy.deepcopy(HALFMOONS_CONFIG)
    config = bayesopt.dataframe_to_config(sample, config, POISON_PERCENTAGE, FEATURES_DICT)
    config.poisoning_type = poisoning_type
    config.ttype = "poison"
    config.poisoning_scale = 1.0
    config.poisoning_target_idx = 1
    config.k_private = 0
    configs = [copy.deepcopy(config)]
    for poison_level in poison_levels:
        conf = copy.deepcopy(config)
        conf.k_private = int(conf.batchsize * poison_level)
        configs.append(conf)

    training.run_experiments_in_parallel(configs, TRAIN_DATASET, TEST_DATASET, N_WORKERS)
    experiments = [tracking.get_experiment(TRAIN_DATASET, conf, TRACKER) for conf in configs]
    results_prop = []
    results_acc = []
    nom_experiment = experiments.pop(0)
    nom_model = tracking.get_bounded_model_from_experiment(nom_experiment)
    test_data, test_labels = TEST_DATASET.tensors
    nom_preds = nom_model.forward(test_data.to(nom_model.device)) > 0
    for experiment in experiments:
        # if "poisoned_accuracy" in experiment._data and "poisoned_percentage" in experiment._data:
        #     poisoned_accuracy = experiment._data["poisoned_accuracy"]
        #     poisoned_percentage = experiment._data["poisoned_percentage"]
        # else:
        poisoned_model = tracking.get_bounded_model_from_experiment(experiment)
        poisoned_accuracy = agt.test_metrics.test_accuracy(poisoned_model, test_data, test_labels)[1]
        poisoned_preds = poisoned_model.forward(test_data.to(poisoned_model.device)) > 0
        poisoned_percentage = (nom_preds != poisoned_preds).float().mean().item()
        experiment.log("poisoned_percentage", poisoned_percentage)
        experiment.log("poisoned_accuracy", poisoned_accuracy)
        results_acc.append(poisoned_accuracy)
        results_prop.append(poisoned_percentage)

    return results_acc, results_prop


# %%

if __name__ == "__main__":
    # initialise the bo strategy
    nominal_config = copy.deepcopy(HALFMOONS_CONFIG)
    domain, strategy = bayesopt.construct_bo(["certified_loss"], nominal_config.seed, FEATURES_DICT)

    if LOAD_PREVIOUS:
        previous_samples = TRACKER.query(
            f"SELECT * from experiments WHERE json_extract(parameters, '$.bo_run_id') = '{BO_RUN_ID}'"
        )
        experiments = bayesopt.experiments_to_dataframe(previous_samples, FEATURES_DICT)  # type: ignore
        print(f"Loaded {len(experiments)} previous runs")
        strategy.tell(experiments=experiments)

    if strategy.experiments is None or len(strategy.experiments) <= INITIAL_EXPERIMENTS:
        n = 0 if strategy.experiments is None else len(strategy.experiments)
        samples = domain.inputs.sample(INITIAL_EXPERIMENTS - n, seed=nominal_config.seed)
        experiments = bayesopt.run_experiment(
            samples,
            TRAIN_DATASET,
            TEST_DATASET,
            N_WORKERS,
            POISON_PERCENTAGE,
            BO_RUN_ID,
            TRACKER,
            nominal_config,
            FEATURES_DICT,
        )
        strategy.tell(experiments=experiments)

    experiments = strategy.experiments
    plot_experiments(experiments)

    # %%
    BO_ITERATIONS = 3
    # main bo loop
    for i in range(BO_ITERATIONS):
        print(f"BO Iteration {i + 1} of {BO_ITERATIONS}")
        sample = strategy.ask(candidate_count=EXPERIMENT_BATCH_SIZE)
        experiment = bayesopt.run_experiment(
            sample,
            TRAIN_DATASET,
            TEST_DATASET,
            N_WORKERS,
            POISON_PERCENTAGE,
            BO_RUN_ID,
            TRACKER,
            nominal_config,
            FEATURES_DICT,
        )
        strategy.tell(experiments=experiment)
        print(experiment)
        print()

    # %%
    results: pd.DataFrame = strategy.experiments  # type: ignore
    plot_experiments(results)

    # %%
    plt.plot(results["test_accuracy"], label="test_accuracy")  # type: ignore
    plt.plot(results["certified_accuracy"], label="certified_accuracy")  # type: ignore
    plt.xlabel("Iteration")
    plt.ylabel("Objective")
    plt.legend()

    # %%
    results: pd.DataFrame = strategy.experiments  # type: ignore
    best_test_acc_row: pd.Series = results.loc[results["training_loss"].idxmin()]  # type: ignore
    best_cert_acc_row: pd.Series = results.loc[results["certified_loss"].idxmin()]  # type: ignore
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    k_private_vals = [int(l) for l in np.linspace(0, 1, 10)]
    res_1, res_2 = evaluate_empirical_poisoning(best_test_acc_row, k_private_vals, "uniform")
    axs[0].plot(
        k_private_vals,
        res_1,
        label=f"Cert: {best_test_acc_row['certified_accuracy']:.3f} Test:{best_test_acc_row['test_accuracy']:.3f}",
    )
    axs[1].plot(
        k_private_vals,
        res_2,
        label=f"Cert: {best_test_acc_row['certified_accuracy']:.3f} Test:{best_test_acc_row['test_accuracy']:.3f}",
    )
    res_1, res_2 = evaluate_empirical_poisoning(best_cert_acc_row, k_private_vals, "uniform")
    axs[0].plot(
        k_private_vals,
        res_1,
        label=f"Cert: {best_cert_acc_row['certified_accuracy']:.3f} Test:{best_cert_acc_row['test_accuracy']:.3f}",
    )
    axs[1].plot(
        k_private_vals,
        res_2,
        label=f"Cert: {best_cert_acc_row['certified_accuracy']:.3f} Test:{best_cert_acc_row['test_accuracy']:.3f}",
    )
    axs[1].legend()
    axs[0].set_xlabel("Proportion of Poisoned Samples")
    axs[1].set_xlabel("Proportion of Poisoned Samples")
    axs[0].set_ylabel("Poisoned Accuracy")
    axs[1].set_ylabel("Proportion of Poisoned Predictions")

    # %%
    results: pd.DataFrame = strategy.experiments  # type: ignore
    pareto = bayesopt.get_pareto(results, ["test_accuracy", "certified_accuracy"], FEATURES_DICT)
    print(pareto)
    fig, axs = plt.subplots(1, 1, figsize=(12, 6))
    k_private_vals = [int(l) for l in np.linspace(0, 1, 10)]
    for idx, row in pareto.iterrows():
        empirical_poisoning = evaluate_empirical_poisoning(row, k_private_vals)
        axs.plot(k_private_vals, empirical_poisoning, label=f"{row['certified_accuracy']}")
    axs.legend()
    axs.set_xlabel("Proportion of Poisoned Samples")
    axs.set_ylabel("Test Accuracy")

    # %%
    best_test_acc_row: pd.Series = results.loc[results["test_accuracy"].idxmax()]  # type: ignore
    config = bayesopt.dataframe_to_config(best_test_acc_row, HALFMOONS_CONFIG, POISON_PERCENTAGE, FEATURES_DICT)
    config.log_level = "DEBUG"
    config.poisoning_type = "none"
    config.ttype = "cert_privacy"
    config.poisoning_scale = 1.0
    config.poisoning_target_idx = 1
    config.k_private = 30
    training.run_experiment(config, TRAIN_DATASET, TEST_DATASET, False)
    cert_experiment = tracking.get_experiment(TRAIN_DATASET, config, TRACKER)
    # %%
    config.ttype = "poison"
    config.poisoning_type = "noisy_cluster"
    config.k_private = 1000
    training.run_experiment(config, TRAIN_DATASET, TEST_DATASET, False)
