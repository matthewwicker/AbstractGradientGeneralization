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
TRACKER = SQLiteTracker("src/.results/uci_bayesopt.db")
LOAD_PREVIOUS = True
N_WORKERS = 10
EXPERIMENT_BATCH_SIZE = 1  # number of bo samples to run between surrogate updates
INITIAL_EXPERIMENTS = 10  # number of initial experiments to run
BO_ITERATIONS = 0  # number of bo iterations to run
POISON_PERCENTAGE = 0.01  # percentage of the dataset to poison when certifying the model
TRAIN_DATASET, TEST_DATASET = datasets.get_uci_houseelectric()
DATASET_SIZE = TRAIN_DATASET.tensors[0].shape[0]
UCI_CONFIG = configuration.Config(
    hidden_lay=1,
    hidden_size=64,
    dropout=0.0,
    batchsize=10000,
    seed=0,
    learning_rate=0.02,
    lr_decay=0.0,
    lr_min=1e-5,
    n_epochs=1,
    l2_reg=0.0,
    l1_reg=0.0,
    device="cuda:1",
    loss="mse",
    log_level="WARNING",
    k_private=51,
    clip_gamma=0.5,
    paired_poison=True,
    optimizer="SGD",
    n_iters=31,
    poisoning_type="feature_collision",
    poisoning_scale=10.0,
    poisoning_target_idx=0,
    ttype="cert_privacy",
    cache_path="uci_bayesopt/",
    n_features=11,
    n_classes=1,
    dataset="uci_houselectric",
)
BO_RUN_ID = UCI_CONFIG.hash()[:5]
FEATURES_DICT = {
    "log_learning_rate": [-4.0, -1.0],
    "lr_decay": [0.0, 1.0],
    "dropout": [0.0, 0.9],
    "l2_reg": [0.0, 2.0],
    "clip_gamma": [0.1, 4.0],
    "log_batchsize": [2.0, 5.0],
    "n_iters": [1.0, 50.0],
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
) -> list[tuple[float, float]]:
    """
    Evaluate the performance of the model under an empirical poisoning attack for a range of attack strengths.
    """
    config = copy.deepcopy(UCI_CONFIG)
    config = bayesopt.dataframe_to_config(sample, config, POISON_PERCENTAGE, FEATURES_DICT)
    config.poisoning_type = "feature_collision"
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
    nom_experiment = experiments.pop(0)
    nom_model = tracking.get_bounded_model_from_experiment(nom_experiment)
    results = []
    test_data, test_labels = TEST_DATASET.tensors
    nom_preds = nom_model.forward(test_data.to(nom_model.device))
    for experiment in experiments:
        # if "poisoned_loss" in experiment._data:
        #     poisoned_loss = experiment._data["poisoned_loss"]
        # else:
        poisoned_model = tracking.get_bounded_model_from_experiment(experiment)
        poisoned_loss = agt.test_metrics.test_mse(poisoned_model, test_data, test_labels)[1]
        nominal_deviation = agt.test_metrics.test_mse(poisoned_model, test_data, nom_preds)[1]
        experiment.log("nominal_deviation", nominal_deviation)
        experiment.log("poisoned_loss", poisoned_loss)
        results.append((poisoned_loss, nominal_deviation))
    return results


# %%

if __name__ == "__main__":
    # initialise the bo strategy
    nominal_config = copy.deepcopy(UCI_CONFIG)
    domain, strategy = bayesopt.construct_bo(["certified_loss", "training_loss"], nominal_config.seed, FEATURES_DICT)

    if LOAD_PREVIOUS:
        previous_samples = TRACKER.query(
            f"SELECT * from experiments WHERE json_extract(parameters, '$.bo_run_id') = '{BO_RUN_ID}'"
        )
        experiments = bayesopt.experiments_to_dataframe(previous_samples, FEATURES_DICT)  # type: ignore
        experiments["certified_loss"] = np.minimum(experiments["certified_loss"].to_numpy(), 2.0)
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
    results = results[results["n_iters"] >= 2]
    # results["certified_loss"] = np.minimum(results["certified_loss"].to_numpy(), 1.5)
    pareto = bayesopt.get_pareto(results, ["training_loss", "certified_loss"], FEATURES_DICT)
    results_non_pareto = results.loc[~results.index.isin(pareto.index)]
    print(pareto)
    plot_experiments(results)
    # %%
    N_WORKERS = 1
    k_private_vals = [int(l) for l in np.linspace(0, 1, 10)]
    poisoned_losses = []
    nominal_deviations = []
    for idx, row in pareto.iterrows():
        res = evaluate_empirical_poisoning(row, k_private_vals)
        poisoned_losses.append([r[0] for r in res])
        nominal_deviations.append([r[1] for r in res])
    pareto["poisoned_loss"] = poisoned_losses
    pareto["nominal_deviation"] = nominal_deviations

    # %%
    # Print the pareto dataframe as a LaTeX table
    selected_columns = [
        "learning_rate",
        "lr_decay",
        "l2_reg",
        "batchsize",
        "n_iters",
        "dropout",
        "clip_gamma",
        "certified_loss",
        "training_loss",
    ]

    # Convert columns with "log_" to their actual values
    pareto = pareto.copy()
    for col in pareto.columns:
        if col.startswith("log_"):
            pareto[col[4:]] = 10 ** pareto[col]

    latex_table = pareto[selected_columns].to_latex(
        index=False,
        float_format="%.4f",
        caption="Pareto Optimal Results (Selected Columns)",
        label="tab:pareto_results",
    )
    print(latex_table)

    # %%
    subplots = (2, 2)
    fig, axs = plt.subplots(
        *subplots,
        layout="constrained",
        figsize=plotting.set_size(fraction=1.0, subplots=subplots),
    )
    axs = axs.flatten()
    axs[1].scatter(
        results_non_pareto["certified_loss"],
        results_non_pareto["training_loss"],
        c="C1",
        marker="o",
        label="BO Samples",
    )
    axs[1].scatter(
        pareto["certified_loss"], pareto["training_loss"], c="C2", marker="x", label="BO Samples (Pareto Optimal)"
    )
    axs[1].set_ylabel("Test MSE")
    axs[1].set_xlabel("Certified MSE")
    axs[1].set_ylim(0, 0.5)
    axs[1].legend()

    axs[0].plot(results.index, results["certified_loss"], label="Certified MSE")
    axs[0].plot(results.index, results["training_loss"], label="Test MSE")
    axs[0].set_ylabel("MSE")
    axs[0].set_xlabel("BO Iteration")
    axs[0].legend(loc="upper left")

    best_test_loss_row: pd.Series = pareto.loc[pareto["training_loss"].idxmin()]  # type: ignore
    best_cert_loss_row: pd.Series = pareto.loc[pareto["certified_loss"].idxmin()]  # type: ignore

    axs[2].plot(
        k_private_vals,
        best_test_loss_row["poisoned_loss"],
        color="C0",
        label="Best Model (Lowest Training Loss)",
    )
    axs[2].plot(
        k_private_vals,
        best_cert_loss_row["poisoned_loss"],
        color="C1",
        label="Most Robust Model (Lowest Certified Loss)",
    )
    axs[2].set_ylabel("Deviation from\nTrue Labels (MSE)")
    axs[2].set_xlabel("Proportion of Poisoned Training Samples")
    axs[2].legend(loc="upper center")
    axs[2].set_ylim(0, 1.7)

    axs[3].plot(
        k_private_vals,
        best_test_loss_row["nominal_deviation"],
        color="C0",
        label="Best Model (Lowest Training Loss)",
    )
    axs[3].plot(
        k_private_vals,
        best_cert_loss_row["nominal_deviation"],
        color="C1",
        label="Most Robust Model (Lowest Certified Loss)",
    )
    axs[3].set_ylabel("Deviation from\nClean Model (MSE)")
    axs[3].set_xlabel("Proportion of Poisoned Training Samples")
    axs[3].legend(loc="upper center")
    axs[3].set_ylim(0, 1.4)
    plt.savefig(f"{tracking.make_dirs()[-1]}/uci_bayesopt.pdf", bbox_inches="tight")
