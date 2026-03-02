"""
Investigation into the dependence of our smooth sensitivity bounds on the separability of the data.
"""

# %%
import copy

import torch
import torch.utils.data
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.cm as mcm
import matplotlib.pyplot as plt

from sklearn_evaluation.tracker import SQLiteTracker

from src import training, tracking, configuration, datasets, metrics, plotting

import abstract_gradient_training as agt

TRACKER = SQLiteTracker("src/.results/blobs.db")
N_WORKERS = 1
K_PRIVACY = list(range(0, 20, 1)) + list(range(20, 100, 10)) + list(range(100, 200, 50))
EPSILON = 0.1

config = configuration.Config(
    hidden_lay=1,
    hidden_size=6,
    dropout=0.0,
    batchsize=3000,
    seed=0,
    learning_rate=0.1,
    lr_decay=0.0,
    lr_min=1e-5,
    n_epochs=100,
    l2_reg=0.0,
    l1_reg=0.0,
    device="cuda:0",
    loss="binary_cross_entropy",
    log_level="WARNING",
    k_poison=0,
    epsilon=0.0,
    k_private=50,
    clip_gamma=0.5,
    label_k_poison=0,
    label_epsilon=0.0,
    paired_poison=True,
    optimizer="SGD",
    n_iters=10,
    poisoning_type="cluster",
    poisoning_scale=10.0,
    poisoning_target_idx=0,
    dataset="blobs",
    cache_path="gen_study",
    n_features=2,
    n_classes=1,
    ttype="cert_privacy",
)


def get_average_smooth_sens(
    config: configuration.Config,
    dataset_train: torch.utils.data.TensorDataset,
    dataset_test: torch.utils.data.TensorDataset,
    epsilons: list[float],
) -> list[float]:
    """
    Run a training sweep over k_privacy values for the blobs dataset and get the average smooth sensitivity over the
    test set.
    """
    configs = []
    for k in K_PRIVACY:
        conf = copy.deepcopy(config)
        conf.k_private = k
        configs.append(conf)
    training.run_experiments_in_parallel(configs, dataset_train, dataset_test, num_workers=N_WORKERS)

    models = {}
    for k, conf in zip(K_PRIVACY, configs):
        experiment = tracking.get_experiment(dataset_train, conf, TRACKER)
        bounded_model = tracking.get_bounded_model_from_experiment(experiment)
        models[k] = bounded_model

    # compute the average smooth sensitivity
    test_batch = dataset_test.tensors[0]

    smooth_sens = []
    for epsilon in epsilons:
        beta = epsilon / 6
        smooth_sens.append(agt.privacy_utils.compute_smooth_sensitivity(beta, test_batch, models).mean().item())
    return smooth_sens


# %%
if __name__ == "__main__":
    epsilons = [10.0, 1.0, 0.1]
    separabilities = np.logspace(-2, 1, 5)
    results = []

    for separability in separabilities:
        blobs_train, blobs_test = datasets.get_blobs(3000, 5, 0, 300, cluster_std=0.75, cluster_pos=separability)
        results.append(get_average_smooth_sens(config, blobs_train, blobs_test, epsilons))
        print(separability, results[-1])

    fig, ax = plt.subplots()
    ax.plot(separabilities, results, marker="o", label=[f"SS ($\\epsilon = {eps})$" for eps in epsilons])
    ax.set_xlabel("Dataset Separability")
    ax.set_ylabel("Average Smooth Sensitivity")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(1, color="red", linestyle="--", label="GS")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plotting.apply_figure_size(fig, size=plotting.set_size(0.5))
    plt.savefig(f"{tracking.make_dirs()[-1]}/separability_vs_smooth_sensitivity.pdf", bbox_inches="tight")
