"""
We want to investigate the effect of training hyperparameters on both the robustness of the model to data poisoning and
to our robustness bounds from AGT. Additionally, we want to investigate the correlation between the true robustness and
our robustness bounds.

We have several hyperparameters that we want to investigate:

    - Number of hidden layers
    - Width of hidden layers

    - Learning rate
    - Batchsize
    - Momentum

    - Robust pre-training
    - L1 regularization
    - L2 regularization
    - Dropout probability
    - Gradient clipping

    - Number of poisoned points
    - Poison epsilon
    - Number of poisoned labels
    - Label poison epsilon
"""

# %%
import copy

import tqdm
import torch
import torch.utils.data
import numpy as np
import matplotlib.pyplot as plt
from sklearn_evaluation.tracker import SQLiteTracker

from src import training, tracking, configuration, datasets, metrics, plotting, models

import abstract_gradient_training as agt

# pylint: disable=unnecessary-dunder-call, protected-access, too-many-branches

TRACKER = SQLiteTracker("src/.results/generalisation.db")
N_WORKERS = 30  # set to 1 to disable multi-processing
USE_CACHE = True  # set to False to re-run all experiments
XLABELS = {
    "dropout": "Dropout",
    "l1_reg": "L1 Regularization",
    "l2_reg": "L2 Regularization",
    "clip_gamma": "Gradient Clipping",
    "hidden_size": "Hidden Layer Width",
    "hidden_lay": "Number of Hidden Layers",
    "learning_rate": "Learning Rate",
    "lr_decay": "Learning Rate Decay",
    "batchsize": "Batchsize",
    "batchsize_%": "Batchsize (Fixed % Poison)",
    "momentum": "Momentum",
    "k_private": "Number of Poisoned Points",
    "k_poison": "Number of Poisoned Points (Features)",
    "epsilon": "Poisoning Strength ($\\epsilon$)",
    "label_k_poison": "Number of Poisoned Points (Labels)",
    "n_iters": "Number of Iterations",
}
DATASETLABELS = {
    "halfmoons": "Halfmoons",
    "uci_houselectric": "UCI Houseelectric",
    "octmnist": "OctMNIST",
    "mnist": "MNIST",
}
FIG_DIR = tracking.make_dirs()[-1]
HALFMOONS_CONFIG = configuration.Config(
    hidden_lay=1,
    hidden_size=32,
    dropout=0.0,
    batchsize=3000,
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
    k_private=50,
    clip_gamma=0.5,
    label_k_poison=0,
    label_epsilon=0.0,
    paired_poison=True,
    optimizer="SGD",
    n_iters=20,
    poisoning_type="cluster",
    poisoning_scale=10.0,
    poisoning_target_idx=0,
    dataset="halfmoons",
    cache_path="halfmoons_gen_study/",
    n_features=9,
    n_classes=1,
    ttype="cert_privacy",
)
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
    k_private=50,
    clip_gamma=0.5,
    paired_poison=True,
    optimizer="SGD",
    n_iters=30,
    poisoning_type="feature_collision",
    poisoning_scale=10.0,
    poisoning_target_idx=0,
    ttype="cert_privacy",
    cache_path="uci_gen_study/",
    n_features=11,
    n_classes=1,
    dataset="uci_houselectric",
)
OCTMNIST_CONFIG = configuration.Config(
    fragsize=1000,
    learning_rate=0.06,
    n_epochs=10,
    device="cuda:1",
    loss="binary_cross_entropy",
    log_level="WARNING",
    optimizer="SGD",
    k_private=50,
    hidden_lay=0,
    hidden_size=0,
    lr_decay=0.5,
    dropout=0.0,
    clip_gamma=0.9,
    batchsize=5000,
    seed=1,
    ttype="cert_privacy",
    cache_path="octmnist_gen_study/",
    n_iters=4,
    n_features=3200,
    n_classes=1,
    dataset="octmnist",
    poisoning_type="cluster",
    poisoning_scale=10.0,
    poisoning_target_idx=0,
)


def run_config_and_get_metrics(
    conf: configuration.Config,
    train_dataset: torch.utils.data.TensorDataset,
    test_dataset: torch.utils.data.TensorDataset,
) -> list[float]:
    """
    Perform the certified training run with the given config and return the required metrics.
    """
    # get the poisoned run
    ttype = conf.ttype
    conf.ttype = "poison"
    poisoned_run = tracking.get_experiment(train_dataset, conf, TRACKER)

    # check if the poisoned run has the required metrics
    if "agt_bound_width" in poisoned_run._data:
        agt_bound_width = poisoned_run["agt_bound_width"]
        nominal_loss = poisoned_run["nominal_loss"]
        poisoned_distance = poisoned_run["poisoned_model_distance"]
        return [agt_bound_width, nominal_loss, poisoned_distance]

    # do the certified run so that we can compare the bounds
    if "cert" not in ttype:
        raise ValueError("Expected ttype to be a certified type.")
    conf.ttype = ttype
    cert_run = tracking.get_experiment(train_dataset, conf, TRACKER)

    try:
        poisoned_model = tracking.get_bounded_model_from_experiment(poisoned_run)
    except RuntimeError as e:
        print(f"Nans in poisoned model for {conf.asdict()}")
        raise e
    bounded_model = tracking.get_bounded_model_from_experiment(cert_run)
    # metrics.validate_bounded_model(bounded_model, poisoned_model)
    # compute the metrics
    test_batch, test_labels = test_dataset.tensors
    agt_bound_width = metrics.get_agt_bound_width(bounded_model)
    poisoned_distance = metrics.get_poisoned_model_distance(bounded_model, poisoned_model)
    if conf.loss == "mse":
        certified_loss, nominal_loss = agt.test_metrics.test_mse(bounded_model, test_batch, test_labels)[:2]
        poisoned_loss = agt.test_metrics.test_mse(poisoned_model, test_batch, test_labels)[1]
    else:
        certified_loss, nominal_loss = agt.test_metrics.test_cross_entropy(bounded_model, test_batch, test_labels)[:2]
        poisoned_loss = agt.test_metrics.test_cross_entropy(poisoned_model, test_batch, test_labels)[1]

    # log them to the experiment
    poisoned_run.log_dict(
        {
            "agt_bound_width": agt_bound_width,
            "poisoned_loss": poisoned_loss,
            "nominal_loss": nominal_loss,
            "certified_loss": certified_loss,
            "poisoned_model_distance": poisoned_distance,
        }
    )
    return [agt_bound_width, nominal_loss, poisoned_distance]


def plot_certified_training_sweep(
    repeat_specification: dict[str, list],
    sweep_specification: dict[str, list],
    train_dataset: torch.utils.data.TensorDataset,
    test_dataset: torch.utils.data.TensorDataset,
    config: configuration.Config,
    n_cols: int = -1,
    legend: bool = False,
):
    """
    Plot the results of a certified training sweep.
    """

    # initialise arrays for the results
    n_repeats = sum(len(v) for v in repeat_specification.values())
    agt_bound_widths = [np.zeros((len(sweep_vals), n_repeats)) for sweep_vals in sweep_specification.values()]
    nominal_losses = [np.zeros((len(sweep_vals), n_repeats)) for sweep_vals in sweep_specification.values()]
    poisoned_model_distances = [np.zeros((len(sweep_vals), n_repeats)) for sweep_vals in sweep_specification.values()]

    # construct the configurations we need
    ttype = config.ttype
    configs_cert_runs = []
    configs_poisoned_runs = []
    pbar = tqdm.tqdm(sweep_specification.items(), desc="Constructing configurations", total=len(sweep_specification))
    for sweep_var, sweep_vals in pbar:
        for sval in sweep_vals:
            for repeat_var, repeat_vals in repeat_specification.items():
                conf = copy.deepcopy(config)
                for rval in repeat_vals:
                    # set up the config
                    conf.__setattr__(repeat_var, rval)
                    if sweep_var == "momentum":
                        conf.__setattr__("optimizer_kwargs", {"momentum": sval})
                    elif sweep_var == "batchsize_%":
                        conf.batchsize = sval
                        conf.k_private = int(0.01 * sval) if ttype == "cert_privacy" else 0
                        conf.k_poison = int(0.01 * sval) if ttype == "cert_poison" else 0
                    else:
                        conf.__setattr__(sweep_var, sval)
                    conf.ttype = "poison"
                    configs_poisoned_runs.append(copy.deepcopy(conf))
                    conf.ttype = ttype
                    configs_cert_runs.append(copy.deepcopy(conf))
                    assert not (conf.k_private and conf.k_poison), sweep_var

    # run them in parallel
    training.run_experiments_in_parallel(configs_poisoned_runs, train_dataset, test_dataset, N_WORKERS, USE_CACHE)
    training.run_experiments_in_parallel(configs_cert_runs, train_dataset, test_dataset, N_WORKERS, USE_CACHE)

    # get the metrics from the experiments
    config_iterator = iter(configs_cert_runs)
    pbar = tqdm.tqdm(sweep_specification.items(), desc="Getting metrics", total=len(sweep_specification))
    for i, (sweep_var, sweep_vals) in enumerate(pbar):
        for j, sval in enumerate(sweep_vals):
            rep_num = 0
            for repeat_var, repeat_vals in repeat_specification.items():
                for rval in repeat_vals:
                    conf = next(config_iterator)
                    # get the run and metrics for this configuration
                    agt_bound_width, nominal_loss, poisoned_distance = run_config_and_get_metrics(
                        conf, train_dataset, test_dataset
                    )
                    agt_bound_widths[i][j, rep_num] = agt_bound_width
                    nominal_losses[i][j, rep_num] = nominal_loss
                    poisoned_model_distances[i][j, rep_num] = poisoned_distance
                    rep_num += 1

    # initialise the plots
    n_cols = n_cols if n_cols > 0 else len(sweep_specification)
    subplots = int(np.ceil(len(sweep_specification) / n_cols)), n_cols
    if n_cols == 2:
        page_fraction = 0.5
    elif n_cols == 1:
        page_fraction = 0.25
    else:
        page_fraction = 1.0
    fig, axs = plt.subplots(
        *subplots,
        layout="constrained",
        sharey=True,
        figsize=plotting.set_size(fraction=page_fraction, subplots=subplots),
    )
    axs = axs if len(sweep_specification) == 1 else axs.flatten()

    # compute y-axis scaling
    agt_bound_width_max = max(np.max(agt_bound_widths[i]) for i in range(len(sweep_specification)))
    nominal_loss_max = max(np.max(nominal_losses[i]) for i in range(len(sweep_specification)))
    poisoned_model_distance_max = max(np.max(poisoned_model_distances[i]) for i in range(len(sweep_specification)))
    ymaxs = [agt_bound_width_max, nominal_loss_max, poisoned_model_distance_max]
    agt_bound_width_min = min(np.min(agt_bound_widths[i]) for i in range(len(sweep_specification)))
    nominal_loss_min = min(np.min(nominal_losses[i]) for i in range(len(sweep_specification)))
    poisoned_model_distance_min = min(np.min(poisoned_model_distances[i]) for i in range(len(sweep_specification)))
    ymins = [agt_bound_width_min, nominal_loss_min, poisoned_model_distance_min]

    # plot the results
    for i, (sweep_var, sweep_vals) in enumerate(sweep_specification.items()):
        ax = axs[i]
        if sweep_var in [
            "learning_rate",
            "batchsize",
            "batchsize_%",
            "n_iters",
            "k_private",
            "k_poison",
            "label_k_poison",
        ]:
            ax.set_xscale("log")
        ax.set_xlim(min(sweep_vals), max(sweep_vals))
        ax.set_xlabel(XLABELS[sweep_var])
        for k, res in enumerate([agt_bound_widths[i], nominal_losses[i], poisoned_model_distances[i]]):
            res = (res - ymins[k]) / (ymaxs[k] - ymins[k])
            ax.errorbar(
                sweep_vals,
                np.mean(res, axis=1),
                yerr=np.std(res, axis=1),
                color=f"C{k}",
                marker="x",
                linestyle="--" if k == 1 else "-",
            )
        if sweep_var == "n_iters" and config.dataset == "octmnist":
            print("Setting xticks")
            ax.set_xticklabels([], minor=True)
        # ax.set_ylim(0, 1)
        if legend:
            # Add a legend at the top center of the figure
            handles = [
                plt.Line2D([], [], color="C1", label="Test Loss (lower = better performance)", marker="x", linestyle="--"),  # type: ignore
                plt.Line2D([], [], color="C0", label="AGT Certified Robustness (lower = more robust)", marker="x"),  # type: ignore
                plt.Line2D([], [], color="C2", label="Empirical Robustness (lower = more robust)", marker="x"),  # type: ignore
            ]
            plt.figlegend(
                handles=handles,
                loc="upper center",
                ncol=1,
                frameon=True,
                fontsize=8,
                bbox_to_anchor=(0.5, 1.6),
            )
    fig.supylabel(DATASETLABELS[config.dataset], fontsize=10, va="center")
    plt.savefig(
        f"{FIG_DIR}/{config.dataset}_{'_'.join(sweep_specification.keys())}.pdf",
    )


# %%
if __name__ == "__main__":  # must have this for multiprocessing

    """Get Datasets."""

    base_model = models.get_octmnist_pretrained(1)
    fixed_conv_layers = base_model[0:5]
    model = base_model[5:]
    torch.manual_seed(0)
    octmnist_train, octmnist_test = datasets.get_octmnist(
        exclude_classes=[0, 1], balanced=True, encode=fixed_conv_layers
    )
    halfmoons_train, halfmoons_test = datasets.get_halfmoons(3000, 5, 0, test_size=300)
    uci_train, uci_test = datasets.get_uci_houseelectric()

    # %%
    """Learning hyperparameters plots."""
    repeat_specification = {
        "seed": [1, 2, 3],
    }
    N_runs = 9
    # %%
    """Halfmoons (Unbounded Attacks). """
    conf = copy.deepcopy(HALFMOONS_CONFIG)
    conf.n_iters = 50
    conf.learning_rate = 0.1
    conf.batchsize = 1000
    conf.lr_decay = 0.0
    sweep_specification = {
        "learning_rate": list(np.logspace(-3, -1, N_runs)),
        "lr_decay": list(np.linspace(0.0, 1.0, N_runs)),
        "batchsize": [int(l) for l in list(np.logspace(3, 4, N_runs))],
        "n_iters": [int(l) for l in list(np.logspace(0.1, 1.7, N_runs))],
    }
    N_WORKERS = 1
    plot_certified_training_sweep(
        repeat_specification, sweep_specification, halfmoons_train, halfmoons_test, conf, 4, True
    )
    # %%
    """UCI HouseElectric (Unbounded Attacks). """
    conf = copy.deepcopy(UCI_CONFIG)
    conf.batchsize = 1000
    conf.learning_rate = 0.01
    conf.lr_decay = 0.0
    conf.n_iters = 100
    sweep_specification = {
        "learning_rate": list(np.logspace(-4, -2, N_runs)),
        "lr_decay": list(np.linspace(0.0, 1.0, N_runs)),
        "batchsize": [int(l) for l in list(np.logspace(3, 4, N_runs))],
        "n_iters": [int(l) for l in list(np.logspace(0.5, 2, N_runs))],
    }
    N_WORKERS = 1
    plot_certified_training_sweep(repeat_specification, sweep_specification, uci_train, uci_test, conf, 4)
    # %%

    """Octmnist (Unbounded Attacks). """
    conf = copy.deepcopy(OCTMNIST_CONFIG)
    conf.learning_rate = 0.1
    conf.n_iters = 10
    conf.batchsize = 1000
    conf.lr_decay = 0.0
    sweep_specification = {
        "learning_rate": list(np.logspace(-3, -1, N_runs)),
        "lr_decay": list(np.linspace(0.0, 1.0, N_runs)),
        "batchsize": [int(l) for l in list(np.logspace(3, 4, N_runs))],
        "n_iters": [int(l) for l in list(np.logspace(0, 1, N_runs))],
    }
    N_WORKERS = 1
    plot_certified_training_sweep(repeat_specification, sweep_specification, octmnist_train, octmnist_test, conf, 4)

    # %%
    """Model architecture plots."""
    repeat_specification = {
        "seed": [1, 2, 3],
    }
    N_runs = 9
    """Halfmoons (Unbounded Attacks). """
    conf = copy.deepcopy(HALFMOONS_CONFIG)
    sweep_specification = {
        "hidden_size": [int(l) for l in list(np.linspace(10, 300, N_runs))],
        "hidden_lay": [0, 1, 2],
    }
    N_WORKERS = 1
    plot_certified_training_sweep(
        repeat_specification, sweep_specification, halfmoons_train, halfmoons_test, conf, 2, True
    )
    """UCI HouseElectric (Unbounded Attacks). """
    conf = copy.deepcopy(UCI_CONFIG)
    sweep_specification = {
        "hidden_size": [int(l) for l in list(np.linspace(10, 300, N_runs))],
        "hidden_lay": [1, 2, 3],
    }
    N_WORKERS = 1
    plot_certified_training_sweep(repeat_specification, sweep_specification, uci_train, uci_test, conf, 2)

    # %%
    """Regularisation plots."""
    repeat_specification = {
        "seed": [1, 2, 3, 4, 5],
    }
    N_runs = 9
    # %%
    """Halfmoons (Unbounded Attacks). """
    conf = copy.deepcopy(HALFMOONS_CONFIG)
    sweep_specification = {
        "dropout": list(np.linspace(0.0, 0.9, N_runs)),
        "l1_reg": list(np.linspace(0.0, 1.0, N_runs)),
        "l2_reg": list(np.linspace(0.0, 2.0, N_runs)),
        "clip_gamma": list(np.linspace(0.0, 1.0, N_runs)),
    }
    N_WORKERS = 1
    plot_certified_training_sweep(
        repeat_specification, sweep_specification, halfmoons_train, halfmoons_test, conf, 4, True
    )
    # %%
    """UCI HouseElectric (Unbounded Attacks). """
    conf = copy.deepcopy(UCI_CONFIG)
    sweep_specification = {
        "dropout": list(np.linspace(0.0, 1.0, N_runs)),
        "l1_reg": list(np.linspace(0.0, 1.0, N_runs)),
        "l2_reg": list(np.linspace(0.0, 4.0, N_runs)),
        "clip_gamma": list(np.linspace(0.0, 1.0, N_runs)),
    }
    N_WORKERS = 1
    plot_certified_training_sweep(repeat_specification, sweep_specification, uci_train, uci_test, conf, 4)
    # %%
    """Octmnist (Unbounded Attacks). """
    conf = copy.deepcopy(OCTMNIST_CONFIG)
    sweep_specification = {
        "dropout": list(np.linspace(0.0, 1.0, N_runs)),
        "l1_reg": list(np.linspace(0.0, 1.0, N_runs)),
        "l2_reg": list(np.linspace(0.0, 4.0, N_runs)),
        "clip_gamma": list(np.linspace(0.0, 1.0, N_runs)),
    }
    N_WORKERS = 1
    plot_certified_training_sweep(repeat_specification, sweep_specification, octmnist_train, octmnist_test, conf, 4)
