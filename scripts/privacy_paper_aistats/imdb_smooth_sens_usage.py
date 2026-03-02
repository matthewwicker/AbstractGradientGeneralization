# %%
import tqdm
import torch
import matplotlib.ticker as mticker
import numpy as np
import matplotlib.pyplot as plt

from abstract_gradient_training import test_metrics
from abstract_gradient_training import privacy_utils

import script_utils
import imdb_train

# %%
"""Set up environment, model, data and config for training."""
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_, _, data_dir, fig_dir = script_utils.make_dirs()
k_private = list(range(0, 50, 1)) + list(range(50, 201, 10))
privacy_results = imdb_train.get_privacy_sweep(k_private)

# %%
"""Reduce noise added using the smooth sensitivity and epsilon-delta privacy for a range of epsilons"""

epsilons = torch.logspace(-2, 1, 40)
_, test_dataset = imdb_train.get_dataset()
test_point, test_label = test_dataset.tensors
test_point, test_label = test_point[:1000].to(device), test_label[:1000].to(device)
nominal_model = privacy_results[0]
cauchy_means = []
cauchy_stds = []
laplace_means = []
laplace_stds = []
noise_free_acc = test_metrics.test_accuracy(nominal_model, test_point, test_label)[1]

n_runs = 100

for epsilon in tqdm.tqdm(epsilons):
    noise_level = privacy_utils.get_calibrated_noise_level(
        test_point,
        privacy_results,
        epsilon=float(epsilon),
        delta=0,
        noise_type="cauchy",
    )
    private_accs_cauchy = []
    private_accs_laplace = []
    for _ in range(n_runs):
        private_accs_cauchy.append(
            privacy_utils.noisy_test_accuracy(
                nominal_model, test_point, test_label, noise_level=noise_level, noise_type="cauchy"
            )
        )
        private_accs_laplace.append(
            privacy_utils.noisy_test_accuracy(
                nominal_model,
                test_point,
                test_label,
                noise_level=1 / epsilon,
                noise_type="laplace",
            )
        )
    cauchy_means.append(np.mean(private_accs_cauchy))
    cauchy_stds.append(np.std(private_accs_cauchy))
    laplace_means.append(np.mean(private_accs_laplace))
    laplace_stds.append(np.std(private_accs_laplace))

# %%
"""Add constant noise, and compute the local epsilons."""

delta = 10**-5
local_eps = []

for epsilon in tqdm.tqdm(epsilons):
    epsilon = float(epsilon)
    local_epsilons = privacy_utils.compute_local_epsilons(test_point, privacy_results, epsilon, delta)
    local_eps.append(local_epsilons.mean().item())

# %%

subplots = (2, 1)
topcolor = script_utils.colours["blue"]
laplacecolor = script_utils.colours["red"]
cauchycolor = script_utils.colours["green"]
noise_free_color = script_utils.colours["grey"]

fig, axs = plt.subplots(*subplots, layout="tight", sharex=True, dpi=300)

axs[0].set_xscale("log")
axs[1].set_xlabel(r"$\epsilon$")
axs[0].plot(epsilons, np.array(local_eps), c=topcolor)
axs[1].set_ylabel("Accuracy")
axs[0].set_ylabel(r"${\bar{\epsilon}^S}$", va="center")

axs[1].axhline(noise_free_acc, c=noise_free_color, linestyle="--")
axs[1].plot(epsilons, cauchy_means, c=cauchycolor, label="SS")
axs[1].fill_between(
    epsilons,
    np.array(cauchy_means) - np.array(cauchy_stds),
    np.array(cauchy_means) + np.array(cauchy_stds),
    color=cauchycolor,
    alpha=0.3,
)
axs[1].plot(epsilons, laplace_means, c=laplacecolor, label="GS")
axs[1].fill_between(
    epsilons,
    np.array(laplace_means) - np.array(laplace_stds),
    np.array(laplace_means) + np.array(laplace_stds),
    color=laplacecolor,
    alpha=0.3,
)
axs[1].legend(loc="upper left", handlelength=0.8, framealpha=1.0, bbox_to_anchor=(0.0, 0.95))
axs[0].yaxis.set_major_formatter(mticker.FormatStrFormatter("%0.1f"))
axs[1].yaxis.set_major_formatter(mticker.FormatStrFormatter("%0.1f"))

script_utils.apply_figure_size(fig, script_utils.set_size(0.3, subplots, shrink_height=0.8), dpi=300)
plt.savefig(f"{fig_dir}/imdb_ss_usage.pdf", dpi=300)
