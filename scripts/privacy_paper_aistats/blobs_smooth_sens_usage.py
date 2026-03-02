# %%

import torch
import numpy as np
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt

from abstract_gradient_training import privacy_utils, test_metrics

import blobs_train
import script_utils

# %%
# script parameters
ks_privacy = list(range(0, 200, 1))
dataset_train_far, dataset_test_far = blobs_train.get_dataset(1.25, 0.35)
_, _, _, fig_dir = script_utils.make_dirs()

# %%
"""Run all sweeps."""

# Run sweeps for close and far blobs datasets, for privacy and unlearning
results_far_privacy = blobs_train.run_sweep(ks_privacy, dataset_train_far, dataset_test_far, True)


# %%
"""Compute utilities when using smooth sensitivity for a reduced noise level."""

epsilons = torch.logspace(-2, 1, 40)
test_point, test_label = dataset_test_far.tensors
bounded_model = results_far_privacy[1]
cauchy_means = []
cauchy_stds = []
laplace_means = []
laplace_stds = []
noise_free_acc = test_metrics.test_accuracy(bounded_model, test_point, test_label)[1]
n_runs = 100

for epsilon in epsilons:
    noise_level = privacy_utils.get_calibrated_noise_level(
        test_point, results_far_privacy, float(epsilon), noise_type="cauchy"
    )
    private_accs_cauchy = []
    private_accs_laplace = []
    for _ in range(n_runs):
        private_accs_cauchy.append(
            privacy_utils.noisy_test_accuracy(
                bounded_model, test_point, test_label, noise_level=noise_level, noise_type="cauchy"
            )
        )
        private_accs_laplace.append(
            privacy_utils.noisy_test_accuracy(
                bounded_model, test_point, test_label, noise_level=1 / epsilon, noise_type="laplace"
            )
        )
    cauchy_means.append(np.mean(private_accs_cauchy))
    cauchy_stds.append(np.std(private_accs_cauchy))
    laplace_means.append(np.mean(private_accs_laplace))
    laplace_stds.append(np.std(private_accs_laplace))

print(laplace_means)
print(cauchy_means)

# %%
"""Add constant noise, and compute the local epsilons."""

delta = 10**-5

local_eps = []

for epsilon in epsilons:
    local_epsilons = privacy_utils.compute_local_epsilons(test_point, results_far_privacy, float(epsilon), delta)
    local_eps.append(local_epsilons.mean().item())

# %%
"""Plot the results."""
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
plt.savefig(f"{fig_dir}/blobs_ss_usage.pdf", dpi=300)
