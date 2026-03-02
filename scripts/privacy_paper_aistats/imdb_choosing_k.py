# %%
import math

import numpy as np
import matplotlib.pyplot as plt

from abstract_gradient_training import privacy_utils

import script_utils
import imdb_train

# %%
"""Set up environment, model, data and config for training."""

_, _, data_dir, fig_dir = script_utils.make_dirs()
k_private = list(range(0, 50, 1)) + list(range(50, 201, 10))
privacy_results = imdb_train.get_privacy_sweep(k_private)


# %%
def get_avg_sens(k_select, k_max_full):
    k_select = np.array(k_select)
    epsilon = 1.0
    delta = 10**-5
    beta = epsilon / (2 * math.log(2 / delta))
    k_counts, k_bins = np.histogram(k_max_full, bins=k_select + 1)
    return (np.exp(-2 * beta * (k_bins[:-1])) * k_counts).sum() / len(k_max_full)


def get_good_spacing(start, k_max_full):
    """Compute a good set of k values using a greedy heuristic algorithm."""
    k_select = start
    N = len(k_select) - 2
    cur = 1
    it = 0
    same_count = 0
    best = get_avg_sens(k_select, k_max_full)
    while True:
        new = get_avg_sens(k_select, k_max_full)
        if new == best:
            same_count += 1
            if same_count > 4 * N:
                break
        else:
            same_count = 0
        best = min(best, new)
        if k_select[cur] + 1 == k_select[cur + 1]:
            right = np.inf
        else:
            right = get_avg_sens([k if i != cur else k + 1 for i, k in enumerate(k_select)], k_max_full)
        if k_select[cur] - 1 == k_select[cur - 1]:
            left = np.inf
        else:
            left = get_avg_sens([k if i != cur else k - 1 for i, k in enumerate(k_select)], k_max_full)
        if left < right and left < best:
            k_select[cur] -= 1
        elif right < new:
            k_select[cur] += 1
        else:
            cur = cur % (N) + 1
        it += 1
    return k_select


_, test_dataset = imdb_train.get_dataset()
test_batch, test_labels = test_dataset.tensors
k_max_full = privacy_utils.compute_min_uncertified_k(test_batch, privacy_results).cpu().numpy()

start = np.linspace(1, 100, 10 + 2, dtype=int)
k_select = get_good_spacing(start, k_max_full)


# %%
res = []
for N in range(98):
    start = np.linspace(1, 100, N + 2, dtype=int)
    k_select = get_good_spacing(start, k_max_full)
    sens = get_avg_sens(k_select, k_max_full)
    res.append(sens)

# %%

subplots = (1, 1)
laplacecolor = script_utils.colours["red"]
cauchycolor = script_utils.colours["green"]
fig, axs = plt.subplots(*subplots, layout="constrained", sharex=True, dpi=300)
axs.plot(range(1, 99), res, color=cauchycolor, label="Avg. Smooth Sensitivity")
axs.axhline(1, color=laplacecolor, label="Global sensitivity", linestyle="--")
axs.set_ylabel("Test Set Sensitivity   ")
axs.set_xlim(0, 50)
axs.set_xlabel(r"Number of $k$ values, $|\mathcal{K}|$")
axs.legend(framealpha=1.0)
script_utils.apply_figure_size(fig, script_utils.set_size(0.45, subplots, shrink_height=0.8), dpi=300)
plt.savefig(f"{fig_dir}/num_k_values.pdf", dpi=300)
