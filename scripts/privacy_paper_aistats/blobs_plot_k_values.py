# %%
"""Run the sweeps for the blobs dataset and plot the resulting bounds for various values of k in parameter space."""
import torch
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.cm as mcm
import matplotlib.pyplot as plt

import blobs_train
import script_utils

# %%

# script parameters
CM = mcolors.ListedColormap(["#ffffff", "#DDC4DD", "#DCCFEC", "#A997DF", "#4F517D", "#1A3A3A"])
CM_NOMINAL = mcolors.ListedColormap(["#FF0000"])
CM_SCATTER = mcolors.ListedColormap(["#F45B69", "#3ABEFF"])
MARKERSIZE = 4
KS_PRIVACY = [25, 50, 75, 100]
KS_UNLEARN = [50, 100, 150, 200]

DATASET_TRAIN_CLOSE, DATASET_TEST_CLOSE = blobs_train.get_dataset(1, 0.75)
DATASET_TRAIN_FAR, DATASET_TEST_FAR = blobs_train.get_dataset(1.25, 0.35)
GRIDSIZE = 1000
GRIDLIM = 3.8

# %%
"""Run all the sweeps."""

results_close_privacy = blobs_train.run_sweep(KS_PRIVACY, DATASET_TRAIN_CLOSE, DATASET_TEST_CLOSE, True)
results_close_unlearning = blobs_train.run_sweep(KS_UNLEARN, DATASET_TRAIN_CLOSE, DATASET_TEST_CLOSE, False)
results_far_privacy = blobs_train.run_sweep(KS_PRIVACY, DATASET_TRAIN_FAR, DATASET_TEST_FAR, True)
results_far_unlearning = blobs_train.run_sweep(KS_UNLEARN, DATASET_TRAIN_FAR, DATASET_TEST_FAR, False)


# %%
"""Plot the results."""


def plot_sweep(results, test_dataset, ax):

    # get the whole test dataset
    x_test, y_test = test_dataset.tensors
    # define a grid of points to evaluate the model at
    x = torch.linspace(-GRIDLIM, GRIDLIM, GRIDSIZE)
    y = torch.linspace(-GRIDLIM, GRIDLIM, GRIDSIZE)
    X, Y = torch.meshgrid(x, y)
    # add polynomial features
    in_data = torch.stack(
        (
            X.flatten(),
            Y.flatten(),
            X.flatten() ** 2,
            Y.flatten() ** 2,
            X.flatten() ** 3,
            Y.flatten() ** 3,
        ),
        dim=1,
    )
    # compute the nominal model predictions
    nominal_model = list(results.values())[0]
    in_data = in_data.to(nominal_model.device).float()
    logits = nominal_model.forward(in_data)
    logits = logits.argmax(dim=1).reshape(GRIDSIZE, GRIDSIZE)
    worst_case_0 = torch.zeros_like(logits)
    worst_case_1 = torch.zeros_like(logits)
    logits = logits.detach().cpu().numpy()
    ax.contour(X, Y, logits, cmap=CM_NOMINAL, alpha=1.0, levels=[0.5])
    # for each result in the sweep, compute the worst-case predictions for the entire grid
    for bounded_model in results.values():
        logits_l, logits_u = bounded_model.bound_forward(in_data, in_data)
        worst_case_logits_0 = torch.stack([logits_l[:, 0], logits_u[:, 1]], dim=1)
        worst_case_logits_1 = torch.stack([logits_u[:, 0], logits_l[:, 1]], dim=1)
        worst_case_0 += worst_case_logits_0.argmax(dim=1).reshape(GRIDSIZE, GRIDSIZE)
        worst_case_1 += 1 - worst_case_logits_1.argmax(dim=1).reshape(GRIDSIZE, GRIDSIZE)

    # plot the worst-case predictions
    worst_case = torch.min(worst_case_0, worst_case_1).detach().cpu().numpy()
    boundaries = list(range(-1, len(results) + 1, 1))
    cont = ax.contourf(X, Y, worst_case, alpha=1.0, levels=boundaries, cmap=CM)
    tick_positions = [(boundaries[i] + boundaries[i + 1]) / 2 for i in range(len(boundaries) - 1)]
    ax.scatter(
        x_test[:, 0],
        x_test[:, 1],
        c=y_test,
        cmap=CM_SCATTER,
        edgecolors="#c0d1c9",
        linewidths=0.4,
        s=MARKERSIZE,
    )
    return cont, tick_positions, boundaries


# %%

subplots = (1, 2)
fig, axs = plt.subplots(*subplots, dpi=300, sharey=True, layout="constrained")
for ax in axs:
    ax.set_aspect("equal")
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_xlim(-GRIDLIM, GRIDLIM)
    ax.set_ylim(-GRIDLIM, GRIDLIM)

plot_sweep(results_far_unlearning, DATASET_TEST_FAR, axs[0])
cont, tick_pos, bounds = plot_sweep(results_close_unlearning, DATASET_TEST_CLOSE, axs[1])
decision_bound_line = mlines.Line2D([], [], color="red", label=r"$f^{\theta}$")
axs[0].legend(handles=[decision_bound_line], loc="lower left", handlelength=0.8)

cbar_ax = fig.add_axes((0.25, -0.07, 0.5, 0.03))  # [left, bottom, width, height]
norm = mcolors.Normalize(vmin=0, vmax=4)
cbar = fig.colorbar(
    mcm.ScalarMappable(cmap=mcolors.ListedColormap(["#DDC4DD", "#A997DF", "#4F517D", "#1A3A3A"][::-1]), norm=norm),
    cax=cbar_ax,
    orientation="horizontal",
    ticks=tick_pos[1:],
    boundaries=bounds[1:],
    label="No. Unlearning Requests ($k$)",
)
cbar.set_ticklabels([f"${r}$" for r in results_close_unlearning])  # Set custom tick labels
cbar.ax.tick_params(length=0)
cbar.ax.set_xlim(0, len(results_close_unlearning))

script_utils.apply_figure_size(fig, script_utils.set_size(0.5, subplots, shrink_height=2.2), dpi=300)
plt.savefig(".figures/blobs_unlearning.pdf", dpi=300)

# %%

subplots = (1, 2)
fig, axs = plt.subplots(*subplots, dpi=300, sharey=True, layout="constrained")

for ax in axs:
    ax.set_aspect("equal")
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_xlim(-GRIDLIM, GRIDLIM)
    ax.set_ylim(-GRIDLIM, GRIDLIM)

plot_sweep(results_far_privacy, DATASET_TEST_FAR, axs[0])
cont, tick_pos, bounds = plot_sweep(results_close_privacy, DATASET_TEST_CLOSE, axs[1])

cbar_ax = fig.add_axes((0.25, -0.07, 0.5, 0.03))  # [left, bottom, width, height]
norm = mcolors.Normalize(vmin=0, vmax=4)

cbar = fig.colorbar(
    mcm.ScalarMappable(cmap=mcolors.ListedColormap(["#DDC4DD", "#A997DF", "#4F517D", "#1A3A3A"][::-1]), norm=norm),
    cax=cbar_ax,
    orientation="horizontal",
    ticks=[0.5, 1.5, 2.5, 3.5],
    boundaries=[0, 1, 2, 3, 4],
    label="No. Privacy Data ($k$)",
)
cbar.set_ticklabels([f"${r}$" for r in results_close_privacy])  # Set custom tick labels
cbar.ax.tick_params(length=0)

red_line = mlines.Line2D([], [], color="red", label=r"$f^{\theta}$")
axs[0].legend(handles=[red_line], loc="lower left", handlelength=0.8)

script_utils.apply_figure_size(fig, script_utils.set_size(0.5, subplots, shrink_height=2.2), dpi=300)
plt.savefig(".figures/blobs_privacy.pdf", dpi=300)
