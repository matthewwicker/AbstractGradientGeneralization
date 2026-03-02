# %%
import matplotlib.colors as mcolors
import matplotlib.cm as mcm
import matplotlib.pyplot as plt

import script_utils
import imdb_train

# %%

k_private = [10, 25, 50, 100]
privacy_results = {}

for k in k_private:
    privacy_results[k] = imdb_train.get_training_bounds(k, privacy=True)

# %%
nom_acc_privacy = [x[0] for x in list(privacy_results.values())[0]]
epochs = list(range(len(nom_acc_privacy)))
_, _, _, fig_dir = script_utils.make_dirs()

subplots = (1, 1)

fig, axs = plt.subplots(*subplots, layout="tight", dpi=300)

ax = axs
# plot privacy results
colours = script_utils.sequential_colours[-len(k_private) - 1 : -1]
ax.fill_between(epochs, [1] * len(nom_acc_privacy), color="#ffffff")
for i, (k, v) in enumerate(privacy_results.items()):
    ax.fill_between(epochs, [x[1].cpu().numpy() for x in v], color=colours[i])

ax.plot(epochs, nom_acc_privacy, color=script_utils.colours["red"], label="Nominal accuracy")
ax.set_xlabel("Training Iteration")
ax.set_ylabel("Proportion w/ Guarantees    \n(+ Accuracy)")
ax.legend(loc="lower left", framealpha=1.0, handlelength=1.0, frameon=True)
ax.set_xticks(range(0, 51, 10))
ax.set_xlim(0, 50)
ax.set_ylim(0, 1)

cbar = plt.colorbar(
    mcm.ScalarMappable(norm=mcolors.Normalize(0, 1), cmap=mcolors.ListedColormap(colours[::-1])),
    ax=ax,
    orientation="vertical",
)
cbar.set_ticks([1 / (2 * len(k_private)) + i / len(k_private) for i in range(len(k_private))])
cbar.set_ticklabels([f"$k={k}$" for k in k_private][::-1])

script_utils.apply_figure_size(fig, script_utils.set_size(0.45, subplots, shrink_height=0.95), dpi=300)
plt.savefig(f"{fig_dir}/gpt2_privacy.pdf", dpi=300)


# %%

k_unlearns = [20, 50, 100, 200]
unlearning_results = {}

for k in k_unlearns:
    unlearning_results[k] = imdb_train.get_training_bounds(k, privacy=False)

# %%
nom_acc_unlearn = [x[0] for x in list(unlearning_results.values())[0]]
epochs = list(range(len(nom_acc_unlearn)))
_, _, _, fig_dir = script_utils.make_dirs()

subplots = (1, 1)

fig, axs = plt.subplots(*subplots, layout="tight", dpi=300)

ax = axs
# plot unlearn results
colours = script_utils.sequential_colours[-len(k_unlearns) - 1 : -1]
ax.fill_between(epochs, [1] * len(nom_acc_unlearn), color="#ffffff")
for i, (k, v) in enumerate(unlearning_results.items()):
    ax.fill_between(epochs, [x[1].cpu().numpy() for x in v], color=colours[i])

ax.plot(epochs, nom_acc_unlearn, color=script_utils.colours["red"], label="Nominal accuracy")
ax.set_xlabel("Training Iteration")
ax.set_ylabel("Proportion w/ Guarantees    \n(+ Accuracy)")
ax.legend(loc="lower left", framealpha=1.0, handlelength=1.0, frameon=True)
ax.set_xticks(range(0, 51, 10))
ax.set_xlim(0, 50)
ax.set_ylim(0, 1)

cbar = plt.colorbar(
    mcm.ScalarMappable(norm=mcolors.Normalize(0, 1), cmap=mcolors.ListedColormap(colours[::-1])),
    ax=ax,
    orientation="vertical",
)
cbar.set_ticks([1 / (2 * len(k_unlearns)) + i / len(k_unlearns) for i in range(len(k_unlearns))])
cbar.set_ticklabels([f"$k={k}$" for k in k_unlearns][::-1])

script_utils.apply_figure_size(fig, script_utils.set_size(0.45, subplots, shrink_height=0.95), dpi=300)
plt.savefig(f"{fig_dir}/gpt2_unlearning.pdf", dpi=300)
