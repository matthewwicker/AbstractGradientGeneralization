# %%
import math
import matplotlib.pyplot as plt

from abstract_gradient_training import test_metrics
from abstract_gradient_training.bounded_models import IntervalBoundedModel
from labellines import labelLines

import octmnist_train
import script_utils

# %%

"""Get the privacy results from the OCTMNIST training script."""

model = octmnist_train.get_pretrained_model()
_, _, _, fig_dir = script_utils.make_dirs()

k_privacy_vals = list(range(0, 201, 10))
k_unlearning_vals = list(range(0, 2001, 100))
clip_gammas = [0.1, 0.5, 1.0, 2.0, 4.0]

unlearning_results = {}
privacy_results = {}
for gamma in clip_gammas:
    unlearning_results[gamma] = octmnist_train.get_unlearning_sweep(k_unlearning_vals, gamma=gamma)
    privacy_results[gamma] = octmnist_train.get_privacy_sweep(k_privacy_vals, gamma=gamma)

# compute nominal and percent certified accuracy for each privacy and unlearning result
_, dataset_test_all = octmnist_train.get_dataset()
test_point, test_label = dataset_test_all.tensors
_, dataset_test_drusen = octmnist_train.get_dataset(exclude_classes=[0, 1, 3])
test_point_drusen, test_label_drusen = dataset_test_drusen.tensors

for gamma, results in unlearning_results.items():
    for k, bounded_model in results.items():
        nom_acc = test_metrics.test_accuracy(bounded_model, test_point_drusen, test_label_drusen)[1]
        cert_percent = test_metrics.certified_predictions(bounded_model, test_point)
        results[k] = (nom_acc, float(cert_percent))
for gamma, results in privacy_results.items():
    for k, bounded_model in results.items():
        nom_acc = test_metrics.test_accuracy(bounded_model, test_point_drusen, test_label_drusen)[1]
        cert_percent = test_metrics.certified_predictions(bounded_model, test_point)
        results[k] = (nom_acc, float(cert_percent))

pretrain_acc = test_metrics.test_accuracy(IntervalBoundedModel(model), test_point_drusen, test_label_drusen)[1]

# %%
"""Plot the unlearning results."""

subplots = (2, 1)
shrink_height = 0.8
colours = script_utils.sequential_colours[1:6]
colours.reverse()
pretrain_color = script_utils.colours["red"]

fig, axs = plt.subplots(*subplots, layout="tight", dpi=300)

for ax in axs:
    ax.set_ylim(0, 1.05)

for i, (gamma, result) in enumerate(unlearning_results.items()):
    k_vals = list(result.keys())
    certified_percentages = [r[1] for r in result.values()]
    label = rf"$\gamma = {gamma}$" if gamma != math.inf else r"$\gamma = \infty$"
    axs[0].plot(k_vals, certified_percentages, color=colours[i], label=label)

axs[0].set_xlabel("No. Unlearning Requests ($k$)")
axs[0].set_ylabel("Proportion\nw/ Guarantees")
axs[0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
axs[0].set_xlim(0, max(k_unlearning_vals))

labelLines(
    axs[0].get_lines(),
    align=False,
    drop_label=True,
    color="black",
    outline_color="white",
    outline_width=5,
    fontsize="small",
)

# plot the nominal accuracies on the second axis as a bar chart
bar_values = []
gamma_values = [str(g) if g != math.inf else "∞" for g in unlearning_results.keys()]
for gamma, result in unlearning_results.items():
    nominal_accs = [r[0] for r in result.values()]
    bar_values.append(nominal_accs[0])
bars = axs[1].bar(gamma_values[::-1], bar_values[::-1], color=list(reversed(colours)), width=0.75)
axs[1].axhline(pretrain_acc, label="Pre-trained\naccuracy", color=pretrain_color, linestyle="--")
axs[1].set_ylabel("Prediction\nAccuracy")
axs[1].legend(loc="lower right", frameon=True, framealpha=1.0)
axs[1].set_xlabel(r"Clipping Level ($\gamma$)")

# Add height labels to each bar
for bar in bars:
    height = bar.get_height()
    axs[1].text(bar.get_x() + bar.get_width() / 2, height, f"{height:.2f}", fontsize="small", ha="center", va="bottom")
script_utils.apply_figure_size(fig, script_utils.set_size(0.45, subplots, shrink_height=shrink_height), dpi=300)
plt.savefig(f"{fig_dir}/oct_mnist_unlearning.pdf", dpi=300)

# %%

subplots = (2, 1)

fig, axs = plt.subplots(*subplots, layout="tight", dpi=300)

for ax in axs:
    ax.set_ylim(0, 1.05)


for i, (gamma, result) in enumerate(privacy_results.items()):
    k_vals = list(result.keys())
    certified_percentages = [r[1] for r in result.values()]
    label = rf"$\gamma = {gamma}$" if gamma != math.inf else r"$\gamma = \infty$"
    axs[0].plot(k_vals, certified_percentages, color=colours[i], label=label)

axs[0].set_xlabel("No. Privacy Data ($k$)")
axs[0].set_ylabel("Proportion\nw/ Guarantees")
axs[0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
axs[0].set_xlim(0, max(k_privacy_vals))

labelLines(
    axs[0].get_lines(),
    align=False,
    xvals=[35 * (5 - i) - 5 for i in range(5)],
    drop_label=True,
    color="black",
    outline_color="white",
    outline_width=5,
    fontsize="small",
)

# plot the nominal accuracies on the second axis as a bar chart
bar_values = []
gamma_values = [str(g) if g != math.inf else "∞" for g in privacy_results.keys()]
for gamma, result in privacy_results.items():
    nominal_accs = [r[0] for r in result.values()]
    bar_values.append(nominal_accs[0])
bars = axs[1].bar(gamma_values[::-1], bar_values[::-1], color=list(reversed(colours)), width=0.6)
axs[1].axhline(pretrain_acc, label="Pre-trained\naccuracy", color=pretrain_color, linestyle="--")
axs[1].set_ylabel("Prediction\nAccuracy")
axs[1].legend(loc="lower right", frameon=True, framealpha=1.0)
axs[1].set_xlabel(r"Clipping Level ($\gamma$)")

# Add height labels to each bar
for bar in bars:
    height = bar.get_height()
    axs[1].text(bar.get_x() + bar.get_width() / 2, height, f"{height:.2f}", fontsize="small", ha="center", va="bottom")

script_utils.apply_figure_size(fig, script_utils.set_size(0.45, subplots, shrink_height=shrink_height), dpi=300)
plt.savefig(f"{fig_dir}/oct_mnist_privacy.pdf", dpi=300)
