# %%
import matplotlib.pyplot as plt

from abstract_gradient_training import test_metrics
from abstract_gradient_training import privacy_utils

import octmnist_train
import script_utils

"""Get the privacy results from the OCTMNIST training script."""

privacy_results = octmnist_train.get_privacy_sweep()  # dict of k_private: BoundedModel
_, _, _, fig_dir = script_utils.make_dirs()

# %%
"""Compute the local epsilons when adding noise calibrated to the global sensitivity."""

_, dataset_test_all = octmnist_train.get_dataset()
test_point, test_label = dataset_test_all.tensors
bounded_model = privacy_results[1]
delta = 10**-5
epsilons = 0.5, 1.0, 10.0, 20.0, 40.0
local_eps = {}
private_accs = {}

noise_free_acc = test_metrics.test_accuracy(bounded_model, test_point, test_label)[1]
for epsilon in epsilons:
    local_eps[epsilon] = privacy_utils.compute_local_epsilons(test_point, privacy_results, epsilon, delta)
    private_accs[epsilon] = privacy_utils.noisy_test_accuracy(
        bounded_model, test_point, test_label, noise_level=1 / epsilon, noise_type="laplace"
    )
    print(
        f"Private: global {epsilon = }, private eps = {local_eps[epsilon].mean():.2f}, acc = {private_accs[epsilon]:.2f}"
    )

print(f"Noise-free: acc = {noise_free_acc}")

# %%
"""Plot the results."""

subplots = (1, 3)

fig, axs = plt.subplots(*subplots, sharey=True, layout="tight", dpi=300)
barcolor = script_utils.colours["blue"]
globalcolor = script_utils.colours["red"]
avgcolor = script_utils.colours["green"]

for i, epsilon in enumerate(epsilons[: len(axs)]):
    axs[i].hist(local_eps[epsilon].cpu().numpy(), bins=30, color=barcolor, rwidth=0.8)
    axs[i].axvline(
        local_eps[epsilon].clamp(max=epsilon).cpu().numpy().mean(),
        color=avgcolor,
        linestyle="--",
        label=r"$\bar{\epsilon}^S$",
    )
    axs[i].axvline(epsilon, c=globalcolor, linestyle="--", label=r"$\epsilon$")
    axs[i].set_xlim(0)
    axs[i].set_xlabel(r"$\epsilon^S$")

axs[0].set_yscale("log")
axs[0].set_ylabel("Count")
axs[-1].legend(loc="upper right", framealpha=1.0, ncols=2, handlelength=1.0, bbox_to_anchor=(0.95, 1.0))
script_utils.apply_figure_size(fig, script_utils.set_size(1.0, subplots), dpi=300)
plt.savefig(f"{fig_dir}/oct_mnist_local_epsilons.pdf", dpi=300)
