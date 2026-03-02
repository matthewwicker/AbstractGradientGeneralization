# %%
import os
import copy

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.utils.data
import torchvision
from sklearn.decomposition import PCA

from abstract_gradient_training import test_metrics
import abstract_gradient_training as agt

import script_utils
import pandas as pd

# %%
"""Get the MNIST dataset and perform PCA dimensionality reduction."""

num_components = 32  # Number of principal components to keep

transform = torchvision.transforms.Normalize((0.5,), (0.5,))
mnist_train = torchvision.datasets.MNIST(root="./data", train=True, transform=transform, download=True)
mnist_test = torchvision.datasets.MNIST(root="./data", train=False, transform=transform, download=True)

train_imgs = mnist_train.data
train_imgs = train_imgs.view(train_imgs.shape[0], -1).numpy() / 255.0
test_imgs = mnist_test.data
test_imgs = test_imgs.view(test_imgs.shape[0], -1).numpy() / 255.0

pca = PCA(n_components=num_components)
pca.fit_transform(train_imgs)
pc_train = pca.transform(train_imgs)
pc_test = pca.transform(test_imgs)

# %%
"""Set up the dataloaders, poisoning attack configuration, and model."""

torch.manual_seed(0)
# configure the training parameters
batchsize = 60000
train_dataset = torch.utils.data.TensorDataset(
    torch.tensor(pc_train, dtype=torch.float32), torch.tensor(mnist_train.targets, dtype=torch.long)
)
test_dataset = torch.utils.data.TensorDataset(
    torch.tensor(pc_test, dtype=torch.float32), torch.tensor(mnist_test.targets, dtype=torch.long)
)
# We'll shuffle first rather than inside the dataloaders to make it easier to seed runs.
idx = np.random.permutation(len(train_dataset))
train_dataset = torch.utils.data.TensorDataset(train_dataset.tensors[0][idx].double(), train_dataset.tensors[1][idx])
idx = np.random.permutation(len(test_dataset))
test_dataset = torch.utils.data.TensorDataset(test_dataset.tensors[0][idx].double(), test_dataset.tensors[1][idx])

dl_train = torch.utils.data.DataLoader(train_dataset, batch_size=batchsize, shuffle=False)
dl_test = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

# AGT poisoning attack configuration
nominal_config = agt.AGTConfig(
    fragsize=5000,
    learning_rate=5.0,
    lr_decay=1.0,
    lr_min=0.001,
    n_epochs=2,
    device="cuda:1",
    loss="cross_entropy",
    log_level="WARNING",
)

# linear classifier
model = (
    torch.nn.Sequential(
        torch.nn.Linear(num_components, 10),
    )
    .to(nominal_config.device)
    .double()
)

# %%
""" Helper functions to sweep over various configurations. """


def run_with_config(model, config):
    """If results for this configuration are already computed, load them from disk. Otherwise, run the certified
    training using AGT, then save and return the results."""
    results_dir, _, _, _ = script_utils.make_dirs()
    fname = f"{results_dir}/mnist_{config.hash()}"
    bounded_model = agt.bounded_models.IntervalBoundedModel(model, interval_matmul="exact")
    if os.path.isfile(fname):  # run exists, so return the previous results
        bounded_model.load_params(fname)
    else:
        # check whether the given config should be either unlearning or privacy training
        assert not (config.k_unlearn and config.k_private)
        agt.poison_certified_training(bounded_model, config, dl_train)
        bounded_model.save_params(fname)
    # get nominal accuracy (on the Drusen class) and percent certified (on the entire test set)
    accuracy = test_metrics.test_accuracy(bounded_model, *next(iter(dl_test)))
    return accuracy


# %%
""" Run the sweep for a range of clipping values and k_poisons for a label flipping attack."""

k_poisons = list(range(0, 500, 5))
clip_gammas = [np.inf, 0.2, 0.1]

results = {}
config = copy.deepcopy(nominal_config)

for gamma in clip_gammas:
    tmp_results = {}
    for k_poison in k_poisons:
        config.label_k_poison = k_poison
        config.clip_gamma = gamma
        tmp_results[k_poison] = run_with_config(model, config)
    results[gamma] = tmp_results

# %%

# data extracted from Rosenfeld et al. (2020), Figure 1
rosenfeld_data = pd.read_csv("rosenfeld.csv")
rosenfeld_k_poisons = rosenfeld_data["k_poison"].tolist()
rosenfeld_cert_accs = rosenfeld_data["accuracy"].tolist()

# data extracted from Levine et al. (2021), Figure 1
levine_data = pd.read_csv("levine.csv")
levine_k_poisons = levine_data["k_poison"].tolist()
levine_cert_accs = levine_data["accuracy"].tolist()

# %%

"""Plot the results"""

subplots = (1, 1)
fig, ax = plt.subplots(*subplots, layout="constrained")
_, _, _, fig_dir = script_utils.make_dirs()

colours = iter(script_utils.colours.values())

nom_acc_style = (0, (5, 10))
nom_acc_style = "dotted"

for gamma, r in results.items():
    nom_accs = [res[1] for res in r.values()]
    cert_accs = [res[0] for res in r.values()]
    k_poisons = list(r.keys())
    colour = next(colours)
    # ax.plot(k_poisons, nom_accs, linestyle=nom_acc_style, color=colour)
    ax.plot(k_poisons, cert_accs, label=rf"AGT $(\kappa={gamma if gamma != np.inf else '∞'})$", color=colour)

colour = next(colours)
ax.plot(rosenfeld_k_poisons, rosenfeld_cert_accs, label="RS $(q=0.05)$", linestyle="--", color=colour)
# ax.axhline(rosenfeld_cert_accs[0], linestyle=nom_acc_style, color=colour)

colour = next(colours)
ax.plot(levine_k_poisons, levine_cert_accs, label="DPA $(k=3000)$", linestyle="--", color=colour)
# ax.axhline(levine_cert_accs[0], linestyle=nom_acc_style, color=colour)

box = ax.get_position()
ax.set_position([box.x0, box.y0, box.width * 0.8, box.height])

ax.set_ylabel("Certified Accuracy", fontsize="small")
ax.set_xlabel("# Label Flips $(n)$", fontsize="small")
ax.set_xlim(0, 200)
ax.set_ylim(0, 1.0)
ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize="x-small")
# ax.legend(handlelength=1.2, loc="center right", bbox_to_anchor=(1.9, 0.5), borderaxespad=0)

script_utils.apply_figure_size(fig, script_utils.set_size(0.5, subplots, shrink_height=0.8), dpi=300)
plt.savefig(f"{fig_dir}/mnist_poisoning.pdf", dpi=300)
