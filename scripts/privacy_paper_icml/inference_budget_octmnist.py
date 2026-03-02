"""Plot accuracy vs inference budget for the octmnist dataset."""

# %%
import torch
import copy
import pickle

import numpy as np
import matplotlib.pyplot as plt

import dp_mechanisms_ensembles
import dp_mechanisms
import dp_composition
import script_utils
import training_utils
import datasets
import models

import abstract_gradient_training as agt

# %%

config = training_utils.Config(
    fragsize=1000,
    learning_rate=0.06,
    n_epochs=4,
    device="cuda:1",
    loss="binary_cross_entropy",
    log_level="WARNING",
    optimizer="SGDM",
    optimizer_kwargs={"momentum": 0.95, "nesterov": True},
    lr_decay=0.5,
    clip_gamma=0.9,
    lr_min=0.001,
    batchsize=20000,  # max possible batchsize
    seed=1,
    k_private=10,
)

base_model = models.get_octmnist_pretrained(config.seed, device=config.device)
fixed_conv_layers = base_model[0:5]
model = base_model[5:]
print(model)

dataset_train, dataset_test = datasets.get_octmnist(
    exclude_classes=[0, 1], balanced=True, encode=fixed_conv_layers
)  # a mix of drusen (2) and normal (3)

dataset_train_public, dataset_test_public = datasets.get_octmnist(exclude_classes=[2], encode=fixed_conv_layers)
dataset_train_drusen, dataset_test_drusen = datasets.get_octmnist(exclude_classes=[0, 1, 3], encode=fixed_conv_layers)
dataset_train_normal, _ = datasets.get_octmnist(exclude_classes=[0, 1, 2], encode=fixed_conv_layers)
_, dataset_test_all = datasets.get_octmnist(encode=fixed_conv_layers)
ks_privacy = list(range(0, 50, 1)) + list(range(50, 201, 5))
ks_privacy = list(range(0, 10, 1)) + list(range(10, 50, 5)) + list(range(50, 201, 10))
cache_path = f"octmnist_{config.hash()}_{training_utils.hash_model(base_model)}_3"
_get_model = lambda seed: model

# %%

agt_ensemble = training_utils.train_ensemble_agt(25, ks_privacy, _get_model, config, dataset_train, cache_path)
gs_ensemble = [a[0] for a in agt_ensemble]
agt_single_model = training_utils.sweep_k_values_with_agt(ks_privacy, model, config, dataset_train, cache_path)
gs_single_model = agt_single_model[0]

# %%

epsilon_t = 10.0
delta_t = 10**-5
n_repeats = 10
test_point, test_label = dataset_test_drusen.tensors

dp_sgd_config = copy.deepcopy(config)
dp_sgd_config.batchsize = 1000
dp_sgd_model, dp_sgd_epsilon, dp_sgd_delta = training_utils.train_dp_sgd_baseline(
    model, epsilon_t, delta_t, dp_sgd_config, dataset_train, cache_path=cache_path
)
dp_sgd_model = dp_sgd_model.cpu()
print("DP-SGD epsilon:", dp_sgd_epsilon, "DP-SGD delta:", dp_sgd_delta)

preds = (dp_sgd_model(test_point.cpu()) > 0).squeeze()
dp_sgd_acc = (preds == test_label.squeeze()).float().mean().item()
print("DP-SGD accuracy:", dp_sgd_acc)


# %%


def get_accs(inference_budget):
    # first find the privacy budget per query
    epsilon, delta = dp_composition.inverse_composition(
        epsilon_t=epsilon_t, inference_budget=inference_budget, delta_t=delta_t, delta_prime=delta_t
    )
    print(inference_budget, epsilon, delta)

    # point, labels = test_point[:inference_budget], test_label[:inference_budget]
    point, labels = test_point, test_label

    global_accs_ensemble = dp_mechanisms_ensembles.predict_global_sens(
        gs_ensemble, point, labels, epsilon, n_repeats=n_repeats
    )
    smooth_accs_ensemble = dp_mechanisms_ensembles.predict_smooth_sens_cauchy(
        agt_ensemble, point, labels, epsilon, n_repeats=n_repeats
    )
    global_sens_single = dp_mechanisms.predict_global_sens(gs_single_model, point, labels, epsilon, n_repeats=n_repeats)
    smooth_sens_single = dp_mechanisms.predict_smooth_sens_cauchy(
        agt_single_model, point, labels, epsilon, n_repeats=n_repeats
    )
    return global_accs_ensemble, smooth_accs_ensemble, global_sens_single, smooth_sens_single


inference_budgets = list(int(a) for a in np.logspace(0, 3, 10))
inference_budgets.pop(0)

global_accs_ensemble = []
smooth_accs_ensemble = []
global_sens_single = []
smooth_sens_single = []

for inference_budget in inference_budgets:
    a, b, c, d = get_accs(inference_budget)
    global_accs_ensemble.append(a)
    smooth_accs_ensemble.append(b)
    global_sens_single.append(c)
    smooth_sens_single.append(d)

# %%

subplots = (1, 3)
fig, axs = plt.subplots(*subplots, layout="constrained", dpi=300, sharey=True)

axs[0].set_title("Blobs")
axs[1].set_title("OctMNIST")
axs[2].set_title("IMDB")

plot_idx = 1

for ax in axs:
    ax.set_xscale("log")

fig.supylabel("Accuracy")
fig.supxlabel("Inference Budget ($Q$)")

global_accs_ensemble_means, global_accs_ensemble_stds = zip(*global_accs_ensemble)
smooth_accs_ensemble_means, smooth_accs_ensemble_stds = zip(*smooth_accs_ensemble)
global_accs_single_means, global_accs_single_stds = zip(*global_sens_single)
smooth_accs_single_means, smooth_accs_single_stds = zip(*smooth_sens_single)

axs[plot_idx].axhline(dp_sgd_acc, linestyle="--", color="grey", label="DP-SGD")
axs[plot_idx].plot(
    inference_budgets, global_accs_ensemble_means, label="GS ($T=25$)", color=script_utils.colours["red"]
)
axs[plot_idx].fill_between(
    inference_budgets,
    np.array(global_accs_ensemble_means) - np.array(global_accs_ensemble_stds),
    np.array(global_accs_ensemble_means) + np.array(global_accs_ensemble_stds),
    alpha=0.3,
    color=script_utils.colours["red"],
)
axs[plot_idx].plot(
    inference_budgets, smooth_accs_ensemble_means, label="SS ($T=25$)", color=script_utils.colours["green"]
)
axs[plot_idx].fill_between(
    inference_budgets,
    np.array(smooth_accs_ensemble_means) - np.array(smooth_accs_ensemble_stds),
    np.array(smooth_accs_ensemble_means) + np.array(smooth_accs_ensemble_stds),
    alpha=0.3,
    color=script_utils.colours["green"],
)

axs[plot_idx].plot(
    inference_budgets,
    global_accs_single_means,
    label="GS ($T=1$)",
    color=script_utils.colours["red"],
    linestyle="--",
)
axs[plot_idx].fill_between(
    inference_budgets,
    np.array(global_accs_single_means) - np.array(global_accs_single_stds),
    np.array(global_accs_single_means) + np.array(global_accs_single_stds),
    alpha=0.3,
    color=script_utils.colours["red"],
)
axs[plot_idx].plot(
    inference_budgets,
    smooth_accs_single_means,
    label="SS ($T=1$)",
    color=script_utils.colours["green"],
    linestyle="--",
)
axs[plot_idx].fill_between(
    inference_budgets,
    np.array(smooth_accs_single_means) - np.array(smooth_accs_single_stds),
    np.array(smooth_accs_single_means) + np.array(smooth_accs_single_stds),
    alpha=0.3,
    color=script_utils.colours["green"],
)

axs[plot_idx].legend()
script_utils.apply_figure_size(fig, script_utils.set_size(1.0, shrink_height=0.5), dpi=300)
# %%

"""Save the results."""

results_dir = script_utils.make_dirs()[0]
with open(f"{results_dir}/octmnist_inference_budget.pkl", "wb") as f:
    pickle.dump(
        (
            inference_budgets,
            smooth_accs_ensemble,
            smooth_sens_single,
            global_accs_ensemble,
            global_sens_single,
            dp_sgd_acc,
        ),
        f,
    )
# %%


def predict_smooth_sens_cauchy(
    bounded_model_dict: dict[int, agt.bounded_models.BoundedModel],
    batch: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """
    Make predictions using the smooth sensitivity mechanism with Cauchy noise.
    """
    model = bounded_model_dict[0]
    predictions, labels = dp_mechanisms.get_model_predictions(model, batch, labels)

    # compute the max certified distance
    max_k = agt.privacy_utils.compute_max_certified_k(batch, bounded_model_dict)
    beta = epsilon / 6
    smooth_sens_bound = torch.exp(-beta * max_k).reshape(labels.shape)

    noise_distribution = torch.distributions.cauchy.Cauchy(0, 6 * smooth_sens_bound / epsilon + 1e-8)
    noise = noise_distribution.sample().to(predictions.device)
    private_predictions = ((predictions + noise) > 0.5).float()
    return private_predictions


def predict_global_sens(
    model: torch.nn.Sequential | agt.bounded_models.BoundedModel,
    batch: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float | list[float],
) -> torch.Tensor:
    """
    Compute the predictions of the model on a batch of data with the Laplace mechanism and the global
    sensitivity of the prediction.
    """
    predictions, labels = dp_mechanisms.get_model_predictions(model, batch, labels)
    noise_distribution = torch.distributions.laplace.Laplace(0, 1 / epsilon + 1e-8)
    noise = noise_distribution.sample(predictions.shape).to(predictions.device)
    assert predictions.shape == noise.shape
    private_predictions = ((predictions + noise) > 0.5).float()
    return private_predictions


def predict_smooth_sens_cauchy_ensemble(
    bounded_model_ensemble: list[dict[int, agt.bounded_models.BoundedModel]],
    batch: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """
    Compute the accuracy of the ensemble on a batch of data with the smooth sens and cauchy mechanism.
    """
    # get the model with k_private = 0 from the bounded_model_ensemble
    ensemble = [model_dict[0] for model_dict in bounded_model_ensemble]
    counts, labels = dp_mechanisms_ensembles.get_ensemble_predictions(ensemble, batch, labels)
    predictions = counts.argmax(dim=1)
    stable_distance = dp_mechanisms_ensembles.get_ensemble_stable_distance(bounded_model_ensemble, batch, counts)
    beta = epsilon / 6
    smooth_sens_bound = torch.exp(-beta * stable_distance).reshape(predictions.shape)

    noise_distribution = torch.distributions.cauchy.Cauchy(0, 6 * smooth_sens_bound / epsilon + 1e-8)
    noise = noise_distribution.sample().to(predictions.device)
    assert predictions.shape == noise.shape
    private_predictions = ((predictions + noise) > 0.5).float()
    return private_predictions


def predict_global_sens_ensemble(
    ensemble: list[torch.nn.Sequential | agt.bounded_models.BoundedModel],
    batch: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float | list[float],
) -> torch.Tensor:
    """
    Compute the accuracy of the model on a batch of data with the Laplace mechanism and the global
    sensitivity of the prediction.

    The mechanism is (epsilon, 0)-differentially private.

    """
    counts, labels = dp_mechanisms_ensembles.get_ensemble_predictions(ensemble, batch, labels)
    noise_distribution = torch.distributions.laplace.Laplace(0, 2.0 / epsilon + 1e-8)
    noise = noise_distribution.sample(counts.shape).to(counts.device)
    counts_private = counts + noise
    private_predictions = counts_private.argmax(dim=1).float()
    return private_predictions


# %%

"""Get the model predictions on a new set of data."""

# try labeling a set of training data using the ensemble mechanisms, then train a student model on this
inference_budget = 100
epsilon, delta = dp_composition.inverse_composition(
    epsilon_t=epsilon_t, inference_budget=inference_budget, delta_t=delta_t, delta_prime=delta_t
)
sampled_idx = torch.randperm(len(dataset_train_drusen))[:inference_budget]
unlabelled_batch = dataset_train_drusen.tensors[0][sampled_idx]
ground_truth_labels = dataset_train_drusen.tensors[1][sampled_idx]
print("Unlabelled batch size:", len(unlabelled_batch))
labels_ss_single_model = predict_smooth_sens_cauchy(agt_single_model, unlabelled_batch, ground_truth_labels, epsilon)
labels_gs_single_model = predict_global_sens(gs_single_model, unlabelled_batch, ground_truth_labels, epsilon)
labels_ss_ensemble = predict_smooth_sens_cauchy_ensemble(agt_ensemble, unlabelled_batch, ground_truth_labels, epsilon)
labels_gs_ensemble = predict_global_sens_ensemble(gs_ensemble, unlabelled_batch, ground_truth_labels, epsilon)
print("Labels from single model smooth sensitivity:", labels_ss_single_model.flatten())
print("Labels from single model global sensitivity:", labels_gs_single_model.flatten())
print("Labels from ensemble smooth sensitivity:", labels_ss_ensemble.flatten())
print("Labels from ensemble global sensitivity:", labels_gs_ensemble.flatten())
print("Ground truth labels:", ground_truth_labels.flatten())

# %%


def train_student(unlabelled_batch, teacher_labels):
    """Train a student model on the labels from the ensemble."""
    student = _get_model(config.seed)
    student = student.to(config.device)

    n_epochs = 100
    batchsize = len(unlabelled_batch)
    loss = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(student.parameters(), lr=0.01)
    # also sample some true data from the public class
    public_batch, public_labels = dataset_train_normal.tensors
    public_batch = public_batch[:batchsize]
    public_labels = public_labels[:batchsize]
    unlabelled_batch = torch.cat([unlabelled_batch, public_batch])  # add some public data to ensure balanced classes
    teacher_labels = torch.cat([teacher_labels, public_labels])
    dataset = torch.utils.data.TensorDataset(unlabelled_batch, teacher_labels)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batchsize, shuffle=True)
    for epoch in range(n_epochs):
        for batch in dataloader:
            batch = [b.to(config.device) for b in batch]
            x, y = batch
            optimizer.zero_grad()
            y_hat = student(x)
            loss_value = loss(y_hat.squeeze().float(), y.squeeze().float())
            loss_value.backward()
            optimizer.step()
    return student


def get_acc(student):
    """Get the accuracy of the student model on the test set."""
    test_point, test_label = dataset_test_drusen.tensors
    preds = (student(test_point.to(student[0].weight.device)) > 0).squeeze()
    acc = (preds == test_label.to(preds.device).squeeze()).float().mean().item()
    return acc


n_repeats = 1

acc_ground_truth = []
acc_ss_single_model = []
acc_gs_single_model = []
acc_ss_ensemble = []
acc_gs_ensemble = []

for _ in range(n_repeats):
    student_ground_truth = train_student(unlabelled_batch, ground_truth_labels)
    acc_ground_truth.append(get_acc(student_ground_truth))

    student_ss_single_model = train_student(unlabelled_batch, labels_ss_single_model)
    acc_ss_single_model.append(get_acc(student_ss_single_model))

    student_gs_single_model = train_student(unlabelled_batch, labels_gs_single_model)
    acc_gs_single_model.append(get_acc(student_gs_single_model))

    student_ss_ensemble = train_student(unlabelled_batch, labels_ss_ensemble)
    acc_ss_ensemble.append(get_acc(student_ss_ensemble))

    student_gs_ensemble = train_student(unlabelled_batch, labels_gs_ensemble)
    acc_gs_ensemble.append(get_acc(student_gs_ensemble))

print("Avg Acc, student trained on ground truth:", np.mean(acc_ground_truth))
print("Avg Acc, student trained on SS single model:", np.mean(acc_ss_single_model))
print("Avg Acc, student trained on GS single model:", np.mean(acc_gs_single_model))
print("Avg Acc, student trained on SS ensemble:", np.mean(acc_ss_ensemble))
print("Avg Acc, student trained on GS ensemble:", np.mean(acc_gs_ensemble))

print("Acc, DP-SGD", dp_sgd_acc)
