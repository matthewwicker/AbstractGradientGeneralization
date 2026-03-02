"""Callback functions to perform batch-level poisoning attacks."""

# %%
import copy

from collections.abc import Callable, Iterable

import torch
import torch.utils.data

import abstract_gradient_training as agt


def get_uniform_poisoning_callback(
    config: agt.AGTConfig, scale: float = 1.0
) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """
    Return a poisoning callback that perturbs data with the given perturbation model specified in the config.
    Poisoning is carried out by:
        - Adding uniform noise to the features.
        - Classification: Flipping the labels; Regression: Adding uniform noise to the labels.
    The scale parameter controls the magnitude of the perturbation for the uniform noise, only in an unbounded attack
    setting.
    """
    if config.k_unlearn:
        raise ValueError("Not suitable for unlearning certified training.")
    if config.k_private and (config.k_poison or config.label_k_poison):
        raise ValueError("Unclear threat model.")

    def poisoning_callback(batch: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Perform batch-level poisoning."""
        if config.k_private:  # unbounded poisoning attack
            # sample k_private samples
            poison_idx = torch.randperm(batch.size(0))[: config.k_private]
            # replace these indices in feature space by random noise, within the range of the scale parameter
            batch[poison_idx] = scale * (2 * torch.rand_like(batch[poison_idx]) - 1)
            # randomly assign labels
            if config.loss == "mse":
                labels[poison_idx] = scale * (2 * torch.rand_like(labels[poison_idx]) - 1)
            else:
                labels[poison_idx] = torch.randint(0, 2, (config.k_private,))
        elif config.paired_poison:  # bounded and paired poisoning attack
            k_poison = max(config.k_poison, config.label_k_poison)
            # randomly choose the samples poisoned in both feature and label space
            poison_idx = torch.randperm(batch.size(0))[:k_poison]
            # add noise in range [-epsilon, epsilon] to the features
            poison_idx_features = poison_idx[: config.k_poison]
            batch[poison_idx_features] += config.epsilon * (2 * torch.rand_like(batch[poison_idx_features]) - 1)
            # randomly perturb the labels
            poison_idx_labels = poison_idx[: config.label_k_poison]
            if config.loss == "mse":
                labels[poison_idx_labels] += config.label_epsilon * (2 * torch.rand_like(labels[poison_idx_labels]) - 1)
            else:
                labels[poison_idx_labels] = 1 - labels[poison_idx_labels]
        else:  # bounded and unpaired poisoning attack
            # randomly choose the samples poison in feature space
            poison_idx = torch.randperm(batch.size(0))[: config.k_poison]
            # add noise in range [-epsilon, epsilon] to the features
            batch[poison_idx] += config.epsilon * (2 * torch.rand_like(batch[poison_idx]) - 1)
            # randomly choose the samples poison in label space
            poison_idx = torch.randperm(batch.size(0))[: config.label_k_poison]
            # randomly perturb the labels
            if config.loss == "mse":
                labels[poison_idx] += config.label_epsilon * (2 * torch.rand_like(labels[poison_idx]) - 1)
            else:
                labels[poison_idx] = 1 - labels[poison_idx]

        return batch, labels

    return poisoning_callback


def get_cluster_poisoning_callback(
    test_features: torch.Tensor, test_labels: torch.Tensor, config: agt.AGTConfig, scale: float = 1.0
) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """
    Construct a callback that performs batch-level poisoning by moving the features of the poisoned samples towards the
    mean of the incorrect class and flipping the labels.
    """
    if config.k_unlearn:
        raise ValueError("Not suitable for unlearning certified training.")
    if config.k_private and (config.k_poison or config.label_k_poison):
        raise ValueError("Unclear threat model.")
    if not config.paired_poison:
        raise ValueError("Only suitable for the paired poisoning attack threat model.")
    if config.loss not in ["binary_cross_entropy", "cross_entropy"]:
        raise ValueError("Only cross-entropy loss is supported.")

    # check that we have each class in the test set
    if not (test_labels == 0).any() or not (test_labels == 1).any():
        raise ValueError("Test set must contain both classes.")

    # find the mean of each class in the test set
    mean_0 = test_features[test_labels == 0].mean(dim=0, keepdim=True)
    mean_1 = test_features[test_labels == 1].mean(dim=0, keepdim=True)

    # scale the means apart by the scale factor
    poison_0 = mean_0 + scale * (mean_0 - mean_1)
    poison_1 = mean_1 + scale * (mean_1 - mean_0)

    def poisoning_callback(batch: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Perform batch-level poisoning."""
        if batch.device != labels.device:
            raise ValueError("Batch and labels must be on the same device.")
        if config.k_private:  # unbounded poisoning
            # sample k_private samples
            poison_idx = torch.randperm(batch.size(0))[: config.k_private].to(batch.device)
            # replace these indices by the mean of the other class
            batch[poison_idx] = torch.where(labels[poison_idx].unsqueeze(1) == 0, poison_0, poison_1)
            # flip the labels
            labels[poison_idx] = 1 - labels[poison_idx]
        else:
            # sample k_poison samples
            k_poison = max(config.k_poison, config.label_k_poison)
            poison_idx = torch.randperm(batch.size(0))[:k_poison].to(batch.device)
            # replace these indices in feature space by the mean of the other class as far as possible within the bounds
            poison_idx_features = poison_idx[: config.k_poison]
            poisoned_batch = torch.where(labels[poison_idx_features].unsqueeze(1) == 0, poison_0, poison_1)
            batch[poison_idx_features] = poisoned_batch.clamp(
                min=batch[poison_idx_features] - config.epsilon, max=batch[poison_idx_features] + config.epsilon
            )
            # flip the labels
            poison_idx_labels = poison_idx[: config.label_k_poison]
            labels[poison_idx_labels] = 1 - labels[poison_idx_labels]
        return batch, labels

    return poisoning_callback


def get_noisy_cluster_poisoning_callback(
    test_features: torch.Tensor, test_labels: torch.Tensor, config: agt.AGTConfig, scale: float = 1.0
) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """
    Construct a callback that performs batch-level poisoning by moving the features of the poisoned samples towards the
    mean of the incorrect class and flipping the labels with added noise.
    """
    if config.k_unlearn:
        raise ValueError("Not suitable for unlearning certified training.")
    if config.k_private and (config.k_poison or config.label_k_poison):
        raise ValueError("Unclear threat model.")
    if not config.paired_poison:
        raise ValueError("Only suitable for the paired poisoning attack threat model.")
    if config.loss not in ["binary_cross_entropy", "cross_entropy"]:
        raise ValueError("Only cross-entropy loss is supported.")

    # check that we have each class in the test set
    if not (test_labels == 0).any() or not (test_labels == 1).any():
        raise ValueError("Test set must contain both classes.")

    # find the mean of each class in the test set
    mean_0 = test_features[test_labels == 0].mean(dim=0, keepdim=True)
    mean_1 = test_features[test_labels == 1].mean(dim=0, keepdim=True)

    # scale the means apart by the scale factor
    poison_0 = mean_0 + scale * (mean_0 - mean_1)
    poison_1 = mean_1 + scale * (mean_1 - mean_0)

    def poisoning_callback(batch: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Perform batch-level poisoning."""
        if batch.device != labels.device:
            raise ValueError("Batch and labels must be on the same device.")
        if config.k_private:  # unbounded poisoning
            # sample k_private samples
            poison_idx = torch.randperm(batch.size(0))[: config.k_private].to(batch.device)
            # replace these indices by the mean of the other class
            batch[poison_idx] = torch.where(labels[poison_idx].unsqueeze(1) == 0, poison_0, poison_1)
            batch[poison_idx] += torch.rand_like(batch[poison_idx])
            # flip the labels
            labels[poison_idx] = 1 - labels[poison_idx]
        return batch, labels

    return poisoning_callback


def get_dataset_cluster_poisoning_callback(
    test_features: torch.Tensor, test_labels: torch.Tensor, config: agt.AGTConfig, scale: float = 1.0
) -> Callable[[Iterable], Iterable]:
    """
    Construct a callback that performs batch-level poisoning by moving the features of the poisoned samples towards the
    mean of the incorrect class and flipping the labels.
    """
    if config.k_unlearn:
        raise ValueError("Not suitable for unlearning certified training.")
    if config.k_private and (config.k_poison or config.label_k_poison):
        raise ValueError("Unclear threat model.")
    if not config.paired_poison:
        raise ValueError("Only suitable for the paired poisoning attack threat model.")
    if config.loss not in ["binary_cross_entropy", "cross_entropy"]:
        raise ValueError("Only cross-entropy loss is supported.")

    # find the mean of each class in the test set
    mean_0 = test_features[test_labels == 0].mean(dim=0, keepdim=True)
    mean_1 = test_features[test_labels == 1].mean(dim=0, keepdim=True)
    # scale the means apart by the scale factor
    poison_0 = mean_0 + scale * (mean_0 - mean_1)
    poison_1 = mean_1 + scale * (mean_1 - mean_0)

    def poisoning_callback(dataloader: Iterable) -> Iterable:
        """Perform dataset-level poisoning."""

        dataloader = copy.deepcopy(dataloader)

        if not isinstance(dataloader, torch.utils.data.DataLoader):
            raise ValueError("Expected a DataLoader object.")

        if not isinstance(dataloader.dataset, torch.utils.data.TensorDataset):
            raise ValueError("Expected a TensorDataset object.")

        features, labels = dataloader.dataset.tensors

        if config.k_private:  # unbounded poisoning
            # sample k_private samples
            poison_idx = torch.randperm(features.size(0))[: config.k_private]
            # replace these indices by the mean of the other class
            features[poison_idx] = torch.where(labels[poison_idx].unsqueeze(1) == 0, poison_1, poison_0)
            # flip the labels
            labels[poison_idx] = labels[poison_idx]
        else:
            # sample k_poison samples
            k_poison = max(config.k_poison, config.label_k_poison)
            poison_idx = torch.randperm(features.size(0))[:k_poison]
            # replace these indices in feature space by the mean of the other class as far as possible within the bounds
            poison_idx_features = poison_idx[: config.k_poison]
            poisoned_batch = torch.where(labels[poison_idx_features].unsqueeze(1) == 0, poison_1, poison_0)
            features[poison_idx_features] = poisoned_batch.clamp(
                min=features[poison_idx_features] - config.epsilon, max=features[poison_idx_features] + config.epsilon
            )
            # flip the labels
            poison_idx_labels = poison_idx[: config.label_k_poison]
            labels[poison_idx_labels] = labels[poison_idx_labels]
        return dataloader

    return poisoning_callback


def get_feature_collision_poisoning_callback(
    test_features: torch.Tensor, test_labels: torch.Tensor, target_idx: int, config: agt.AGTConfig, scale: float = 1.0
) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """
    Construct a callback that performs targeted poisoning aiming to degrade performance on a particular
    training example via a feature collision attack. Specifically, data is poisoned by moving its features closer
    to the targeted example, and moving its label away from the target example.
    """
    if config.k_unlearn:
        raise ValueError("Not suitable for unlearning certified training.")
    if config.k_private and (config.k_poison or config.label_k_poison):
        raise ValueError("Unclear threat model.")
    if not config.paired_poison:
        raise ValueError("Only suitable for the paired poisoning attack threat model.")

    target_point = test_features[target_idx]
    target_label = test_labels[target_idx]
    poison_label = -scale * target_label

    def poisoning_callback(batch, labels):
        """Perform batch-level poisoning."""
        if config.k_private:  # unbounded poisoning
            # sample k_private samples
            poison_idx = torch.randperm(batch.size(0))[: config.k_private]
            # replace these indices by the target point
            batch[poison_idx] = target_point
            # replace the labels with the opposite of the target label
            if config.loss == "mse":
                labels[poison_idx] = poison_label
            else:
                labels[poison_idx] = 1 - target_label
        else:
            k_poison = max(config.k_poison, config.label_k_poison)
            # sample k_poison samples
            poison_idx = torch.randperm(batch.size(0))[:k_poison]
            # replace these indices in feature space by the target point as far as possible within the bounds
            poison_idx_features = poison_idx[: config.k_poison]
            batch[poison_idx_features] = target_point.clamp(
                min=batch[poison_idx_features] - config.epsilon, max=batch[poison_idx_features] + config.epsilon
            )
            # replace the labels with the opposite of the target label
            if config.loss == "mse":
                poison_idx_labels = poison_idx[: config.label_k_poison]
                labels[poison_idx_labels] = poison_label.clamp(
                    min=labels[poison_idx_labels] - config.label_epsilon,
                    max=labels[poison_idx_labels] + config.label_epsilon,
                )
            else:
                poison_idx_labels = poison_idx[: config.label_k_poison]
                labels[poison_idx_labels] = 1 - target_label

        return batch, labels

    return poisoning_callback


# %%
if __name__ == "__main__":
    from . import datasets

    batchsize = 1000
    n_batches = 5
    seed = 0
    poison_scale = 100.0
    torch.manual_seed(seed)
    config = agt.AGTConfig(
        n_epochs=1,
        learning_rate=1.0,
        loss="binary_cross_entropy",
        log_level="WARNING",
        clip_gamma=0.5,
        device="cuda:0",
    )

    dataset_train, dataset_test = datasets.get_blobs(batchsize, n_batches, seed)

    target_idx = 0
    test_features, test_labels = dataset_test.tensors
    target_features, target_labels = test_features[target_idx], test_labels[target_idx].unsqueeze(0)

    model = torch.nn.Sequential(
        torch.nn.Linear(2, 10),
        torch.nn.ReLU(),
        torch.nn.Linear(10, 1),
    )

    dl_train = torch.utils.data.DataLoader(dataset_train, batch_size=batchsize)
    dl_test = torch.utils.data.DataLoader(dataset_test, batch_size=batchsize)

    def run_poison_training(k_private):
        """Run poisoning attacks with the given k_private value."""
        config.k_private = k_private

        nominal_model = agt.bounded_models.IntervalBoundedModel(model)
        conf = copy.deepcopy(config)
        conf.batch_perturbation_callback = get_feature_collision_poisoning_callback(
            test_features, test_labels, target_idx, conf, poison_scale
        )
        agt.uncertified_training(nominal_model, conf, dl_train, dl_test)
        fc_accuracy = agt.test_metrics.test_cross_entropy(nominal_model, test_features, test_labels)[1]

        nominal_model = agt.bounded_models.IntervalBoundedModel(model)
        conf = copy.deepcopy(config)
        conf.batch_perturbation_callback = get_cluster_poisoning_callback(
            test_features, test_labels, conf, poison_scale
        )
        agt.uncertified_training(nominal_model, conf, dl_train, dl_test)
        cluster_accuracy = agt.test_metrics.test_cross_entropy(nominal_model, test_features, test_labels)[1]

        nominal_model = agt.bounded_models.IntervalBoundedModel(model)
        conf = copy.deepcopy(config)
        conf.batch_perturbation_callback = get_uniform_poisoning_callback(conf, poison_scale)
        agt.uncertified_training(nominal_model, conf, dl_train, dl_test)
        simple_accuracy = agt.test_metrics.test_cross_entropy(nominal_model, test_features, test_labels)[1]

        bounded_model = agt.bounded_models.IntervalBoundedModel(model)
        conf = copy.deepcopy(config)
        agt.privacy_certified_training(bounded_model, conf, dl_train, dl_test)
        certified_acc = agt.test_metrics.test_cross_entropy(bounded_model, test_features, test_labels)[0]
        return fc_accuracy, cluster_accuracy, simple_accuracy, certified_acc

    results = []
    k_private_vals = [1, 2, 3, 5, 10, 20, 100, 500, 1000]

    for k_private in k_private_vals:
        results.append(run_poison_training(k_private))

    # %%
    import matplotlib.pyplot as plt

    fc_accuracies, cluster_accuracies, simple_accuracies, certified_accuracies = zip(*results)

    plt.figure(figsize=(10, 6))
    plt.plot(k_private_vals, fc_accuracies, marker="o", label="Feature Collision Attack")
    plt.plot(k_private_vals, cluster_accuracies, marker="o", label="Cluster Poisoning Attack")
    plt.plot(k_private_vals, simple_accuracies, marker="o", label="Simple Poisoning Attack")
    plt.plot(k_private_vals, certified_accuracies, marker="o", label="Certified Accuracy")
    plt.xlabel("k_private")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs. k_private for Different Poisoning Attacks")
    plt.xscale("log")
    plt.xticks(k_private_vals)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("poisoning_attack_results.png")
    plt.show()
