"""Model specification."""

import os

import torch

import sklearn_evaluation.tracker

from . import configuration


class FullyConnected(torch.nn.Sequential):
    """A fully connected neural network model."""

    def __init__(self, in_dim, out_dim, hidden_dim, hidden_lay, dropout):
        if hidden_lay == 0:
            super().__init__(torch.nn.Linear(in_dim, out_dim))
            return

        layers: list[torch.nn.Module] = [torch.nn.Linear(in_dim, hidden_dim)]
        layers.append(torch.nn.ReLU())
        if dropout > 0:
            layers.append(torch.nn.Dropout(dropout))
        for _ in range(hidden_lay - 1):
            layers.append(torch.nn.Linear(hidden_dim, hidden_dim))
            layers.append(torch.nn.ReLU())
            if dropout > 0:
                layers.append(torch.nn.Dropout(dropout))
        layers.append(torch.nn.Linear(hidden_dim, out_dim))
        super().__init__(*layers)


def get_octmnist_pretrained(
    seed: int,
    device: str = "cuda:1",
    pretrain_batchsize: int = 100,
    pretrain_n_epochs: int = 20,
    pretrain_learning_rate: float = 0.001,
    model_dir: str = "src/.models",
) -> torch.nn.Sequential:
    """Get the pretrained OCT MedMNIST model. If it doesn't exist, pretrain one."""
    model_path = f"{model_dir}/medmnist_{seed}_{pretrain_batchsize}_{pretrain_learning_rate}_{pretrain_n_epochs}.ckpt"
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 16, 4, 2, 0),
        torch.nn.ReLU(),
        torch.nn.Conv2d(16, 32, 4, 1, 0),
        torch.nn.ReLU(),
        torch.nn.Flatten(),
        torch.nn.Linear(3200, 100),
        torch.nn.ReLU(),
        torch.nn.Linear(100, 1),
    )
    device = torch.device(device)  # type: ignore
    # check if a pre-trained model exists
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model = model.to(device)
        return model

    raise FileNotFoundError(f"Model not found: {model_path}")


def get_model_from_config(config: configuration.Config | sklearn_evaluation.tracker.Experiment) -> torch.nn.Sequential:
    """Get an uninitialised model from the configuration."""
    if isinstance(config, sklearn_evaluation.tracker.Experiment):
        dataset, dropout, device = config["dataset"], config["dropout"], config["device"]
        n_features, n_classes = config["n_features"], config["n_classes"]
        hidden_size, hidden_lay = config["hidden_size"], config["hidden_lay"]
    else:
        dataset, dropout, device = config.dataset, config.dropout, config.device
        n_features, n_classes = config.n_features, config.n_classes
        hidden_size, hidden_lay = config.hidden_size, config.hidden_lay

    if dataset == "octmnist":
        base_model = get_octmnist_pretrained(1)
        model = base_model[5:]
        model = torch.nn.Sequential(model[0], torch.nn.Dropout(dropout), *model[1:])
        model = model.to(device)
    else:
        model = FullyConnected(n_features, n_classes, hidden_size, hidden_lay, dropout)
    return model
