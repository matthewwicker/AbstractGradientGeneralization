"""Metrics for quantifying poisoning attacks."""

import copy
import torch

import abstract_gradient_training as agt


def get_agt_bound_width(bounded_model: agt.bounded_models.BoundedModel) -> float:
    """
    Get the mean width of the bounds of the model per parameter.
    """
    n_params = sum(p.numel() for p in bounded_model.param_l)
    total_bound_width = float(sum((pu - pl).sum() for pu, pl in zip(bounded_model.param_u, bounded_model.param_l)))
    return total_bound_width / n_params


def validate_bounded_model(
    bounded_model: agt.bounded_models.BoundedModel, poisoned_model: agt.bounded_models.BoundedModel
) -> None:
    """
    Validate that the poisoned model is within the bounds of the nominal model.
    """
    for p, pu, pl in zip(poisoned_model.param_n, bounded_model.param_u, bounded_model.param_l):
        if torch.isfinite(pu).all() and torch.isfinite(pl).all():
            if (p >= pl).all():
                print(f"Poisoned model parameter below lower bound by {(pl - p).min()}")
            if (p <= pu).all():
                print(f"Poisoned model parameter above upper bound by {(p - pu).min()}")


def get_poisoned_model_distance(
    nominal_model: agt.bounded_models.BoundedModel, poisoned_model: agt.bounded_models.BoundedModel
) -> float:
    """
    Get the distance between the nominal and poisoned models.
    """
    n_params = sum(p.numel() for p in nominal_model.param_l)
    poison_model_dist = float(
        sum((p1 - p2).abs().sum() for p1, p2 in zip(nominal_model.param_n, poisoned_model.param_n))
    )
    return poison_model_dist / n_params


@torch.no_grad()
def loss_sharpness(
    bounded_model: agt.bounded_models.BoundedModel,
    test_batch: torch.Tensor,
    test_labels: torch.Tensor,
    rho: float = 0.05,
) -> float:
    """
    Compute the loss sharpness of the model over the given test set.
    """
    # compute the point w + epsilon which maximises the loss L(w + epsilon) for ||epsilon||_2 <= rho
    test_batch = test_batch.to(bounded_model.device)
    test_labels = test_labels.to(bounded_model.device)
    bounded_model = copy.deepcopy(bounded_model)
    bounded_loss = agt.bounded_losses.BoundedMSELoss(reduction="none")
    q = p = 2
    logits = bounded_model.forward(test_batch, retain_intermediate=True)
    nom_loss = bounded_loss.forward(logits, test_labels).mean()
    dl = bounded_loss.forward(logits, test_labels)
    grads = bounded_model.backward(dl)
    grads = [g.mean(dim=0) for g in grads]
    eps = [
        rho * torch.sign(g) * torch.pow(torch.abs(g), q - 1) / (torch.pow(torch.norm(g, p), q / p) + 1e-8)
        for g in grads
    ]
    for e, p in zip(eps, bounded_model.param_n):
        p.data.add_(e)
    logits_adv = bounded_model.forward(test_batch)
    adv_loss = bounded_loss.forward(logits_adv, test_labels).mean()
    return float(adv_loss - nom_loss)
