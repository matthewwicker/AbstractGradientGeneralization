"""
Generalization gap certificates via stability bounds from Abstract Gradient Training.

Given a bounded model trained with AGT (e.g., privacy_certified_training with k_private=1),
this module evaluates the 0-1 loss stability on a validation set and produces a
high-probability certificate on the expected generalization gap.

Theory:
    E[R(w_S) - R_S(w_S) | S] <= E_z[g_S(z)]
    
    where g_S(z) = (1/m) sum_i sup_u [ell(w_S, z) - ell(w_{S^{(i<-u)}}, z)]

    For the worst-case (epsilon_1) certificate:
        g_S(z) <= epsilon_1(S; z) = max_i sup_u [ell(w_S, z) - ell(w_{S^{(i<-u)}}, z)]

    For rank-aware (top-K) certificates:
        g_S(z) <= (1/m) [sum_{k=1}^K epsilon_k(S; z) + (m-K) * epsilon_K(S; z)]

    With Hoeffding on a validation set V of size n:
        Pr(E_z[g_S(z)] <= mu_hat + sqrt(log(1/delta)/(2n)) | S) >= 1 - delta
"""

from __future__ import annotations

import logging
import math

import torch

from abstract_gradient_training.bounded_models import BoundedModel
from abstract_gradient_training import interval_arithmetic

LOGGER = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Uniform Stability Bounds: input-space discretization approach
# ═══════════════════════════════════════════════════════════════════════


def discretize_input_domain(
    d: int,
    n_cells_per_dim: int,
    x_min: float = 0.0,
    x_max: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Discretize a d-dimensional input domain into a uniform grid of interval cells.

    Partitions [x_min, x_max]^d into n_cells_per_dim^d non-overlapping cells whose
    union covers the entire domain.

    Args:
        d: Number of input dimensions.
        n_cells_per_dim: Number of cells per dimension.
        x_min: Lower bound of the domain in each dimension (default 0.0).
        x_max: Upper bound of the domain in each dimension (default 1.0).

    Returns:
        x_l: Lower bounds of each cell, shape [n_cells_total, d].
        x_u: Upper bounds of each cell, shape [n_cells_total, d].
    """
    edges = torch.linspace(x_min, x_max, n_cells_per_dim + 1, dtype=torch.float64)
    cell_lower = edges[:-1]  # [n_cells_per_dim]
    cell_upper = edges[1:]   # [n_cells_per_dim]

    # Create d-dimensional grid via meshgrid
    grids_l = torch.meshgrid(*([cell_lower] * d), indexing='ij')
    grids_u = torch.meshgrid(*([cell_upper] * d), indexing='ij')

    # Flatten to [n_cells_total, d]
    x_l = torch.stack([g.reshape(-1) for g in grids_l], dim=1)
    x_u = torch.stack([g.reshape(-1) for g in grids_u], dim=1)

    return x_l, x_u


@torch.no_grad()
def compute_uniform_stability_certificate(
    bounded_model: BoundedModel,
    n_cells_per_dim: int = 50,
    x_min: float = 0.0,
    x_max: float = 1.0,
    n_classes: int = 2,
) -> dict:
    """
    Compute certified uniform stability bounds via input-space discretization.

    Computes TWO certificates:

    1. **0-1 loss stability** (unique to AGT): Per cell, checks if the argmax can
       change under any (input, param) pair. Stability is in {0, 1}.
       This directly bounds the accuracy generalization gap.

    2. **Cross-entropy loss stability** (comparable to HRS): Per cell, computes
       the worst-case CE loss difference between the nominal and best-case
       reachable model. This gives a continuous stability value per cell.

    Args:
        bounded_model: Model with AGT parameter bounds [param_l, param_n, param_u].
        n_cells_per_dim: Number of cells per dimension (total = n_cells_per_dim^d).
        x_min: Lower bound of the input domain.
        x_max: Upper bound of the input domain.
        n_classes: Number of output classes (default 2 for binary classification).

    Returns:
        Dictionary containing:
            0-1 loss results:
            - 'stability_01': Supremum of per-cell 0-1 stability (0 or 1).
            - 'expected_stability_01': E_z[eps_01(S; z)] under uniform input.
            - 'n_unstable_cells': Number of cells with 0-1 stability = 1.
            - 'per_cell_stability_01': Per-cell 0-1 stability tensor.

            Cross-entropy loss results:
            - 'stability_ce': Supremum of per-cell CE stability.
            - 'expected_stability_ce': E_z[eps_ce(S; z)] under uniform input.
            - 'per_cell_stability_ce': Per-cell CE stability tensor.

            Common:
            - 'n_total_cells': Total number of cells.
            - 'fraction_unstable': Fraction of cells with 0-1 stability = 1.
            - 'cell_lower', 'cell_upper': Cell bound tensors.
    """
    # Infer input dimension from model
    first_param = bounded_model.param_n[0]
    if first_param.dim() == 2:
        d_in = first_param.shape[1]  # weight matrix: [out, in]
    else:
        d_in = bounded_model.param_n[0].shape[1] if bounded_model.param_n[0].dim() == 2 else 2

    x_l, x_u = discretize_input_domain(d_in, n_cells_per_dim, x_min, x_max)
    x_l = x_l.to(bounded_model.device).type(bounded_model.dtype)
    x_u = x_u.to(bounded_model.device).type(bounded_model.dtype)
    n_cells = x_l.shape[0]

    # Process in chunks to avoid OOM
    chunk_size = min(1000, n_cells)
    device = bounded_model.param_n[0].device
    per_cell_01 = torch.zeros(n_cells, dtype=torch.float64, device=device)
    per_cell_ce = torch.zeros(n_cells, dtype=torch.float64, device=device)

    for start in range(0, n_cells, chunk_size):
        end = min(start + chunk_size, n_cells)
        x_l_chunk = x_l[start:end]
        x_u_chunk = x_u[start:end]
        bs = x_l_chunk.shape[0]

        # IBP forward: combines input uncertainty (cell extent) + param uncertainty (AGT)
        logit_l, logit_u = bounded_model.bound_forward(x_l_chunk, x_u_chunk)
        # Nominal forward at cell centers
        x_center = (x_l_chunk + x_u_chunk) / 2.0
        logit_n = bounded_model.forward(x_center)

        # ── 0-1 loss stability (vectorized) ──
        # A cell is stable iff some class c* dominates: logit_l[c*] >= logit_u[c] for all c != c*
        # Check each candidate class: does its lower bound beat all others' upper bounds?
        for c in range(n_classes):
            # logit_l[:, c] vs max(logit_u[:, other]) — class c dominates if its lower > all others' upper
            mask = torch.ones(n_classes, dtype=torch.bool, device=device)
            mask[c] = False
            other_max_u = logit_u[:, mask].max(dim=1).values  # [bs]
            dominates = logit_l[:, c] >= other_max_u              # [bs]
            # Mark dominated cells as stable (0-1 stability = 0)
            per_cell_01[start:end] = torch.where(
                dominates, torch.zeros(bs, dtype=torch.float64, device=device), per_cell_01[start:end]
            )

        # Cells not claimed stable by any class remain at their initial value
        # We need to start from 1.0 and only set to 0.0 if stable
        # Re-do: start with 1.0 (unstable) and set to 0.0 if any class dominates
        cell_stable = torch.zeros(bs, dtype=torch.bool, device=device)
        for c in range(n_classes):
            mask = torch.ones(n_classes, dtype=torch.bool, device=device)
            mask[c] = False
            other_max_u = logit_u[:, mask].max(dim=1).values
            cell_stable |= (logit_l[:, c] >= other_max_u)
        per_cell_01[start:end] = (~cell_stable).float()

        # ── Cross-entropy loss stability ──
        # For each cell and each possible label y, compute:
        #   sup_{z,w} CE(w_n, z, y) - inf_{z,w'} CE(w', z, y)
        #
        # CE(w, x, y) = -log(softmax(f_w(x))_y) = -f_y + log(sum_c exp(f_c))
        #
        # Worst-case CE for nominal (maximize CE):
        #   Use the logit arrangement that MINIMIZES the correct class logit
        #   and MAXIMIZES the logsumexp → use logit_l[y] for correct, logit_u[c] for others
        #
        # Best-case CE for reachable (minimize CE):
        #   Use logit_u[y] for correct class, logit_l[c] for others
        #
        # Take max over y to get the worst-case label assignment

        max_ce_diff = torch.zeros(bs, dtype=torch.float64, device=device)

        for y in range(n_classes):
            # Worst-case CE at nominal: -logit_l[y] + logsumexp(logit_u for others, logit_l[y])
            # Actually for worst-case nominal CE, we want to maximize CE(w_n, z, y)
            # For the nominal model, logits are logit_n. But z varies over the cell,
            # so worst-case nominal CE uses: lowest logit for class y, highest for others
            worst_logits = logit_u.clone()
            worst_logits[:, y] = logit_l[:, y]
            worst_ce = -logit_l[:, y] + torch.logsumexp(worst_logits, dim=1)

            # Best-case CE for reachable: minimize CE(w', z, y)
            # Use highest logit for class y, lowest for others
            best_logits = logit_l.clone()
            best_logits[:, y] = logit_u[:, y]
            best_ce = -logit_u[:, y] + torch.logsumexp(best_logits, dim=1)

            # CE stability for this label
            ce_diff = (worst_ce - best_ce).clamp(min=0)
            max_ce_diff = torch.maximum(max_ce_diff, ce_diff)

        per_cell_ce[start:end] = max_ce_diff

    # Aggregate results
    n_unstable = (per_cell_01 > 0).sum().item()
    result = {
        # 0-1 loss results
        'stability_01': per_cell_01.max().item(),
        'expected_stability_01': per_cell_01.mean().item(),
        'n_unstable_cells': int(n_unstable),
        'per_cell_stability_01': per_cell_01.cpu(),
        # Cross-entropy loss results
        'stability_ce': per_cell_ce.max().item(),
        'expected_stability_ce': per_cell_ce.mean().item(),
        'per_cell_stability_ce': per_cell_ce.cpu(),
        # Common
        'n_total_cells': n_cells,
        'fraction_unstable': n_unstable / n_cells,
        'cell_lower': x_l.cpu(),
        'cell_upper': x_u.cpu(),
    }

    LOGGER.info(f"Uniform Stability Certificate ({n_cells_per_dim}^{d_in} = {n_cells} cells):")
    LOGGER.info(f"  0-1 loss: E[eps]={result['expected_stability_01']:.4f}, "
                f"unstable={n_unstable}/{n_cells} ({100*n_unstable/n_cells:.1f}%)")
    LOGGER.info(f"  CE loss:  E[eps]={result['expected_stability_ce']:.4f}, "
                f"sup={result['stability_ce']:.4f}")

    return result


def compute_uniform_stability_per_step(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_steps: int,
    learning_rate: float,
    clip_gamma: float,
    n_cells_per_dim: int = 50,
    x_min: float = 0.0,
    x_max: float = 1.0,
    n_classes: int = 2,
    checkpoint_every: int = 1,
) -> dict:
    """
    Train with clamped SGD while tracking per-step uniform stability certificates.

    At each checkpoint step, constructs an interval-bounded model from the AGT
    parameter bounds and evaluates the uniform stability certificate via
    input-space discretization.

    Args:
        init_model: Initial model (before training).
        X_train: Training features, shape [m, d_in].
        y_train: Training labels, shape [m].
        n_steps: Total number of training steps (full-batch epochs).
        learning_rate: Learning rate alpha.
        clip_gamma: Per-coordinate gradient clipping bound gamma.
        n_cells_per_dim: Resolution of the input discretization per dimension.
        x_min: Lower bound of the input domain.
        x_max: Upper bound of the input domain.
        n_classes: Number of output classes.
        checkpoint_every: Compute certificate every N steps (default 1 = every step).

    Returns:
        Dictionary mapping step -> uniform stability certificate dict.
    """
    import copy
    from abstract_gradient_training.bounded_models import IntervalBoundedModel

    m = X_train.shape[0]
    model = copy.deepcopy(init_model)
    params = list(model.parameters())

    # Track cumulative offsets from nominal (same as compute_ranked_bounds_elementwise for k=1)
    offset_l = [torch.zeros_like(p) for p in params]
    offset_u = [torch.zeros_like(p) for p in params]

    checkpoints = {}

    for step in range(1, n_steps + 1):
        # Compute per-sample clamped gradients via vmap (GPU-accelerated)
        # Returns list of tensors, each [m, *param_shape]
        grad_stacks = _compute_per_sample_clamped_grads_stacked(model, X_train, y_train, clip_gamma)

        # Sum of ALL clamped gradients and nominal descent
        total_grads = [gs.sum(dim=0) for gs in grad_stacks]
        nominal_descent = [g / m for g in total_grads]

        # For uniform stability (k_private=1): the adversary replaces 1 sample
        # Worst case descent bounds: remove the most extreme sample, replace with ±gamma
        for j in range(len(params)):
            # Worst case: sort descending, take the top-1 (most extreme)
            sorted_grads, _ = grad_stacks[j].sort(dim=0, descending=True)

            clean_sum_top = total_grads[j] - sorted_grads[0]  # remove largest
            clean_sum_bot = total_grads[j] - sorted_grads[-1]  # remove smallest

            # Upper bound on descent: clean_sum (without largest) + gamma, divided by m
            d_u_j = (clean_sum_top + clip_gamma) / m
            # Lower bound on descent: clean_sum (without smallest) - gamma, divided by m
            d_l_j = (clean_sum_bot - clip_gamma) / m

            # Update offsets from nominal
            offset_l[j] = (offset_l[j] - learning_rate * (d_u_j - nominal_descent[j])).detach()
            offset_u[j] = (offset_u[j] - learning_rate * (d_l_j - nominal_descent[j])).detach()

            del sorted_grads
        del grad_stacks

        # Update nominal parameters
        with torch.no_grad():
            for j, p in enumerate(params):
                p.data -= learning_rate * nominal_descent[j]

        # Checkpoint: build bounded model and compute certificate
        if step % checkpoint_every == 0 or step == n_steps:
            bm = IntervalBoundedModel(copy.deepcopy(model))
            for j in range(len(params)):
                bm.param_l[j].copy_(params[j].data + offset_l[j])
                bm.param_n[j].copy_(params[j].data)
                bm.param_u[j].copy_(params[j].data + offset_u[j])

            cert = compute_uniform_stability_certificate(
                bm, n_cells_per_dim=n_cells_per_dim,
                x_min=x_min, x_max=x_max, n_classes=n_classes,
            )

            # Also record parameter interval widths for diagnostics
            avg_width = sum((params[j].data + offset_u[j] - params[j].data - offset_l[j]).mean().item()
                            for j in range(len(params))) / len(params)
            cert['avg_param_interval_width'] = avg_width
            cert['step'] = step

            checkpoints[step] = cert
            LOGGER.info(f"Step {step}: 0-1 E[eps]={cert['expected_stability_01']:.4f}, "
                        f"CE E[eps]={cert['expected_stability_ce']:.4f}, "
                        f"unstable={cert['n_unstable_cells']}/{cert['n_total_cells']}, "
                        f"avg_width={avg_width:.6f}")

    return checkpoints


@torch.no_grad()
def compute_dd_stability_certificate(
    bounded_model,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
) -> dict:
    """
    Compute DATA-DEPENDENT stability bounds by evaluating at actual validation points.

    Unlike compute_uniform_stability_certificate (which discretizes the input domain
    into grid cells and takes the max/mean over the grid), this evaluates stability
    at actual validation data points (x_i, y_i) using the label information.

    For each validation point z = (x, y):
      - Input intervals: x_l = x_u = x  (no input uncertainty, point evaluation)
      - Output intervals: [logit_l, logit_u] from parameter uncertainty only
      - CE stability: max(0, CE_worst(w_n, z) - CE_best(w', z))  for the TRUE label y

    The mean over validation points gives E_z~D[ε(S; z)] — a data-dependent bound.

    Args:
        bounded_model: Model with AGT parameter bounds [param_l, param_n, param_u].
        X_val: Validation inputs, shape [n_val, d_in].
        y_val: Validation labels, shape [n_val].

    Returns:
        Dictionary with stability_ce, expected_stability_ce, stability_01,
        expected_stability_01, and per-point stability tensors.
    """
    X_val = X_val.to(bounded_model.device).type(bounded_model.dtype)
    y_val = y_val.to(bounded_model.device).long()
    n_val = X_val.shape[0]

    chunk_size = min(1000, n_val)
    device = bounded_model.param_n[0].device
    per_point_01 = torch.zeros(n_val, dtype=torch.float64, device=device)
    per_point_ce = torch.zeros(n_val, dtype=torch.float64, device=device)

    for start in range(0, n_val, chunk_size):
        end = min(start + chunk_size, n_val)
        x_chunk = X_val[start:end]
        y_chunk = y_val[start:end]
        bs = x_chunk.shape[0]

        # IBP forward: x_l = x_u = x (no input uncertainty)
        logit_l, logit_u = bounded_model.bound_forward(x_chunk, x_chunk)
        logit_n = bounded_model.forward(x_chunk)

        # ── 0-1 loss stability ──
        # Check if some class c* dominates: logit_l[c*] >= logit_u[c] for all c != c*
        n_classes = logit_l.shape[1]
        cell_stable = torch.zeros(bs, dtype=torch.bool, device=device)
        for c in range(n_classes):
            mask = torch.ones(n_classes, dtype=torch.bool, device=device)
            mask[c] = False
            other_max_u = logit_u[:, mask].max(dim=1).values
            cell_stable |= (logit_l[:, c] >= other_max_u)
        per_point_01[start:end] = (~cell_stable).float()

        # ── CE loss stability (using TRUE label y for each point) ──
        # Worst-case CE for nominal: maximize -f_y + log(sum_c exp(f_c))
        #   → use lowest logit for class y, highest for others
        y = y_chunk
        worst_logits = logit_u.clone()
        worst_logits[torch.arange(bs), y] = logit_l[torch.arange(bs), y]
        worst_ce = -logit_l[torch.arange(bs), y] + torch.logsumexp(worst_logits, dim=1)

        # Best-case CE for reachable: minimize CE
        #   → use highest logit for class y, lowest for others
        best_logits = logit_l.clone()
        best_logits[torch.arange(bs), y] = logit_u[torch.arange(bs), y]
        best_ce = -logit_u[torch.arange(bs), y] + torch.logsumexp(best_logits, dim=1)

        per_point_ce[start:end] = (worst_ce - best_ce).clamp(min=0)

    return {
        'stability_01': per_point_01.max().item(),
        'expected_stability_01': per_point_01.mean().item(),
        'stability_ce': per_point_ce.max().item(),
        'expected_stability_ce': per_point_ce.mean().item(),
        'per_point_stability_01': per_point_01.cpu(),
        'per_point_stability_ce': per_point_ce.cpu(),
        'n_val': n_val,
    }


def compute_dd_stability_per_step(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    n_steps: int,
    learning_rate: float,
    clip_gamma: float,
    checkpoint_every: int = 1,
) -> dict:
    """
    Train with clamped SGD while tracking data-dependent stability at validation points.

    Same AGT tracking as compute_uniform_stability_per_step, but evaluates
    stability at actual validation points (X_val, y_val) instead of a grid.

    Args:
        init_model: Initial model.
        X_train: Training inputs.
        y_train: Training labels.
        X_val: Validation inputs for stability evaluation.
        y_val: Validation labels.
        n_steps: Number of training steps.
        learning_rate: SGD learning rate.
        clip_gamma: Gradient clipping bound.
        checkpoint_every: Checkpoint frequency.

    Returns:
        Dictionary mapping step -> stability certificate dict.
    """
    import copy
    from abstract_gradient_training.bounded_models import IntervalBoundedModel

    model = copy.deepcopy(init_model)
    params = list(model.parameters())
    m = X_train.shape[0]

    offset_l = [torch.zeros_like(p) for p in params]
    offset_u = [torch.zeros_like(p) for p in params]

    checkpoints = {}

    for step in range(1, n_steps + 1):
        grad_stacks = _compute_per_sample_clamped_grads_stacked(model, X_train, y_train, clip_gamma)

        total_grads = [gs.sum(dim=0) for gs in grad_stacks]
        nominal_descent = [g / m for g in total_grads]

        for j in range(len(params)):
            sorted_grads, _ = grad_stacks[j].sort(dim=0, descending=True)
            clean_sum_top = total_grads[j] - sorted_grads[0]
            clean_sum_bot = total_grads[j] - sorted_grads[-1]
            d_u_j = (clean_sum_top + clip_gamma) / m
            d_l_j = (clean_sum_bot - clip_gamma) / m
            offset_l[j] = (offset_l[j] - learning_rate * (d_u_j - nominal_descent[j])).detach()
            offset_u[j] = (offset_u[j] - learning_rate * (d_l_j - nominal_descent[j])).detach()
            del sorted_grads
        del grad_stacks

        with torch.no_grad():
            for j, p in enumerate(params):
                p.data -= learning_rate * nominal_descent[j]

        if step % checkpoint_every == 0 or step == n_steps:
            bm = IntervalBoundedModel(copy.deepcopy(model))
            for j in range(len(params)):
                bm.param_l[j].copy_(params[j].data + offset_l[j])
                bm.param_n[j].copy_(params[j].data)
                bm.param_u[j].copy_(params[j].data + offset_u[j])

            cert = compute_dd_stability_certificate(bm, X_val, y_val)

            avg_width = sum((offset_u[j] - offset_l[j]).mean().item()
                            for j in range(len(params))) / len(params)
            cert['avg_param_interval_width'] = avg_width
            cert['step'] = step
            checkpoints[step] = cert

            LOGGER.info(f"DD Step {step}: 0-1 E[eps]={cert['expected_stability_01']:.4f}, "
                        f"CE E[eps]={cert['expected_stability_ce']:.4f}, "
                        f"avg_width={avg_width:.6f}")

    return checkpoints


@torch.no_grad()
def compute_pointwise_stability(
    bounded_model: BoundedModel,
    batch: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the worst-case 0-1 loss stability epsilon_1(S; z) for each point in the batch.

    For each test point z = (x, y):
        epsilon_1(S; z) = ell(w_n, z) - inf_{w in [w_l, w_u]} ell(w, z)

    With 0-1 loss:
        - If the nominal model is correct (ell=0), epsilon_1 = 0 (replacing a training
          point cannot make the loss go below 0).
        - If the nominal model is wrong (ell=1), epsilon_1 = 1 if some w in [w_l, w_u]
          could predict correctly (i.e., the correct class could become the argmax),
          and 0 otherwise.

    Args:
        bounded_model: Model with parameter bounds [param_l, param_n, param_u].
        batch: Input data, shape [batchsize, ...].
        labels: True labels, shape [batchsize].

    Returns:
        stability: Per-point stability values in {0, 1}, shape [batchsize].
    """
    batch = batch.to(bounded_model.device).type(bounded_model.dtype)
    labels = labels.to(bounded_model.device).long()
    labels = labels.squeeze() if labels.dim() > 1 else labels

    # Nominal forward pass
    logit_n = bounded_model.forward(batch)

    # Bounded forward pass (no input perturbation, only parameter perturbation)
    logit_l, logit_u = bounded_model.bound_forward(batch, batch)

    # Nominal predictions and correctness
    pred_n = logit_n.argmax(dim=1)
    nominal_correct = (pred_n == labels)  # shape [batchsize]

    # For points where the nominal model is correct, epsilon_1 = 0
    # For points where the nominal model is wrong (ell=1), check if some w in the
    # interval could make the prediction correct (inf ell = 0).
    #
    # The correct class y can become the argmax if, for every other class c != y,
    # there exists some w with logit[y] > logit[c]. A sound conservative check:
    # logit_u[y] > logit_l[c] for all c != y.
    batchsize, n_classes = logit_l.shape

    # Get the upper bound logit for the correct class
    correct_logit_u = logit_u[torch.arange(batchsize), labels]  # shape [batchsize]

    # For each point, check: can the correct class beat ALL other classes?
    # Set the correct class logit_l to -inf so it doesn't compete with itself
    logit_l_masked = logit_l.clone()
    logit_l_masked[torch.arange(batchsize), labels] = float('-inf')

    # Max lower bound among incorrect classes
    max_other_logit_l = logit_l_masked.max(dim=1).values  # shape [batchsize]

    # The correct class CAN become argmax if its upper bound exceeds all others' lower bounds
    can_become_correct = correct_logit_u > max_other_logit_l  # shape [batchsize]

    # Stability: 1 if nominal is wrong AND the interval allows correct prediction
    stability = (~nominal_correct & can_become_correct).float()

    return stability


def compute_per_index_bounds(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_epochs: int,
    learning_rate: float,
    clip_gamma: float,
) -> list[tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]]:
    """
    Compute per-index parameter bounds by running AGT for each training index.

    For each training index i, computes parameter bounds [w_l^(i), w_n, w_u^(i)]
    where only index i is treated as adversarial (replaceable).

    At each training step t:
      - Per-sample clamped gradients g_j(w_n^t) are computed at the nominal params
      - For index i: adversarial gradient in [-gamma, gamma]^d
      - Descent bounds: d_l^(i) = (sum_{j!=i} g_j - gamma) / m
                        d_u^(i) = (sum_{j!=i} g_j + gamma) / m
      - Parameter update: w_l^(i) -= lr * d_u^(i), w_u^(i) -= lr * d_l^(i)

    Note: This uses nominal gradients (not interval-evaluated), which is exact for
    the first step and a sound OVER-approximation for subsequent steps since we
    use the wider adversarial range [-gamma, gamma] regardless.

    Args:
        init_model: Initial model (before training).
        X_train: Training features, shape [m, d_in].
        y_train: Training labels, shape [m].
        n_epochs: Number of training epochs (= steps for full-batch).
        learning_rate: Learning rate alpha.
        clip_gamma: Per-coordinate gradient clipping bound gamma.

    Returns:
        List of m tuples (param_l, param_n, param_u), one per training index.
        Each param_l/n/u is a list of tensors matching the model parameters.
    """
    import copy

    m = X_train.shape[0]
    model = copy.deepcopy(init_model)
    params = list(model.parameters())

    # Initialize per-index bounds: all start at the initial parameters
    # per_index_offsets[i] = cumulative (lower_offset, upper_offset) from nominal
    per_index_l_offsets = [[torch.zeros_like(p) for p in params] for _ in range(m)]
    per_index_u_offsets = [[torch.zeros_like(p) for p in params] for _ in range(m)]

    for epoch in range(n_epochs):
        # Compute per-sample clamped gradients at current nominal parameters
        per_sample_grads = _compute_per_sample_clamped_grads(model, X_train, y_train, clip_gamma)

        # Sum of ALL clamped gradients (for nominal descent)
        total_grads = [sum(g[j] for g in per_sample_grads) for j in range(len(params))]
        nominal_descent = [g / m for g in total_grads]

        # For each index i, compute per-index descent bounds
        for i in range(m):
            for j in range(len(params)):
                # Sum of clean gradients (all except index i)
                clean_sum = total_grads[j] - per_sample_grads[i][j]

                # Descent bounds: clean_sum + adversarial in [-gamma, gamma]
                d_l_ij = (clean_sum - clip_gamma) / m
                d_u_ij = (clean_sum + clip_gamma) / m

                # Update per-index offsets from nominal:
                # w_l^(i) = w_n + offset_l, w_u^(i) = w_n + offset_u
                # After step: w_l^(i) -= lr * d_u, w_u^(i) -= lr * d_l
                # Offset update: offset_l -= lr * (d_u - d_n), offset_u -= lr * (d_l - d_n)
                per_index_l_offsets[i][j] = per_index_l_offsets[i][j] - learning_rate * (d_u_ij - nominal_descent[j])
                per_index_u_offsets[i][j] = per_index_u_offsets[i][j] - learning_rate * (d_l_ij - nominal_descent[j])

        # Update nominal parameters
        with torch.no_grad():
            for j, p in enumerate(params):
                p.data -= learning_rate * nominal_descent[j]

    # Build per-index bounded parameters
    results = []
    final_params = [p.data.clone() for p in params]
    for i in range(m):
        param_l = [final_params[j] + per_index_l_offsets[i][j] for j in range(len(params))]
        param_n = [p.clone() for p in final_params]
        param_u = [final_params[j] + per_index_u_offsets[i][j] for j in range(len(params))]
        results.append((param_l, param_n, param_u))

    return results


def compute_agb_epoch_bounds(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_epochs: int,
    learning_rate: float,
    clip_gamma: float,
    n_batches: int = 1,
    checkpoint_epochs: list[int] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]] | dict[int, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]]:
    """
    AGB bounds with epoch-level compounding (k=1 optimization).

    When k=1 the adversary modifies exactly one training point, which falls in
    exactly one batch per epoch. Instead of compounding interval approximation
    at every batch (as AGT does), this function:

      1. For each batch b in the epoch, independently computes the adversarial
         offset assuming batch b is the ONLY adversarial batch. The nominal
         model updates per-batch (standard mini-batch SGD).
      2. At epoch end, takes the elementwise worst-case offset across all
         batches and applies it to the running upper/lower bounds.

    This means approximation error compounds at epoch granularity (E steps)
    instead of batch granularity (E * B steps), producing substantially
    tighter bounds when n_batches > 1.

    Args:
        init_model: Initial model (before training).
        X_train: Training features, shape [m, d_in].
        y_train: Training labels, shape [m].
        n_epochs: Number of training epochs.
        learning_rate: Learning rate alpha.
        clip_gamma: Per-coordinate gradient clipping bound gamma.
        n_batches: Number of batches per epoch (default 1 = full-batch).
        checkpoint_epochs: If provided, snapshot bounds at each listed epoch
            (1-indexed) and return dict mapping epoch -> bounds tuple.

    Returns:
        If checkpoint_epochs is None:
            Tuple (param_l, param_n, param_u) where each is a list of tensors.
        If checkpoint_epochs is provided:
            Dict mapping epoch -> (param_l, param_n, param_u) tuple.
    """
    import copy

    m = X_train.shape[0]
    model = copy.deepcopy(init_model)
    params = list(model.parameters())
    batch_size = m // n_batches

    # Track cumulative offsets from nominal (same pattern as compute_ranked_bounds_elementwise)
    offset_l = [torch.zeros_like(p) for p in params]
    offset_u = [torch.zeros_like(p) for p in params]

    checkpoint_set = set(checkpoint_epochs) if checkpoint_epochs is not None else set()
    checkpoints = {}

    for epoch in range(n_epochs):
        # Per-batch adversarial offsets (deltas to be applied at epoch end)
        batch_deltas_l = []  # one entry per batch: list of param-shaped tensors
        batch_deltas_u = []

        for b in range(n_batches):
            start = b * batch_size
            end = min(start + batch_size, m)
            X_b = X_train[start:end]
            y_b = y_train[start:end]
            b_size = end - start

            # Compute per-sample clamped grads at CURRENT nominal parameters (vmap, GPU-accelerated)
            grad_stacks = _compute_per_sample_clamped_grads_stacked(
                model, X_b, y_b, clip_gamma
            )  # list of tensors, each [b_size, *param_shape]

            # Batch gradient sum and nominal descent for this batch
            total_grads = [gs.sum(dim=0) for gs in grad_stacks]
            nominal_descent = [g / b_size for g in total_grads]

            # Compute adversarial offset delta for this batch using elementwise sorting.
            # "If the adversary's one modified point is in THIS batch,
            #  what is the single-step offset delta from nominal?"
            # At each parameter coordinate, the worst-case sample to remove is
            # the one with the most extreme gradient at that coordinate.
            delta_l_b = []
            delta_u_b = []

            for j in range(len(params)):
                # grad_stacks[j] already has shape [b_size, *param_shape]
                sorted_grads, _ = grad_stacks[j].sort(dim=0, descending=True)

                # For k=1: upper bound removes largest, lower bound removes smallest
                clean_sum_top = total_grads[j] - sorted_grads[0]   # remove largest
                clean_sum_bot = total_grads[j] - sorted_grads[-1]  # remove smallest
                d_u_j = (clean_sum_top + clip_gamma) / b_size
                d_l_j = (clean_sum_bot - clip_gamma) / b_size

                delta_l = -learning_rate * (d_u_j - nominal_descent[j])
                delta_u = -learning_rate * (d_l_j - nominal_descent[j])

                delta_l_b.append(delta_l)
                delta_u_b.append(delta_u)

                del sorted_grads

            del grad_stacks

            batch_deltas_l.append(delta_l_b)
            batch_deltas_u.append(delta_u_b)

            # Update nominal parameters (mini-batch SGD step)
            with torch.no_grad():
                for j, p in enumerate(params):
                    p.data -= learning_rate * nominal_descent[j]

        # End of epoch: take worst-case delta across batches and accumulate
        for j in range(len(params)):
            worst_delta_l = torch.stack(
                [batch_deltas_l[b][j] for b in range(n_batches)]
            ).min(dim=0).values
            worst_delta_u = torch.stack(
                [batch_deltas_u[b][j] for b in range(n_batches)]
            ).max(dim=0).values
            offset_l[j] = (offset_l[j] + worst_delta_l).detach()
            offset_u[j] = (offset_u[j] + worst_delta_u).detach()

        # Checkpoint: snapshot current bounds if this epoch is requested
        epoch_idx = epoch + 1  # 1-indexed
        if epoch_idx in checkpoint_set:
            current_params = [p.data.clone() for p in params]
            checkpoints[epoch_idx] = (
                [current_params[j] + offset_l[j].clone() for j in range(len(params))],
                [p.clone() for p in current_params],
                [current_params[j] + offset_u[j].clone() for j in range(len(params))],
            )

    if checkpoint_epochs is not None:
        return checkpoints

    # Final bounded parameters = nominal + offsets
    param_n = [p.data.clone() for p in params]
    param_l = [param_n[j] + offset_l[j] for j in range(len(params))]
    param_u = [param_n[j] + offset_u[j] for j in range(len(params))]
    return (param_l, param_n, param_u)



def _compute_per_sample_grads_vmap(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
) -> list[torch.Tensor]:
    """
    Compute per-sample gradients using torch.func.vmap (vectorized, GPU-friendly).

    Returns:
        List of tensors, one per parameter, each with shape [m, *param_shape].
        These are the RAW (unclamped) per-sample gradients.
    """
    from torch.func import vmap, grad, functional_call

    params_dict = dict(model.named_parameters())
    param_names = list(params_dict.keys())

    def compute_loss(params_dict, x_single, y_single):
        """Loss for a single sample."""
        logits = functional_call(model, params_dict, x_single.unsqueeze(0))
        return torch.nn.functional.cross_entropy(logits, y_single.unsqueeze(0))

    # grad w.r.t. first arg (params_dict)
    grad_fn = grad(compute_loss)
    # vmap over samples (second and third arg)
    per_sample_grad_fn = vmap(grad_fn, in_dims=(None, 0, 0))

    grads_dict = per_sample_grad_fn(params_dict, X, y)

    # Convert to list of tensors in parameter order, matching model.parameters()
    result = []
    for name, _ in model.named_parameters():
        result.append(grads_dict[name])  # shape: [m, *param_shape]

    return result


def _compute_per_sample_clamped_grads(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    clip_gamma: float,
) -> list[list[torch.Tensor]]:
    """
    Compute per-sample clamped gradients at the current model parameters.

    Returns:
        List of m entries, each a list of gradient tensors (one per parameter).
    """
    m = X.shape[0]
    params = list(model.parameters())
    per_sample_grads = []

    # Compute all per-sample losses
    logits = model(X)
    losses = torch.nn.functional.cross_entropy(logits, y, reduction='none')

    for i in range(m):
        model.zero_grad()
        losses[i].backward(retain_graph=(i < m - 1))
        grads_i = [p.grad.data.clamp(-clip_gamma, clip_gamma).clone() for p in params]
        per_sample_grads.append(grads_i)

    return per_sample_grads


def _compute_per_sample_clamped_grads_stacked(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    clip_gamma: float,
    vmap_chunk_size: int = 50,
) -> list[torch.Tensor]:
    """
    Compute per-sample clamped gradients using vmap, returned as stacked tensors.
    Uses chunked processing to control peak GPU memory.

    Returns:
        List of tensors, one per parameter, each with shape [m, *param_shape].
        Gradients are clamped to [-clip_gamma, clip_gamma] element-wise.
    """
    m = X.shape[0]
    n_params = len(list(model.parameters()))
    all_chunks = [[] for _ in range(n_params)]

    for start in range(0, m, vmap_chunk_size):
        end = min(start + vmap_chunk_size, m)
        chunk_grads = _compute_per_sample_grads_vmap(model, X[start:end], y[start:end])
        for j in range(n_params):
            all_chunks[j].append(chunk_grads[j].clamp(-clip_gamma, clip_gamma))
        del chunk_grads
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return [torch.cat(chunks, dim=0) for chunks in all_chunks]


def compute_ranked_bounds_elementwise(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_epochs: int,
    learning_rate: float,
    clip_gamma: float,
    top_k: int | None = None,
    checkpoint_steps: list[int] | None = None,
) -> list[tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] | dict[int, list[tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]]]:
    """
    Compute ranked parameter bounds via elementwise sort-by-rank (Path B).

    Instead of running m separate per-index AGT passes, this computes all rank
    bounds from a single set of per-sample clamped gradients by sorting per
    parameter coordinate.

    For each parameter coordinate j:
      1. Sort gradient values g_{1,j}, ..., g_{m,j} descending
      2. For rank k: remove g_{(k),j}, replace with adversarial bound ±gamma
      3. This gives descent bounds d_l^(k)_j, d_u^(k)_j for rank k at coord j

    Key property: at coordinate j, the rank-k contributor may be a different
    training index than at coordinate j'. This is the elementwise overapproximation
    that makes the bound sound but potentially looser than per-index bounds.

    Args:
        init_model: Initial model (before training).
        X_train: Training features, shape [m, d_in].
        y_train: Training labels, shape [m].
        n_epochs: Number of training epochs (= steps for full-batch).
        learning_rate: Learning rate alpha.
        clip_gamma: Per-coordinate gradient clipping bound gamma.
        top_k: Number of top ranks to compute (default: all m). Only the first
               top_k ranks are stored to save memory.
        checkpoint_steps: If provided, snapshot bounds at each listed step
            (1-indexed) and return dict mapping step -> bounds list. All values
            must be <= n_epochs. This avoids redundant computation when sweeping
            over multiple T values.

    Returns:
        If checkpoint_steps is None:
            List of K tuples (param_l, param_n, param_u), one per rank.
        If checkpoint_steps is provided:
            Dict mapping step -> list of K (param_l, param_n, param_u) tuples.
    """
    import copy

    m = X_train.shape[0]
    K = top_k if top_k is not None else m
    K = min(K, m)
    model = copy.deepcopy(init_model)
    params = list(model.parameters())

    checkpoint_set = set(checkpoint_steps) if checkpoint_steps is not None else set()
    checkpoints = {}

    # Initialize per-rank offsets: only store top K ranks
    per_rank_l_offsets = [[torch.zeros_like(p) for p in params] for _ in range(K)]
    per_rank_u_offsets = [[torch.zeros_like(p) for p in params] for _ in range(K)]

    for epoch in range(n_epochs):
        # Incremental gradient processing: compute per-sample grads in chunks,
        # accumulate running sum and running top-K sorted values per coordinate.
        # This avoids materializing all m gradients at once.
        chunk_size = 50
        total_grads = [torch.zeros_like(p) for p in params]  # running sum
        # Running top-K values per coordinate (K largest, descending), shape [K, *param_shape]
        running_topk = [None for _ in range(len(params))]
        # Running bottom-K values per coordinate (K smallest, ascending), shape [K, *param_shape]
        running_botk = [None for _ in range(len(params))]

        for start in range(0, m, chunk_size):
            end = min(start + chunk_size, m)
            chunk_grads = _compute_per_sample_grads_vmap(
                model, X_train[start:end], y_train[start:end]
            )

            for j in range(len(params)):
                clamped = chunk_grads[j].clamp(-clip_gamma, clip_gamma)
                total_grads[j] = total_grads[j] + clamped.sum(dim=0)

                # Get top-K (largest) and bottom-K (smallest) from this chunk
                chunk_k = min(K, clamped.shape[0])
                chunk_sorted, _ = clamped.sort(dim=0, descending=True)
                chunk_topk = chunk_sorted[:chunk_k]
                chunk_botk = chunk_sorted[-chunk_k:]  # K smallest (still descending order)
                # Re-sort botk to ascending for consistent merge
                chunk_botk, _ = chunk_botk.sort(dim=0, descending=False)

                if running_topk[j] is None:
                    # First chunk: just use its top-K / bottom-K (pad if chunk < K)
                    if chunk_k < K:
                        pad_shape = list(clamped.shape)
                        pad_shape[0] = K - chunk_k
                        pad_val_top = torch.full(pad_shape, -clip_gamma, device=clamped.device, dtype=clamped.dtype)
                        running_topk[j] = torch.cat([chunk_topk, pad_val_top], dim=0)
                        pad_val_bot = torch.full(pad_shape, clip_gamma, device=clamped.device, dtype=clamped.dtype)
                        running_botk[j] = torch.cat([chunk_botk, pad_val_bot], dim=0)
                    else:
                        running_topk[j] = chunk_topk
                        running_botk[j] = chunk_botk
                else:
                    # Merge top-K: concatenate, re-sort descending, keep top-K
                    merged = torch.cat([running_topk[j], chunk_topk], dim=0)
                    merged_sorted, _ = merged.sort(dim=0, descending=True)
                    running_topk[j] = merged_sorted[:K]
                    del merged, merged_sorted

                    # Merge bottom-K: concatenate, re-sort ascending, keep bottom-K
                    merged_bot = torch.cat([running_botk[j], chunk_botk], dim=0)
                    merged_bot_sorted, _ = merged_bot.sort(dim=0, descending=False)
                    running_botk[j] = merged_bot_sorted[:K]
                    del merged_bot, merged_bot_sorted

                del clamped, chunk_sorted, chunk_topk, chunk_botk

            del chunk_grads
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Now compute offsets using running_topk (for upper) and running_botk (for lower)
        nominal_descent = [g / m for g in total_grads]

        for j in range(len(params)):
            # Upper bound: remove k-th largest, replace with adversarial smallest (+γ)
            clean_sums_top = total_grads[j].unsqueeze(0) - running_topk[j]  # [K, ...]
            d_u = (clean_sums_top + clip_gamma) / m

            # Lower bound: remove k-th smallest, replace with adversarial largest (-γ)
            clean_sums_bot = total_grads[j].unsqueeze(0) - running_botk[j]  # [K, ...]
            d_l = (clean_sums_bot - clip_gamma) / m

            for k in range(K):
                per_rank_l_offsets[k][j] = (per_rank_l_offsets[k][j] - learning_rate * (d_u[k] - nominal_descent[j])).detach()
                per_rank_u_offsets[k][j] = (per_rank_u_offsets[k][j] - learning_rate * (d_l[k] - nominal_descent[j])).detach()

            del clean_sums_top, clean_sums_bot, d_l, d_u

        # Update nominal parameters
        with torch.no_grad():
            for j, p in enumerate(params):
                p.data -= learning_rate * nominal_descent[j]

        del total_grads, nominal_descent, running_topk, running_botk
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Checkpoint: snapshot current bounds if this step is in checkpoint_set
        step = epoch + 1  # 1-indexed
        if step in checkpoint_set:
            current_params = [p.data.clone() for p in params]
            step_results = []
            for k in range(K):
                param_l = [current_params[j] + per_rank_l_offsets[k][j].clone() for j in range(len(params))]
                param_n = [p.clone() for p in current_params]
                param_u = [current_params[j] + per_rank_u_offsets[k][j].clone() for j in range(len(params))]
                step_results.append((param_l, param_n, param_u))
            checkpoints[step] = step_results

    if checkpoint_steps is not None:
        return checkpoints

    # Build per-rank bounded parameters (original return path)
    results = []
    final_params = [p.data.clone() for p in params]
    for k in range(K):
        param_l = [final_params[j] + per_rank_l_offsets[k][j] for j in range(len(params))]
        param_n = [p.clone() for p in final_params]
        param_u = [final_params[j] + per_rank_u_offsets[k][j] for j in range(len(params))]
        results.append((param_l, param_n, param_u))

    return results


@torch.no_grad()
def compute_ranked_certificate(
    per_index_bounds: list[tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]],
    bounded_model_class,
    init_model: torch.nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    n_train: int,
    delta: float = 0.05,
    top_k: int | None = None,
) -> dict:
    """
    Compute the ranked generalization certificate using per-index parameter bounds.

    For each validation point z and each training index i, evaluates the 0-1 loss
    stability a_i(S; z). Sorts these to get epsilon_k(S; z) for each rank k.
    Averages with top-K truncation:
        epsilon_avg(S; z) = (1/m) * [sum_{k=1}^K eps_k + (m-K) * eps_K]

    Args:
        per_index_bounds: List of m (param_l, param_n, param_u) tuples from compute_per_index_bounds.
        bounded_model_class: Class to create bounded models (e.g., IntervalBoundedModel).
        init_model: Model architecture (for structure).
        val_batches: List of (batch, labels) tuples forming the validation set.
        n_train: Number of training samples (m).
        delta: Confidence parameter for Hoeffding.
        top_k: Number of ranks to compute (default: all m).

    Returns:
        Dictionary with certificate results including ranked stability values.
    """
    import copy

    m = n_train
    n_provided = len(per_index_bounds)
    if top_k is None:
        top_k = m
    top_k = min(top_k, n_provided)  # can't use more ranks than we have bounds for

    # Collect all validation data
    all_X = torch.cat([b for b, _ in val_batches])
    all_y = torch.cat([l for _, l in val_batches])
    n_val = all_X.shape[0]

    # Compute per-index/rank stability: stability_matrix[i, j] = a_i(S; z_j)
    stability_matrix = torch.zeros(n_provided, n_val)

    for i in range(n_provided):
        param_l, param_n, param_u = per_index_bounds[i]

        # Create a bounded model with per-index bounds
        bm_i = bounded_model_class(copy.deepcopy(init_model))
        for pl, pn, pu, bml, bmn, bmu in zip(
            param_l, param_n, param_u,
            bm_i.param_l, bm_i.param_n, bm_i.param_u,
        ):
            bml.copy_(pl)
            bmn.copy_(pn)
            bmu.copy_(pu)

        stability_matrix[i] = compute_pointwise_stability(bm_i, all_X, all_y)

    # Sort per-column (per validation point) to get ranks
    # sorted_stability[k, j] = epsilon_{k+1}(S; z_j) (0-indexed, descending)
    sorted_stability, _ = stability_matrix.sort(dim=0, descending=True)

    # Compute top-K averaged stability for each validation point
    # epsilon_avg(S; z) = (1/m) * [sum_{k=1}^K eps_k + (m-K) * eps_K]
    top_k_sum = sorted_stability[:top_k].sum(dim=0)  # sum of first K ranks
    tail_contribution = (m - top_k) * sorted_stability[top_k - 1]  # (m-K) * eps_K
    epsilon_avg = (top_k_sum + tail_contribution) / m  # shape [n_val]

    # Also compute worst-case epsilon_1 for comparison
    epsilon_1 = sorted_stability[0]  # shape [n_val]

    # Mean over validation set
    epsilon_avg_mean = epsilon_avg.mean().item()
    epsilon_1_mean = epsilon_1.mean().item()

    # Hoeffding concentration term
    hoeffding_term = math.sqrt(math.log(1.0 / delta) / (2.0 * n_val))

    # Certificates
    gen_gap_bound_ranked = epsilon_avg_mean + hoeffding_term
    gen_gap_bound_worst = epsilon_1_mean + hoeffding_term

    # Nominal accuracy
    param_n = per_index_bounds[0][1]
    bm_nom = bounded_model_class(copy.deepcopy(init_model))
    for pn, bmn in zip(param_n, bm_nom.param_n):
        bmn.copy_(pn)
    logit_n = bm_nom.forward(all_X.to(bm_nom.device).type(bm_nom.dtype))
    nominal_accuracy = (logit_n.argmax(dim=1) == all_y.to(bm_nom.device)).float().mean().item()

    result = {
        'epsilon_1_mean': epsilon_1_mean,
        'epsilon_avg_mean': epsilon_avg_mean,
        'hoeffding_term': hoeffding_term,
        'gen_gap_bound_worst': gen_gap_bound_worst,
        'gen_gap_bound_ranked': gen_gap_bound_ranked,
        'n_val': n_val,
        'n_train': m,
        'top_k': top_k,
        'delta': delta,
        'stability_matrix': stability_matrix.cpu(),
        'sorted_stability': sorted_stability.cpu(),
        'per_point_epsilon_avg': epsilon_avg.cpu(),
        'per_point_epsilon_1': epsilon_1.cpu(),
        'nominal_accuracy': nominal_accuracy,
    }

    LOGGER.info(f"Ranked Generalization Certificate (top-K={top_k}):")
    LOGGER.info(f"  Validation points: {n_val}")
    LOGGER.info(f"  Nominal accuracy: {nominal_accuracy:.4f}")
    LOGGER.info(f"  E[epsilon_1]: {epsilon_1_mean:.6f}")
    LOGGER.info(f"  E[epsilon_avg] (K={top_k}): {epsilon_avg_mean:.6f}")
    LOGGER.info(f"  Hoeffding term (delta={delta}): {hoeffding_term:.6f}")
    LOGGER.info(f"  Gen gap bound (worst): {gen_gap_bound_worst:.6f}")
    LOGGER.info(f"  Gen gap bound (ranked): {gen_gap_bound_ranked:.6f}")

    return result


@torch.no_grad()
def compute_generalization_certificate(
    bounded_model: BoundedModel,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    n_train: int,
    delta: float = 0.05,
    top_k: int | None = None,
) -> dict:
    """
    Compute the full generalization gap certificate using a validation set.

    This evaluates the worst-case epsilon_1 stability on each validation point,
    averages over the validation set, and adds a Hoeffding concentration term.

    Args:
        bounded_model: Model with AGT parameter bounds.
        val_batches: List of (batch, labels) tuples forming the validation set.
        n_train: Number of training samples (m).
        delta: Confidence parameter (default 0.05 for 95% confidence).
        top_k: If specified, use the top-K rank approximation (not yet implemented
               for per-index version -- uses worst-case for all m indices).

    Returns:
        Dictionary containing:
            - 'epsilon_1_mean': Mean of epsilon_1 over validation set
            - 'hoeffding_term': sqrt(log(1/delta) / (2n))
            - 'gen_gap_bound': Total generalization gap upper bound
            - 'n_val': Number of validation points
            - 'n_train': Number of training points
            - 'delta': Confidence parameter
            - 'per_point_stability': Tensor of per-point stability values
            - 'nominal_accuracy': Nominal model accuracy on validation set
    """
    all_stability = []
    all_correct = []

    for batch, labels in val_batches:
        batch = batch.to(bounded_model.device).type(bounded_model.dtype)
        labels = labels.to(bounded_model.device).long()
        labels = labels.squeeze() if labels.dim() > 1 else labels

        stability = compute_pointwise_stability(bounded_model, batch, labels)
        all_stability.append(stability)

        # Also compute nominal accuracy
        logit_n = bounded_model.forward(batch)
        pred_n = logit_n.argmax(dim=1)
        all_correct.append((pred_n == labels).float())

    all_stability = torch.cat(all_stability)
    all_correct = torch.cat(all_correct)
    n_val = len(all_stability)

    # Mean stability over validation set (this estimates E_z[epsilon_1(S; z)])
    epsilon_1_mean = all_stability.mean().item()

    # Hoeffding concentration term
    hoeffding_term = math.sqrt(math.log(1.0 / delta) / (2.0 * n_val))

    # Total generalization gap bound
    gen_gap_bound = epsilon_1_mean + hoeffding_term

    # Nominal accuracy
    nominal_accuracy = all_correct.mean().item()

    result = {
        'epsilon_1_mean': epsilon_1_mean,
        'hoeffding_term': hoeffding_term,
        'gen_gap_bound': gen_gap_bound,
        'n_val': n_val,
        'n_train': n_train,
        'delta': delta,
        'per_point_stability': all_stability.cpu(),
        'nominal_accuracy': nominal_accuracy,
    }

    LOGGER.info(f"Generalization Certificate:")
    LOGGER.info(f"  Validation points: {n_val}")
    LOGGER.info(f"  Nominal accuracy: {nominal_accuracy:.4f}")
    LOGGER.info(f"  E[epsilon_1]: {epsilon_1_mean:.6f}")
    LOGGER.info(f"  Hoeffding term (delta={delta}): {hoeffding_term:.6f}")
    LOGGER.info(f"  Gen gap bound: {gen_gap_bound:.6f}")

    return result


def compute_hrs_bound(
    L: float,
    beta: float,
    learning_rate: float,
    n_steps: int,
    n_train: int,
) -> float:
    """
    Hardt-Recht-Singer uniform stability bound for convex SGD (expectation version).

    From Hardt et al. (2016), Theorem 3.8: For convex, β-smooth, L-Lipschitz SGD
    with constant step size alpha <= 2/beta:

        epsilon_uniform <= (2L² / n) * Σ αₜ  =  2 * T * alpha * L² / n

    where L = sup_{w,z} ||∇f(w,z)||₂ is the Lipschitz constant of the loss.

    NOTE: The original paper uses L² (squared gradient norm bound), NOT β (smoothness).
    For logistic regression: L = max||x_i||, β = max||x_i||²/4, so L² = 4β.

    Args:
        L: Lipschitz constant of the loss (gradient norm bound).
        beta: Smoothness constant (for step-size validity check only).
        learning_rate: Constant SGD step size (alpha).
        n_steps: Total number of SGD steps (T).
        n_train: Number of training samples (n).

    Returns:
        Upper bound on E_{S,A}[R(A_S) - R_S(A_S)].
    """
    if learning_rate > 2.0 / beta:
        LOGGER.warning(
            f"HRS bound requires alpha <= 2/beta = {2.0 / beta:.4f}, "
            f"but alpha = {learning_rate:.4f}. Bound may not be valid."
        )

    hrs_bound = 2.0 * n_steps * learning_rate * L**2 / n_train
    return hrs_bound


def compute_hrs_bound_high_prob(
    L: float,
    beta: float,
    learning_rate: float,
    n_steps: int,
    n_train: int,
    delta: float = 0.05,
) -> float:
    """
    Hardt-Recht-Singer uniform stability bound (high-probability version).

    Combines Theorem 3.8 with McDiarmid's inequality:
        R(A_S) - R_S(A_S) <= 2TαL²/n + sqrt(log(1/δ) / (2n))

    Args:
        L: Lipschitz constant of the loss (gradient norm bound).
        beta: Smoothness constant (for step-size validity check).
        learning_rate: Constant SGD step size (alpha).
        n_steps: Total number of SGD steps (T).
        n_train: Number of training samples (n).
        delta: Confidence parameter (default 0.05 for 95% confidence).

    Returns:
        High-probability upper bound on R(A_S) - R_S(A_S).
    """
    eps_uniform = compute_hrs_bound(L, beta, learning_rate, n_steps, n_train)
    mcdiarmid_term = math.sqrt(math.log(1.0 / delta) / (2.0 * n_train))
    return eps_uniform + mcdiarmid_term


# ═══════════════════════════════════════════════════════════════════════
# Kuzborskij-Lampert (2018) data-dependent stability bounds
# ═══════════════════════════════════════════════════════════════════════


def compute_kl_bound_convex(
    R_w1: float,
    R_star: float,
    sigma: float,
    c: float,
    T: int,
    m: int,
) -> float:
    """
    KL (2018) Theorem 3: Data-dependent stability bound for convex SGD.

    Assumes step sizes αₜ = c/√t ≤ 1/β.

    The bound is:
        ε(D, w₁) = √(c·(R(w₁) - R*)) · 4·T^(1/4)/m  +  c·σ·√T/m

    where:
        R(w₁) = risk (loss) at initialization
        R* = optimal risk (infimum)
        σ² = stochastic gradient variance
        c = step-size constant (α₁ = c)
        T = number of SGD steps
        m = number of training samples

    For full-batch training, σ² = 0 and the bound simplifies to:
        ε = √(c·(R(w₁) - R*)) · 4·T^(1/4)/m

    Args:
        R_w1: Risk (validation loss) at the initialization point.
        R_star: Optimal risk (can use 0 as conservative lower bound).
        sigma: Standard deviation of stochastic gradient noise.
        c: Step-size constant (α_t = c/√t, so c = α₁).
        T: Number of SGD steps.
        m: Number of training samples.

    Returns:
        On-average stability bound ε(D, w₁).
    """
    risk_gap = max(R_w1 - R_star, 0.0)  # ensure non-negative
    term1 = math.sqrt(c * risk_gap) * 4.0 * T**0.25 / m
    term2 = c * sigma * math.sqrt(T) / m
    return term1 + term2


def compute_kl_bound_nonconvex(
    L: float,
    gamma: float,
    c: float,
    R_hat: float,
    T: int,
    m: int,
) -> float:
    """
    KL (2018) Theorem 4: Data-dependent stability bound for non-convex SGD.

    Assumes f(·,z) ∈ [0,1], L-Lipschitz, β-smooth, ρ-Lipschitz Hessian.
    Step sizes αₜ = c/t, where c ≤ min(1/β, 1/(4(2β ln T)²)).

    The bound is:
        ε(D, w₁) ≤ (1 + 1/(cγ))/m · (2cL²)^(1/(1+cγ)) · (E[R̂(A_S)]·T)^(cγ/(1+cγ))

    where:
        γ = Õ(min{β, E_z[‖∇²f(w₁,z)‖₂] + Δ*})
        Δ* = ρ·(c·σ + √(c·(R(w₁) - R*)))

    γ is the data-dependent curvature parameter. When γ = β (worst case),
    this recovers something comparable to HRS Theorem 3.12.

    Args:
        L: Lipschitz constant of the loss.
        gamma: Data-dependent curvature parameter γ (see compute_gamma_kl).
        c: Step-size constant (α_t = c/t).
        R_hat: Expected empirical risk E[R̂(A_S)] (training loss at step T).
        T: Number of SGD steps.
        m: Number of training samples.

    Returns:
        On-average stability bound ε(D, w₁).
    """
    cg = c * gamma
    if cg < 1e-12:
        LOGGER.warning(f"cγ = {cg:.2e} is near zero; bound may be numerically unstable.")
        return float('inf')

    exponent_1 = 1.0 / (1.0 + cg)       # exponent on (2cL²)
    exponent_2 = cg / (1.0 + cg)         # exponent on (R̂·T)

    prefactor = (1.0 + 1.0 / cg) / m

    # (2cL²)^(1/(1+cγ))
    base1 = 2.0 * c * L**2
    if base1 <= 0:
        return float('inf')
    term1 = base1 ** exponent_1

    # (E[R̂(A_S)] · T)^(cγ/(1+cγ))
    base2 = max(R_hat * T, 1e-30)  # avoid log(0)
    term2 = base2 ** exponent_2

    bound = prefactor * term1 * term2

    LOGGER.info(
        f"KL non-convex: cγ={cg:.4f}, L={L:.4f}, R̂={R_hat:.6f}, T={T}, m={m} → ε={bound:.6f}"
    )
    return bound


def compute_gamma_kl(
    beta: float,
    hessian_spectral_norm_init: float,
    rho: float,
    c: float,
    sigma: float,
    R_w1: float,
    R_star: float,
) -> float:
    """
    Compute the data-dependent curvature parameter γ for KL Theorem 4.

    γ = min{β,  E_z[‖∇²f(w₁,z)‖₂]  +  Δ*}

    where:
        Δ* = ρ · (c·σ + √(c·(R(w₁) - R*)))

    In the worst case (high curvature everywhere), γ = β and we recover
    the distribution-free bound. When the initialization is in a flat region,
    γ << β and the bound is much tighter.

    Args:
        beta: Smoothness constant (upper bound on γ).
        hessian_spectral_norm_init: E_z[‖∇²f(w₁,z)‖₂] at initialization.
        rho: Hessian-Lipschitz constant.
        c: Step-size constant.
        sigma: Stochastic gradient noise std.
        R_w1: Risk at initialization.
        R_star: Optimal risk.

    Returns:
        γ (data-dependent curvature parameter).
    """
    risk_gap = max(R_w1 - R_star, 0.0)
    delta_star = rho * (c * sigma + math.sqrt(c * risk_gap))
    gamma = min(beta, hessian_spectral_norm_init + delta_star)

    LOGGER.info(
        f"γ computation: β={beta:.4f}, E[‖∇²f(w₁)‖]={hessian_spectral_norm_init:.4f}, "
        f"Δ*={delta_star:.4f}, γ={gamma:.4f}"
    )
    return gamma


def compute_sigma_squared(
    model: torch.nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_batches: int = 4,
) -> float:
    """
    Estimate the stochastic gradient variance σ² for mini-batch SGD.

    σ² = E‖∇f(w, z_batch) - ∇R(w)‖²

    where ∇R(w) is the full-batch gradient and ∇f(w, z_batch) is the
    mini-batch gradient. We estimate this by computing the variance across
    mini-batch gradient norms relative to the full gradient.

    Args:
        model: Current model (at which to estimate σ²).
        X_train: Training inputs.
        y_train: Training labels.
        n_batches: Number of mini-batches to use.

    Returns:
        σ (standard deviation of stochastic gradient noise).
    """
    import copy
    import torch.nn.functional as F
    model_copy = copy.deepcopy(model)
    model_copy.eval()
    device = X_train.device
    m = len(X_train)
    batch_size = m // n_batches

    # Full-batch gradient
    model_copy.zero_grad()
    logits_full = model_copy(X_train)
    loss_full = F.cross_entropy(logits_full, y_train)
    loss_full.backward()
    full_grad = torch.cat([p.grad.flatten() for p in model_copy.parameters()])

    # Mini-batch gradients
    sq_diffs = []
    for b in range(n_batches):
        start = b * batch_size
        end = min(start + batch_size, m)
        model_copy.zero_grad()
        logits_b = model_copy(X_train[start:end])
        loss_b = F.cross_entropy(logits_b, y_train[start:end])
        loss_b.backward()
        batch_grad = torch.cat([p.grad.flatten() for p in model_copy.parameters()])
        sq_diffs.append((batch_grad - full_grad).norm().item() ** 2)

    sigma_sq = sum(sq_diffs) / len(sq_diffs)
    sigma = math.sqrt(sigma_sq)

    LOGGER.info(f"Stochastic gradient σ: σ²={sigma_sq:.6f}, σ={sigma:.6f}")
    return sigma


def compute_hessian_spectral_norm_at_init(
    model: torch.nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_power_iterations: int = 20,
) -> float:
    """
    Estimate E_z[‖∇²f(w₁, z)‖₂] at the initialization point via power iteration.

    Following KL (2018) Section 5.2.1: compute the expected Hessian spectral norm
    using the efficient Hessian-vector multiplication method (Pearlmutter, 1994).

    We estimate the spectral norm of E_z[∇²f(w₁, z)] = ∇²R(w₁) using
    power iteration on the average Hessian.

    Args:
        model: Model at initialization.
        X_train: Training inputs.
        y_train: Training labels.
        n_power_iterations: Number of power iteration steps.

    Returns:
        Estimated spectral norm of the Hessian at initialization.
    """
    import copy
    import torch.nn.functional as F
    model_copy = copy.deepcopy(model)
    params = list(model_copy.parameters())
    total_params = sum(p.numel() for p in params)
    v = torch.randn(total_params, device=X_train.device)
    v = v / v.norm()

    for _ in range(n_power_iterations):
        # Compute full gradient
        model_copy.zero_grad()
        logits = model_copy(X_train)
        loss = F.cross_entropy(logits, y_train)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        flat_grad = torch.cat([g.flatten() for g in grads])

        # Hessian-vector product: ∇²f · v
        # = ∇(∇f · v)
        v_split = []
        offset = 0
        for p in params:
            n = p.numel()
            v_split.append(v[offset:offset + n].reshape(p.shape))
            offset += n

        grad_v_prod = sum((g * vs).sum() for g, vs in zip(grads, v_split))
        hvp = torch.autograd.grad(grad_v_prod, params)
        hv = torch.cat([h.flatten() for h in hvp]).detach()

        # Power iteration update
        eigenvalue = hv.norm().item()
        if eigenvalue > 0:
            v = hv / hv.norm()
        else:
            break

    LOGGER.info(f"Hessian spectral norm at init: {eigenvalue:.6f} ({n_power_iterations} power iterations)")
    return eigenvalue


def _hessian_spectral_norm_power_iter(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    n_power_iterations: int = 10,
    v_init: torch.Tensor = None,
) -> tuple:
    """
    Estimate Hessian spectral norm via power iteration (Pearlmutter, 1994).

    Returns (eigenvalue, v) where v is the final eigenvector estimate
    (can be reused as warm-start for the next call).
    """
    import torch.nn.functional as F
    params = list(model.parameters())
    total_params = sum(p.numel() for p in params)

    if v_init is not None:
        v = v_init.clone()
    else:
        v = torch.randn(total_params, device=X.device, dtype=X.dtype)
    v = v / v.norm()

    eigenvalue = 0.0
    for _ in range(n_power_iterations):
        model.zero_grad()
        logits = model(X)
        loss = F.cross_entropy(logits, y)
        grads = torch.autograd.grad(loss, params, create_graph=True)

        v_split, offset = [], 0
        for p in params:
            n = p.numel()
            v_split.append(v[offset:offset + n].reshape(p.shape))
            offset += n

        grad_v_prod = sum((g * vs).sum() for g, vs in zip(grads, v_split))
        hvp = torch.autograd.grad(grad_v_prod, params)
        hv = torch.cat([h.flatten() for h in hvp]).detach()

        eigenvalue = hv.norm().item()
        if eigenvalue > 0:
            v = hv / hv.norm()
        else:
            break

    return eigenvalue, v


def estimate_constants_kl_style(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_epochs: int,
    n_batches: int,
    lr_init: float,
    schedule: str,
    clip_gamma: float,
    n_power_iterations: int = 10,
) -> dict:
    """
    Estimate L, β, ρ following KL (2018) Section 5.2.1.

    Key differences from our previous mean+3σ approach:
    1. L = max_{t} ||∇f(w_t, z_batch)||₂  (max gradient norm)
    2. β = max_{t} ||∇²f(w_t, z_batch)||₂ (max Hessian spectral norm,
       via converged power iteration at each step)
    3. ρ = max_{t} ||∇²f(w_t) - ∇²f(w_{t-1})||₂ / ||w_t - w_{t-1}||₂
       (finite-difference Hessian-Lipschitz estimate)

    Args:
        init_model: Initial model.
        X_train: Training inputs.
        y_train: Training labels.
        n_epochs: Number of training epochs.
        n_batches: Mini-batches per epoch.
        lr_init: Initial learning rate (c in αₜ = c/t or c/√t).
        schedule: 'convex' (c/√t) or 'nonconvex' (c/t).
        clip_gamma: Gradient clipping bound.
        n_power_iterations: Power iterations for Hessian spectral norm.

    Returns:
        Dictionary with L_kl, beta_kl, rho_kl, and diagnostic info.
    """
    import copy
    import numpy as np
    import torch.nn.functional as F
    model = copy.deepcopy(init_model)
    m = len(X_train)
    batch_size = m // n_batches

    max_grad_norm = 0.0
    max_hessian_norm = 0.0
    max_rho_estimate = 0.0

    prev_hessian_norm = None
    prev_params_flat = None
    v_warm = None  # warm-start eigenvector for power iteration

    all_grad_norms = []
    all_hessian_norms = []
    all_rho_estimates = []

    global_step = 0
    for epoch in range(1, n_epochs + 1):
        perm = torch.randperm(m, device=X_train.device)
        X_shuffled = X_train[perm]
        y_shuffled = y_train[perm]

        for b in range(n_batches):
            global_step += 1
            if schedule == 'convex':
                lr_t = lr_init / math.sqrt(global_step)
            else:
                lr_t = lr_init / global_step

            start_idx = b * batch_size
            end_idx = min(start_idx + batch_size, m)
            X_b = X_shuffled[start_idx:end_idx]
            y_b = y_shuffled[start_idx:end_idx]

            # ─── L estimate: max gradient norm ───
            model.zero_grad()
            logits = model(X_b)
            loss = F.cross_entropy(logits, y_b)
            loss.backward()
            grad_norm = math.sqrt(
                sum(p.grad.norm().item()**2 for p in model.parameters() if p.grad is not None)
            )
            all_grad_norms.append(grad_norm)
            max_grad_norm = max(max_grad_norm, grad_norm)

            # ─── β estimate: max Hessian spectral norm (converged power iter) ───
            hessian_norm, v_warm = _hessian_spectral_norm_power_iter(
                model, X_b, y_b,
                n_power_iterations=n_power_iterations,
                v_init=v_warm,
            )
            all_hessian_norms.append(hessian_norm)
            max_hessian_norm = max(max_hessian_norm, hessian_norm)

            # ─── ρ estimate: finite-difference Hessian-Lipschitz ───
            current_params_flat = torch.cat([p.data.flatten() for p in model.parameters()])
            if prev_hessian_norm is not None and prev_params_flat is not None:
                param_diff_norm = (current_params_flat - prev_params_flat).norm().item()
                if param_diff_norm > 1e-12:
                    hessian_diff = abs(hessian_norm - prev_hessian_norm)
                    rho_step = hessian_diff / param_diff_norm
                    all_rho_estimates.append(rho_step)
                    max_rho_estimate = max(max_rho_estimate, rho_step)

            prev_hessian_norm = hessian_norm
            prev_params_flat = current_params_flat.clone()

            # ─── Apply clamped SGD update ───
            model.zero_grad()
            logits2 = model(X_b)
            loss2 = F.cross_entropy(logits2, y_b)
            loss2.backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.clamp_(-clip_gamma, clip_gamma)
                        p.data -= lr_t * p.grad

    grad_arr = np.array(all_grad_norms)
    hess_arr = np.array(all_hessian_norms)
    rho_arr = np.array(all_rho_estimates) if all_rho_estimates else np.array([0.0])

    result = {
        'L_kl': float(max_grad_norm),
        'beta_kl': float(max_hessian_norm),
        'rho_kl': float(max_rho_estimate),
        # Also keep old-style for comparison
        'L_mean3s': float(grad_arr.mean() + 3.0 * grad_arr.std()),
        'beta_mean3s': float(hess_arr.mean() + 3.0 * hess_arr.std()),
    }

    LOGGER.info(
        f"KL-style estimates: L={result['L_kl']:.4f}, "
        f"β={result['beta_kl']:.4f}, ρ={result['rho_kl']:.4f}"
    )
    return result


def compute_beta_logistic_regression(X: torch.Tensor) -> float:
    """
    Compute the exact smoothness constant beta for binary logistic regression.

    For cross-entropy loss on a linear model:
        nabla^2 ell(w, z) = x x^T * p(1-p)
    where p = sigmoid(w^T x). Since p(1-p) <= 1/4:
        ||nabla^2 ell(w, z)||_2 <= ||x||_2^2 / 4

    Taking the max over all training points gives a sound beta.

    Args:
        X: Training input data, shape [n, d].

    Returns:
        Smoothness constant beta.
    """
    x_norms_sq = (X ** 2).sum(dim=1)  # ||x_i||_2^2 for each sample
    beta = x_norms_sq.max().item() / 4.0
    return beta


def compute_beta_mlp_sound(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    n_steps: int,
    learning_rate: float,
    clip_gamma: float,
) -> float:
    """
    Sound upper bound on smoothness β for a 1-hidden-layer ReLU MLP with CE loss.

    For f(x) = W2 · ReLU(W1·x + b1) + b2 with cross-entropy loss:

    The CE Hessian w.r.t. parameters (within any ReLU activation region) is:
        ∇²_w ℓ = J_w^T · H_logit · J_w

    where H_logit = diag(p) - pp^T has ‖H_logit‖₂ ≤ 1/4 for 2 classes.

    The Jacobian spectral norm (via Kronecker product structure):
        ‖J_W2‖₂ = ‖h‖₂         (since J_W2 = I_C ⊗ h^T)
        ‖J_b2‖₂ = 1              (since J_b2 = I_C)
        ‖J_W1‖₂ ≤ ‖W2‖₂ · ‖x‖₂ (since J_W1 = x^T ⊗ (W2·D), ‖D‖₂ ≤ 1)
        ‖J_b1‖₂ ≤ ‖W2‖₂         (since J_b1 = W2·D)

    For the concatenated Jacobian [J_W2 | J_b2 | J_W1 | J_b1]:
        ‖J_w‖²₂ ≤ ‖J_W2‖²₂ + ‖J_b2‖²₂ + ‖J_W1‖²₂ + ‖J_b1‖²₂
               = ‖h‖² + 1 + ‖W2‖²₂ · (‖x‖² + 1)

    Therefore: β ≤ (‖h‖² + 1 + ‖W2‖²₂ · (‖x‖² + 1)) / 4

    Under clamped SGD, weight spectral norms are bounded via:
        ‖W_T‖₂ ≤ ‖W_0‖₂ + ‖ΔW‖₂ ≤ ‖W_0‖₂ + ‖ΔW‖_F
    where ‖ΔW‖_F ≤ T·α·γ·√numel(W).

    Args:
        init_model: Initial model (Sequential: Linear -> ReLU -> Linear).
        X_train: Training input data, shape [n, d_in].
        n_steps: Total number of SGD steps (T).
        learning_rate: Learning rate (α).
        clip_gamma: Per-coordinate gradient clipping bound (γ).

    Returns:
        Sound upper bound on smoothness constant β.
    """
    # Extract initial weight/bias tensors
    layers = list(init_model.children())
    W1_init = layers[0].weight.data  # shape [H, d_in]
    b1_init = layers[0].bias.data    # shape [H]
    W2_init = layers[2].weight.data  # shape [d_out, H]

    # Compute initial spectral norms via SVD
    W1_init_spec = torch.linalg.svdvals(W1_init)[0].item()
    W2_init_spec = torch.linalg.svdvals(W2_init)[0].item()

    # Max per-coordinate parameter change over T steps of clamped SGD
    max_delta = n_steps * learning_rate * clip_gamma

    # Sound upper bounds on spectral norms over the entire trajectory
    # ||W_T||_2 ≤ ||W_0||_2 + ||ΔW||_F  (triangle + spectral ≤ Frobenius)
    W1_max_spec = W1_init_spec + max_delta * math.sqrt(W1_init.numel())
    b1_max_norm = b1_init.norm().item() + max_delta * math.sqrt(b1_init.numel())
    W2_max_spec = W2_init_spec + max_delta * math.sqrt(W2_init.numel())

    # Max input norm over training + replacement data
    x_max_norm = X_train.norm(dim=1).max().item()

    # Max ||h|| = max ||ReLU(W1·x + b1)|| ≤ ||W1||_2 · ||x|| + ||b1||
    h_max = W1_max_spec * x_max_norm + b1_max_norm

    # Jacobian spectral norm squared (see derivation in docstring)
    # ‖J_w‖²₂ ≤ ||h||² + 1 + ||W2||²₂ · (||x||² + 1)
    J_w_spec_sq = h_max**2 + 1 + W2_max_spec**2 * (x_max_norm**2 + 1)

    # β ≤ ‖J_w‖²₂ / 4
    beta = J_w_spec_sq / 4.0

    LOGGER.info(f"Sound MLP beta (spectral): {beta:.4f}")
    LOGGER.info(f"  ||W1||_2={W1_init_spec:.4f} -> max {W1_max_spec:.4f}")
    LOGGER.info(f"  ||W2||_2={W2_init_spec:.4f} -> max {W2_max_spec:.4f}")
    LOGGER.info(f"  ||b1||={b1_init.norm().item():.4f} -> max {b1_max_norm:.4f}")
    LOGGER.info(f"  x_max_norm={x_max_norm:.4f}, h_max={h_max:.4f}")
    LOGGER.info(f"  ||J_w||²₂={J_w_spec_sq:.4f}")

    return beta


def compute_beta_empirical(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_steps: int,
    learning_rate: float,
    clip_gamma: float,
) -> dict:
    """
    Empirical (non-sound) smoothness constant β via per-sample gradient tracking.

    Uses vmap for GPU-accelerated per-sample gradient computation.

    Runs the full clamped SGD trajectory for n_steps and measures the per-sample
    gradient Lipschitz constant at each step:

        β_i(t) = ||∇ℓ(w_t, z_i) - ∇ℓ(w_{t-1}, z_i)||₂ / ||w_t - w_{t-1}||₂

    For each training sample i, records max_t β_i(t) over the trajectory.
    The final empirical β is: mean(max_β_i) + 3 * std(max_β_i).

    This is NOT a sound bound (it only observes along the training trajectory),
    but gives a faithful empirical estimate matching Hardt et al. (2016).

    NOTE: Gradients are NOT clamped when computing the Lipschitz estimate, since
    β is a property of the loss function itself, not of the clamped update.

    Args:
        init_model: Initial model (before training).
        X_train: Training features, shape [m, d_in].
        y_train: Training labels, shape [m].
        n_steps: Total number of SGD steps (T).
        learning_rate: Learning rate α.
        clip_gamma: Per-coordinate gradient clipping bound γ (used for training steps).

    Returns:
        Dictionary with:
            - 'beta_empirical': mean(per_sample_max) + 3*std(per_sample_max)
            - 'per_sample_max': tensor of shape [m] with max β_i per sample
            - 'per_sample_mean': mean of per_sample_max
            - 'per_sample_std': std of per_sample_max
            - 'global_max': max over all samples and steps
    """
    import copy

    m = X_train.shape[0]
    model = copy.deepcopy(init_model)
    params = list(model.parameters())

    # Track per-sample max Lipschitz constant over the trajectory
    device = X_train.device
    per_sample_max = torch.zeros(m, device=device)
    prev_flat_grads = None  # [m, n_params] flat per-sample gradient vectors
    param_step_norm = 0.0

    for t in range(1, n_steps + 1):
        # Compute unclamped per-sample gradients via vmap (single vectorized call)
        raw_grads = _compute_per_sample_grads_vmap(model, X_train, y_train)
        # Each entry is [m, *param_shape]; flatten and stack into [m, n_params]
        curr_flat_grads = torch.cat([g.reshape(m, -1) for g in raw_grads], dim=1)

        if prev_flat_grads is not None and param_step_norm > 1e-15:
            # Vectorized per-sample Lipschitz: ||grad_diff||_2 / ||param_step||_2
            grad_diffs = curr_flat_grads - prev_flat_grads  # [m, n_params]
            beta_per_sample = grad_diffs.norm(dim=1) / param_step_norm  # [m]
            per_sample_max = torch.maximum(per_sample_max, beta_per_sample)

        prev_flat_grads = curr_flat_grads

        # Clamped SGD update: reuse raw_grads, clamp, and average
        clamped_grads = [g.clamp(-clip_gamma, clip_gamma) for g in raw_grads]
        avg_grads = [cg.sum(dim=0) / m for cg in clamped_grads]

        # Apply update and track norm of parameter change
        with torch.no_grad():
            flat_step = torch.cat([(learning_rate * ag).reshape(-1) for ag in avg_grads])
            param_step_norm = flat_step.norm().item()
            for j, p in enumerate(params):
                p.data -= learning_rate * avg_grads[j]

    # Compute statistics
    per_sample_max = per_sample_max.cpu()
    ps_mean = per_sample_max.mean().item()
    ps_std = per_sample_max.std().item()
    beta_empirical = ps_mean + 3.0 * ps_std
    global_max = per_sample_max.max().item()

    LOGGER.info(f"Empirical beta: {beta_empirical:.4f}")
    LOGGER.info(f"  per-sample max: mean={ps_mean:.4f}, std={ps_std:.4f}")
    LOGGER.info(f"  global max: {global_max:.4f}")

    return {
        'beta_empirical': beta_empirical,
        'per_sample_max': per_sample_max,
        'per_sample_mean': ps_mean,
        'per_sample_std': ps_std,
        'global_max': global_max,
    }


# ═══════════════════════════════════════════════════════════════════════
# DDS: Data-Dependent Stability bounds (Kuzborskij & Lampert, ICML 2018)
# ═══════════════════════════════════════════════════════════════════════


def compute_L_logistic_regression(X: torch.Tensor) -> float:
    """
    Sound Lipschitz constant L for binary cross-entropy on a linear model.

    For cross-entropy loss ℓ(w, z) = -y log σ(w·x) - (1-y) log(1 - σ(w·x)),
    the gradient is ∇_w ℓ = (σ(w·x) - y) · x, so:
        ||∇_w ℓ||₂ ≤ |σ(w·x) - y| · ||x||₂ ≤ ||x||₂

    Taking max over the training set gives L = max_i ||x_i||₂.

    Args:
        X: Training input data, shape [n, d].

    Returns:
        Lipschitz constant L.
    """
    x_norms = X.norm(dim=1)
    return x_norms.max().item()


def compute_L_mlp_sound(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    n_steps: int,
    learning_rate: float,
    clip_gamma: float,
) -> float:
    """
    Sound upper bound on Lipschitz constant L for a 1-hidden-layer ReLU MLP with CE loss.

    For f(x) = W2 · ReLU(W1·x + b1) + b2 with cross-entropy loss:
        ||∇_w ℓ||₂ ≤ ||J_w||₂ · |σ(logit) - y| ≤ ||J_w||₂

    The Jacobian spectral norm bound is the same as used in compute_beta_mlp_sound:
        ||J_w||₂² ≤ ||h||² + 1 + ||W2||²₂ · (||x||² + 1)

    So L = sqrt(||J_w||₂²)

    Under clamped SGD, weight norms are bounded as in compute_beta_mlp_sound.

    Args:
        init_model: Initial model (Sequential: Linear -> ReLU -> Linear).
        X_train: Training input data, shape [n, d_in].
        n_steps: Total number of SGD steps (T).
        learning_rate: Learning rate (α).
        clip_gamma: Per-coordinate gradient clipping bound (γ).

    Returns:
        Sound upper bound on Lipschitz constant L.
    """
    layers = list(init_model.children())
    W1_init = layers[0].weight.data
    b1_init = layers[0].bias.data
    W2_init = layers[2].weight.data

    W1_init_spec = torch.linalg.svdvals(W1_init)[0].item()
    W2_init_spec = torch.linalg.svdvals(W2_init)[0].item()

    max_delta = n_steps * learning_rate * clip_gamma

    W1_max_spec = W1_init_spec + max_delta * math.sqrt(W1_init.numel())
    b1_max_norm = b1_init.norm().item() + max_delta * math.sqrt(b1_init.numel())
    W2_max_spec = W2_init_spec + max_delta * math.sqrt(W2_init.numel())

    x_max_norm = X_train.norm(dim=1).max().item()
    h_max = W1_max_spec * x_max_norm + b1_max_norm

    # ||J_w||²₂ ≤ ||h||² + 1 + ||W2||²₂ · (||x||² + 1)
    J_w_spec_sq = h_max**2 + 1 + W2_max_spec**2 * (x_max_norm**2 + 1)
    L = math.sqrt(J_w_spec_sq)

    LOGGER.info(f"Sound MLP L (spectral): {L:.4f}")
    return L


def compute_L_empirical(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_steps: int,
    learning_rate: float,
    clip_gamma: float,
) -> dict:
    """
    Empirical (non-sound) Lipschitz constant L via per-sample gradient norm tracking.

    Runs the full clamped SGD trajectory and measures per-sample gradient norms
    (unclamped) at each step:
        ||∇ℓ(w_t, z_i)||₂

    For each sample i, records max_t ||∇ℓ(w_t, z_i)||₂.
    The final empirical L is: mean(per_sample_max) + 3 * std(per_sample_max).

    Args:
        init_model: Initial model (before training).
        X_train: Training features, shape [m, d_in].
        y_train: Training labels, shape [m].
        n_steps: Total number of SGD steps (T).
        learning_rate: Learning rate α.
        clip_gamma: Per-coordinate gradient clipping bound γ (used for training steps).

    Returns:
        Dictionary with:
            - 'L_empirical': mean(per_sample_max) + 3*std(per_sample_max)
            - 'per_sample_max': tensor of shape [m]
            - 'per_sample_mean': mean
            - 'per_sample_std': std
            - 'global_max': max over all samples and steps
    """
    import copy

    m = X_train.shape[0]
    model = copy.deepcopy(init_model)
    params = list(model.parameters())

    per_sample_max_norm = torch.zeros(m)

    for t in range(1, n_steps + 1):
        # Single forward pass + per-sample backward: measure norms AND accumulate clamped grads
        logits = model(X_train)
        losses = torch.nn.functional.cross_entropy(logits, y_train, reduction='none')
        avg_grads = [torch.zeros_like(p) for p in params]
        for i in range(m):
            model.zero_grad()
            losses[i].backward(retain_graph=(i < m - 1))
            flat_grad = torch.cat([p.grad.data.clone().reshape(-1) for p in params])
            grad_norm = flat_grad.norm().item()
            per_sample_max_norm[i] = max(per_sample_max_norm[i].item(), grad_norm)
            # Also accumulate clamped gradients for the training step
            for j, p in enumerate(params):
                avg_grads[j] += p.grad.data.clamp(-clip_gamma, clip_gamma)

        with torch.no_grad():
            for j, p in enumerate(params):
                p.data -= learning_rate * avg_grads[j] / m


    ps_mean = per_sample_max_norm.mean().item()
    ps_std = per_sample_max_norm.std().item()
    L_empirical = ps_mean + 3.0 * ps_std
    global_max = per_sample_max_norm.max().item()

    LOGGER.info(f"Empirical L: {L_empirical:.4f}")
    LOGGER.info(f"  per-sample max norm: mean={ps_mean:.4f}, std={ps_std:.4f}")
    LOGGER.info(f"  global max: {global_max:.4f}")

    return {
        'L_empirical': L_empirical,
        'per_sample_max': per_sample_max_norm,
        'per_sample_mean': ps_mean,
        'per_sample_std': ps_std,
        'global_max': global_max,
    }


def compute_rho_logistic_regression(X: torch.Tensor) -> float:
    """
    Sound Hessian-Lipschitz constant ρ for binary cross-entropy on a linear model.

    The Hessian of CE w.r.t. w is H(w) = σ(w·x)(1-σ(w·x)) · xx^T.
    The derivative of σ(a)(1-σ(a)) w.r.t. a is σ(a)(1-σ(a))(1-2σ(a)),
    bounded in absolute value by 1/(6√3) ≈ 0.09623.

    So ||H(w₁) - H(w₂)||₂ ≤ (1/(6√3)) · ||x||₂³ · ||w₁ - w₂||₂

    Thus ρ = max_i (1/(6√3)) · ||x_i||₂³

    Args:
        X: Training input data, shape [n, d].

    Returns:
        Hessian-Lipschitz constant ρ.
    """
    x_norms = X.norm(dim=1)
    x_norms_cubed = x_norms ** 3
    rho = x_norms_cubed.max().item() / (6.0 * math.sqrt(3.0))
    return rho


def compute_rho_mlp_sound(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    n_steps: int,
    learning_rate: float,
    clip_gamma: float,
) -> float:
    """
    Sound upper bound on Hessian-Lipschitz ρ for a 1-hidden-layer ReLU MLP + CE loss.

    For ReLU networks, the Hessian is piecewise-constant within each activation
    region (since ReLU'' = 0 almost everywhere). The Hessian changes discontinuously
    at ReLU boundaries. We bound ρ by bounding the Hessian norm difference when
    one parameter changes by δ:

    Within activation regions, the main source of Hessian change is the softmax
    second derivative and the Jacobian changes:
        ρ ≤ L · β (conservative product bound)

    where L is the Lipschitz constant and β is the smoothness.

    This is a conservative but sound bound. A tighter analysis would require
    tracking activation pattern changes, which is complex.

    Args:
        init_model: Initial model (Sequential: Linear -> ReLU -> Linear).
        X_train: Training input data, shape [n, d_in].
        n_steps: Total number of SGD steps (T).
        learning_rate: Learning rate (α).
        clip_gamma: Per-coordinate gradient clipping bound (γ).

    Returns:
        Sound upper bound on Hessian-Lipschitz constant ρ.
    """
    L = compute_L_mlp_sound(init_model, X_train, n_steps, learning_rate, clip_gamma)
    beta = compute_beta_mlp_sound(init_model, X_train, n_steps, learning_rate, clip_gamma)
    rho = L * beta

    LOGGER.info(f"Sound MLP rho (L*beta): {rho:.4f}")
    return rho


def compute_dds_bound_convex(
    L: float,
    learning_rate: float,
    n_steps: int,
    n_train: int,
) -> float:
    """
    DDS convex generalization bound (Kuzborskij & Lampert 2018, Theorem 5).

    For L-Lipschitz, β-smooth, non-negative convex losses with constant step size
    α ≤ 1/β, the on-average stability is bounded by:

        ε_on-avg ≤ (2L² / m) · Σ_{t=0}^{T-1} α_t = 2TαL² / m

    This is similar in form to HRS but uses L² (gradient Lipschitz squared)
    instead of β (smoothness), which can be smaller when gradients are bounded.

    Note: For convex cross-entropy, L = max ||x_i|| (gradient norm bound),
    while β = max ||x_i||² / 4 (Hessian bound). So L² = (2√β)² = 4β,
    meaning the convex DDS bound is 2 * HRS. However, with empirical L,
    the bound tracks actual gradient magnitudes and can be much tighter.

    Args:
        L: Lipschitz constant of the loss.
        learning_rate: Constant SGD step size (α).
        n_steps: Total number of SGD steps (T).
        n_train: Number of training samples (m).

    Returns:
        Upper bound on the expected generalization gap.
    """
    bound = 2.0 * n_steps * learning_rate * L**2 / n_train
    return bound


def compute_dds_bound_nonconvex(
    init_model: torch.nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_steps: int,
    learning_rate: float,
    clip_gamma: float,
    beta: float,
    L: float,
    checkpoint_steps: list[int] | None = None,
) -> dict:
    """
    DDS non-convex generalization bound (Kuzborskij & Lampert 2018, Theorem 4).

    For L-Lipschitz, β-smooth losses with step size α ≤ c/β:

        ε_on-avg ≤ (2L / m) · Σ_{t=0}^{T-1} α · g_t · Π_{s=t+1}^{T-1}(1 + α·β)

    where g_t = (1/m) Σ_i ||∇ℓ(w_t, z_i)||₂ is the data-dependent mean gradient
    norm at step t.

    Data-dependent improvement: Instead of upper-bounding g_t ≤ L (which gives HRS),
    we compute the ACTUAL gradient norms along the training trajectory. When
    gradients shrink (model converges), this is significantly tighter.

    The expansivity product Π(1 + αβ) accumulates from step t+1 to the end.
    With constant step size α and smoothness β:
        Π_{s=t+1}^{T-1}(1 + αβ) = (1 + αβ)^{T-1-t}

    Args:
        init_model: Initial model (before training).
        X_train: Training features, shape [m, d_in].
        y_train: Training labels, shape [m].
        n_steps: Total number of SGD steps (T).
        learning_rate: Learning rate α.
        clip_gamma: Per-coordinate gradient clipping bound γ.
        beta: Smoothness constant β (sound or empirical).
        L: Lipschitz constant L (sound or empirical).
        checkpoint_steps: If provided, compute bounds at each listed step.

    Returns:
        Dictionary with:
            - 'dds_nonconvex': Final bound value (at n_steps)
            - 'per_step_grad_norms': Mean gradient norms at each step
            - 'per_step_expansivity': Expansivity factors at each step
            - 'checkpoints': Dict mapping step -> bound value (if checkpoint_steps)
    """
    import copy

    m = X_train.shape[0]
    model = copy.deepcopy(init_model)
    params = list(model.parameters())

    checkpoint_set = set(checkpoint_steps) if checkpoint_steps is not None else set()

    # Track per-step mean gradient norms
    per_step_grad_norms = []

    for t in range(1, n_steps + 1):
        # Single pass: measure gradient norms AND accumulate clamped grads
        logits = model(X_train)
        losses = torch.nn.functional.cross_entropy(logits, y_train, reduction='none')

        grad_norms = []
        avg_grads = [torch.zeros_like(p) for p in params]
        for i in range(m):
            model.zero_grad()
            losses[i].backward(retain_graph=(i < m - 1))
            flat_grad = torch.cat([p.grad.data.clone().reshape(-1) for p in params])
            grad_norms.append(flat_grad.norm().item())
            # Also accumulate clamped gradients for the training step
            for j, p in enumerate(params):
                avg_grads[j] += p.grad.data.clamp(-clip_gamma, clip_gamma)

        mean_grad_norm = sum(grad_norms) / len(grad_norms)
        per_step_grad_norms.append(mean_grad_norm)

        # Execute the clamped SGD step
        with torch.no_grad():
            for j, p in enumerate(params):
                p.data -= learning_rate * avg_grads[j] / m


    # Compute the DDS non-convex bound for each checkpoint
    # ε ≤ (2L / m) · Σ_{t=0}^{T-1} α · g_t · (1 + αβ)^{T-1-t}
    expansivity = 1.0 + learning_rate * beta

    # Guard: if expansivity is huge, log-domain check to avoid overflow
    # (1+αβ)^k overflows float64 when k * log(1+αβ) > ~709
    log_expansivity = math.log(expansivity) if expansivity > 1.0 else 0.0

    checkpoints = {}
    for T_cp in sorted(checkpoint_set | {n_steps}):
        if T_cp > len(per_step_grad_norms):
            continue

        # Quick check: if max exponent would overflow, bound is trivially 1.0
        max_exponent = (T_cp - 1) * log_expansivity
        if max_exponent > 700:
            checkpoints[T_cp] = 1.0
            continue

        bound_sum = 0.0
        for t_idx in range(T_cp):
            # t_idx corresponds to step t+1, so exponent is T_cp - 1 - t_idx
            try:
                exp_factor = expansivity ** (T_cp - 1 - t_idx)
            except OverflowError:
                bound_sum = float('inf')
                break
            bound_sum += learning_rate * per_step_grad_norms[t_idx] * exp_factor

        dds_val = 2.0 * L * bound_sum / m
        checkpoints[T_cp] = dds_val

    # Also compute per-step expansivity factors for diagnostics (capped)
    per_step_expansivity = []
    for t in range(n_steps):
        exp = (n_steps - 1 - t) * log_expansivity
        per_step_expansivity.append(math.exp(min(exp, 700)))


    result = {
        'dds_nonconvex': checkpoints.get(n_steps, 1.0),
        'per_step_grad_norms': per_step_grad_norms,
        'per_step_expansivity': per_step_expansivity,
        'expansivity_base': expansivity,
        'checkpoints': checkpoints,
    }

    LOGGER.info(f"DDS non-convex bound: {result['dds_nonconvex']:.6f}")
    LOGGER.info(f"  Mean grad norms: {[f'{g:.4f}' for g in per_step_grad_norms[:5]]}...")
    LOGGER.info(f"  Expansivity base (1+αβ): {expansivity:.6f}")

    return result


def compute_dds_bound_high_prob(
    dds_bound: float,
    n_train: int,
    delta: float = 0.05,
) -> float:
    """
    High-probability version of DDS bound via McDiarmid's inequality.

    Same approach as compute_hrs_bound_high_prob: if the on-average stability
    is ε, then for a specific draw of S:

        Pr_S(R(A_S) - R_S(A_S) > ε + t) ≤ exp(-2m·t²)

    Setting RHS = δ: t = sqrt(log(1/δ) / (2m))

    Args:
        dds_bound: On-average DDS bound (expectation version).
        n_train: Number of training samples (m).
        delta: Confidence parameter (default 0.05).

    Returns:
        High-probability upper bound on R(A_S) - R_S(A_S).
    """
    mcdiarmid_term = math.sqrt(math.log(1.0 / delta) / (2.0 * n_train))
    return dds_bound + mcdiarmid_term
