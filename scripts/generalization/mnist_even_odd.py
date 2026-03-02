"""
MNIST Even/Odd: AGT ranked certificates on a realistic-scale MLP.

Architecture: 784 -> 128 -> 2 (ReLU), ~101K parameters.
Binary classification: even digits (0,2,4,6,8) vs odd digits (1,3,5,7,9).
Single epoch test to evaluate feasibility.
"""

import sys
import copy
import math
import time
import logging

import torch
import torch.utils.data
import numpy as np
from torchvision import datasets, transforms

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")

from abstract_gradient_training.bounded_models import IntervalBoundedModel
from abstract_gradient_training.generalization import (
    compute_per_index_bounds,
    compute_ranked_certificate,
    compute_hrs_bound,
    compute_hrs_bound_high_prob,
    compute_beta_mlp_sound,
)

# ──────────────────────────────────────────────────────────────────────
N_TRAIN = 100
N_VAL = 500
N_REPLACEMENT = 10
LEARNING_RATE = 0.01
CLIP_GAMMA = 0.5
DELTA = 0.05
SEED = 42
HIDDEN_DIM = 128
N_STEPS = 1  # single epoch
# ──────────────────────────────────────────────────────────────────────


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    agt_logger = logging.getLogger("abstract_gradient_training")
    agt_logger.setLevel(logging.ERROR)


def load_mnist_even_odd():
    """Load MNIST and convert to binary even/odd classification."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_dataset = datasets.MNIST('/tmp/mnist', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('/tmp/mnist', train=False, download=True, transform=transform)

    # Flatten and convert to double
    X_train_full = train_dataset.data.reshape(-1, 784).double() / 255.0
    y_train_full = (train_dataset.targets % 2).long()  # 0=even, 1=odd

    X_test_full = test_dataset.data.reshape(-1, 784).double() / 255.0
    y_test_full = (test_dataset.targets % 2).long()

    # Normalize
    mean, std = X_train_full.mean(), X_train_full.std()
    X_train_full = (X_train_full - mean) / (std + 1e-8)
    X_test_full = (X_test_full - mean) / (std + 1e-8)

    # Subsample
    perm_train = torch.randperm(len(X_train_full))
    perm_test = torch.randperm(len(X_test_full))

    X_train = X_train_full[perm_train[:N_TRAIN]]
    y_train = y_train_full[perm_train[:N_TRAIN]]
    X_val = X_test_full[perm_test[:N_VAL]]
    y_val = y_test_full[perm_test[:N_VAL]]
    X_replace = X_train_full[perm_train[N_TRAIN:N_TRAIN + N_REPLACEMENT]]
    y_replace = y_train_full[perm_train[N_TRAIN:N_TRAIN + N_REPLACEMENT]]

    return X_train, y_train, X_val, y_val, X_replace, y_replace


def create_model():
    torch.manual_seed(SEED)
    model = torch.nn.Sequential(
        torch.nn.Linear(784, HIDDEN_DIM),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_DIM, 2),
    ).double()
    return model


def clamped_sgd_step(model, X, y, lr, clip_gamma):
    """One step of per-sample clamped SGD."""
    n = X.shape[0]
    params = list(model.parameters())
    logits = model(X)
    losses = torch.nn.functional.cross_entropy(logits, y, reduction='none')
    avg_grads = [torch.zeros_like(p) for p in params]
    for i in range(n):
        model.zero_grad()
        losses[i].backward(retain_graph=(i < n - 1))
        for j, p in enumerate(params):
            avg_grads[j] += p.grad.data.clamp(-clip_gamma, clip_gamma)
    with torch.no_grad():
        for j, p in enumerate(params):
            p.data -= lr * avg_grads[j] / n


def train_clamped(init_model, X_train, y_train, n_steps, lr, clip_gamma):
    model = copy.deepcopy(init_model)
    for _ in range(n_steps):
        clamped_sgd_step(model, X_train, y_train, lr, clip_gamma)
    return model


def compute_ground_truth(init_model, X_train, y_train, X_val, y_val,
                         X_replace, y_replace, n_steps, lr, clip_gamma):
    """Brute-force ground truth stability."""
    w_S = train_clamped(init_model, X_train, y_train, n_steps, lr, clip_gamma)
    with torch.no_grad():
        pred_nom = w_S(X_val).argmax(dim=1)
        loss_nom = (pred_nom != y_val).float()

    m, n_val, n_replace = X_train.shape[0], X_val.shape[0], X_replace.shape[0]
    stability_matrix = torch.zeros(m, n_val)

    t0 = time.time()
    for i in range(m):
        max_diff = torch.zeros(n_val)
        for u in range(n_replace):
            X_mod, y_mod = X_train.clone(), y_train.clone()
            X_mod[i], y_mod[i] = X_replace[u], y_replace[u]
            w_mod = train_clamped(init_model, X_mod, y_mod, n_steps, lr, clip_gamma)
            with torch.no_grad():
                loss_mod = (w_mod(X_val).argmax(dim=1) != y_val).float()
            max_diff = torch.maximum(max_diff, loss_nom - loss_mod)
        stability_matrix[i] = max_diff
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (m - i - 1)
            print(f"    GT progress: {i+1}/{m} ({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

    g_S = stability_matrix.mean(dim=0)
    return g_S, stability_matrix


def main():
    setup_logging()
    print("Loading MNIST even/odd data...")
    X_train, y_train, X_val, y_val, X_replace, y_replace = load_mnist_even_odd()
    init_model = create_model()
    n_params = sum(p.numel() for p in init_model.parameters())

    hoeffding = math.sqrt(math.log(1.0 / DELTA) / (2.0 * N_VAL))
    mcdiarmid = math.sqrt(math.log(1.0 / DELTA) / (2.0 * N_TRAIN))

    print("=" * 100)
    print(f"MNIST Even/Odd (784->{HIDDEN_DIM}->2 ReLU)")
    print(f"Config: m={N_TRAIN}, n_val={N_VAL}, d={n_params:,}, T={N_STEPS}")
    print(f"        lr={LEARNING_RATE}, gamma={CLIP_GAMMA}, delta={DELTA}")
    print(f"Hoeffding (n_val={N_VAL}): {hoeffding:.4f}")
    print(f"McDiarmid (m={N_TRAIN}): {mcdiarmid:.4f}")

    # Compute sound beta
    t0 = time.time()
    beta = compute_beta_mlp_sound(init_model, X_train, N_STEPS, LEARNING_RATE, CLIP_GAMMA)
    print(f"\nSound beta: {beta:.2f} (computed in {time.time()-t0:.1f}s)")
    print(f"Step-size check: alpha={LEARNING_RATE} <= 2/beta={2.0/beta:.6f}? "
          f"{'YES' if LEARNING_RATE <= 2.0/beta else 'NO (HRS invalid!)'}")

    # HRS bounds
    hrs_raw = compute_hrs_bound(beta, LEARNING_RATE, N_STEPS, N_TRAIN)
    hrs_hp = compute_hrs_bound_high_prob(beta, LEARNING_RATE, N_STEPS, N_TRAIN, DELTA)
    print(f"HRS raw: {hrs_raw:.4f}")
    print(f"HRS hp:  {hrs_hp:.4f}")

    # Nominal training
    print(f"\nTraining nominal model ({N_STEPS} step)...")
    t0 = time.time()
    nom = train_clamped(init_model, X_train, y_train, N_STEPS, LEARNING_RATE, CLIP_GAMMA)
    with torch.no_grad():
        train_acc = (nom(X_train).argmax(1) == y_train).float().mean().item()
        val_acc = (nom(X_val).argmax(1) == y_val).float().mean().item()
    gen_gap = (1 - val_acc) - (1 - train_acc)
    print(f"  Train acc: {train_acc:.3f}, Val acc: {val_acc:.3f}, Gap: {gen_gap:+.3f}")
    print(f"  ({time.time()-t0:.1f}s)")

    # Per-index AGT bounds
    print(f"\nComputing per-index bounds (m={N_TRAIN} indices)...")
    t0 = time.time()
    per_index_bounds = compute_per_index_bounds(
        init_model, X_train, y_train, N_STEPS, LEARNING_RATE, CLIP_GAMMA
    )
    print(f"  ({time.time()-t0:.1f}s)")

    # Ranked certificate
    print(f"Computing ranked certificate...")
    t0 = time.time()
    cert = compute_ranked_certificate(
        per_index_bounds, IntervalBoundedModel, init_model,
        [(X_val, y_val)], N_TRAIN, DELTA, top_k=N_TRAIN,
    )
    print(f"  ({time.time()-t0:.1f}s)")

    agt_raw = cert['epsilon_avg_mean']
    agt_hp = cert['gen_gap_bound_ranked']

    # Ground truth
    print(f"\nComputing ground truth (m={N_TRAIN} x n_replace={N_REPLACEMENT})...")
    t0 = time.time()
    g_S, gt_stab = compute_ground_truth(
        init_model, X_train, y_train, X_val, y_val, X_replace, y_replace,
        N_STEPS, LEARNING_RATE, CLIP_GAMMA
    )
    gt_gS_mean = g_S.mean().item()
    print(f"  ({time.time()-t0:.1f}s)")

    # Soundness check
    violations = (cert['stability_matrix'] < gt_stab - 1e-10).sum().item()

    # Results
    print("\n" + "=" * 100)
    print("RESULTS:")
    print("=" * 100)
    print(f"  {'Method':<20} {'Raw':>10} {'HP':>10}")
    print(f"  {'-'*40}")
    print(f"  {'Ground truth':<20} {gt_gS_mean:>10.4f} {'—':>10}")
    print(f"  {'AGT (ranked m)':<20} {agt_raw:>10.4f} {agt_hp:>10.4f}")
    print(f"  {'HRS':<20} {hrs_raw:>10.4f} {hrs_hp:>10.4f}")
    print(f"\n  Soundness: {'✓ ALL CLEAR' if violations == 0 else f'✗ {violations} violations!'}")
    print(f"  d = {n_params:,} parameters")
    print(f"  beta = {beta:.2f} (sound, spectral norm)")
    print("=" * 100)


if __name__ == "__main__":
    main()
