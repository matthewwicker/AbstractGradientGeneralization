"""
MNIST Even/Odd: Elementwise Rank (EW) AGT certificates vs HRS bounds.

Architecture: 784 -> 128 -> 2 (ReLU), ~101K parameters.
Binary classification: even digits (0,2,4,6,8) vs odd digits (1,3,5,7,9).

Uses the elementwise sort-by-rank (Path B) approach — a single pass over
per-sample gradients with per-coordinate sorting. Sparse ranks for speed.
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
    compute_ranked_bounds_elementwise,
    compute_ranked_certificate,
    compute_hrs_bound,
    compute_hrs_bound_high_prob,
    compute_beta_mlp_sound,
)

# ──────────────────────────────────────────────────────────────────────
N_TRAIN = 5000
N_VAL = 500
LEARNING_RATE = 0.01
CLIP_GAMMA = 0.5
DELTA = 0.05
SEED = 42
HIDDEN_DIM = 128
TOP_K = 5           # sparse ranks: only compute 5 top ranks
STEPS_TO_TRY = [1, 2, 3]
# ──────────────────────────────────────────────────────────────────────


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    agt_logger = logging.getLogger("abstract_gradient_training")
    agt_logger.setLevel(logging.ERROR)


def load_mnist_even_odd():
    """Load MNIST and convert to binary even/odd classification."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_dataset = datasets.MNIST('/tmp/mnist', train=True, download=True,
                                   transform=transforms.ToTensor())
    test_dataset = datasets.MNIST('/tmp/mnist', train=False, download=True,
                                  transform=transforms.ToTensor())

    # Flatten and convert to double
    X_train_full = train_dataset.data.reshape(-1, 784).double() / 255.0
    y_train_full = (train_dataset.targets % 2).long()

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

    return X_train, y_train, X_val, y_val


def create_model():
    torch.manual_seed(SEED)
    return torch.nn.Sequential(
        torch.nn.Linear(784, HIDDEN_DIM),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_DIM, 2),
    ).double()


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


def train_clamped(init_model, X_train, y_train, n_steps):
    model = copy.deepcopy(init_model)
    for _ in range(n_steps):
        clamped_sgd_step(model, X_train, y_train, LEARNING_RATE, CLIP_GAMMA)
    return model


def main():
    setup_logging()
    print("Loading MNIST even/odd data...")
    X_train, y_train, X_val, y_val = load_mnist_even_odd()
    init_model = create_model()
    n_params = sum(p.numel() for p in init_model.parameters())
    hoeffding = math.sqrt(math.log(1.0 / DELTA) / (2.0 * N_VAL))

    print("=" * 100)
    print(f"MNIST Even/Odd EW vs HRS (784->{HIDDEN_DIM}->2 ReLU)")
    print(f"Config: m={N_TRAIN}, n_val={N_VAL}, d={n_params:,}, top_k={TOP_K}")
    print(f"        lr={LEARNING_RATE}, gamma={CLIP_GAMMA}, delta={DELTA}")
    print(f"Hoeffding correction = {hoeffding:.4f}")
    print(f"Sparse ranks: only compute K={TOP_K} top ranks")
    print(f"  eps_avg = (1/m) * [sum_{{i=1}}^{{K}} b_i + (m-K) * b_K]")
    print("=" * 100)

    # Pre-compute beta for all step counts
    print(f"\nSound beta per step count:")
    betas = {}
    for n_steps in STEPS_TO_TRY:
        beta = compute_beta_mlp_sound(init_model, X_train, n_steps, LEARNING_RATE, CLIP_GAMMA)
        betas[n_steps] = beta
        valid = LEARNING_RATE <= 2.0 / beta
        print(f"  T={n_steps}: beta={beta:.2f}, 2/beta={2.0/beta:.6f}, "
              f"alpha<2/beta? {'YES' if valid else 'NO (HRS invalid!)'}")

    # Header
    print(f"\n{'T':>3} | {'Tr':>5} {'Val':>5} {'Gap':>6} | "
          f"{'EW e1':>7} {'EW avg':>7} {'EW bd':>7} | "
          f"{'HRS(E)':>7} {'HRS(hp)':>7} | {'Time':>6}")
    print("-" * 90)

    for n_steps in STEPS_TO_TRY:
        # Nominal training
        t0 = time.time()
        nom = train_clamped(init_model, X_train, y_train, n_steps)
        t_train = time.time() - t0
        with torch.no_grad():
            train_acc = (nom(X_train).argmax(1) == y_train).float().mean().item()
            val_acc = (nom(X_val).argmax(1) == y_val).float().mean().item()
        gen_gap = (1 - val_acc) - (1 - train_acc)

        # EW bounds (sparse: only top_k ranks)
        t0 = time.time()
        ew_bounds = compute_ranked_bounds_elementwise(
            init_model, X_train, y_train, n_steps, LEARNING_RATE, CLIP_GAMMA,
            top_k=TOP_K,
        )
        t_ew_bounds = time.time() - t0

        # Ranked certificate (sparse: uses top_k for averaging with tail bound)
        t0 = time.time()
        cert = compute_ranked_certificate(
            ew_bounds, IntervalBoundedModel, init_model,
            [(X_val, y_val)], N_TRAIN, DELTA, top_k=TOP_K,
        )
        t_cert = time.time() - t0
        total_time = t_train + t_ew_bounds + t_cert

        # HRS bounds
        beta = betas[n_steps]
        hrs_exp = compute_hrs_bound(beta, LEARNING_RATE, n_steps, N_TRAIN)
        hrs_hp = compute_hrs_bound_high_prob(beta, LEARNING_RATE, n_steps, N_TRAIN, DELTA)

        ew_e1 = cert['epsilon_1_mean']
        ew_avg = cert['epsilon_avg_mean']
        ew_bd = cert['gen_gap_bound_ranked']

        print(f"{n_steps:>3} | {train_acc:>5.3f} {val_acc:>5.3f} {gen_gap:>+6.3f} | "
              f"{ew_e1:>7.4f} {ew_avg:>7.4f} {ew_bd:>7.4f} | "
              f"{hrs_exp:>7.4f} {hrs_hp:>7.4f} | {total_time:>5.1f}s")

        # Print interval width stats and timing breakdown
        widths = []
        param_l, _, param_u = ew_bounds[0]  # rank 0 = worst case
        for pl, pu in zip(param_l, param_u):
            widths.append((pu - pl).abs().mean().item())
        avg_w = sum(widths) / len(widths)
        print(f"      Rank-1 width: {avg_w:.8f} | "
              f"train:{t_train:.1f}s bounds:{t_ew_bounds:.1f}s cert:{t_cert:.1f}s")
        print()

    print(f"EW = Elementwise Rank (Path B: per-coordinate sort, sparse K={TOP_K})")
    print(f"e1 = E[epsilon_1] (worst-case), avg = E[epsilon_avg] (ranked average)")
    print(f"bd = avg + {hoeffding:.4f} (Hoeffding)")
    print(f"d = {n_params:,} parameters, m = {N_TRAIN} training samples")
    print(f"Note: HRS bounds are INVALID (alpha > 2/beta) but shown for reference")


if __name__ == "__main__":
    main()
