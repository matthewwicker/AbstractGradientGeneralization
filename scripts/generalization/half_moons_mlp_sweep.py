"""
Half-Moons MLP: Ranked AGT certificates on a single hidden layer neural network.

Uses a 2 -> H -> 2 MLP with ReLU activation.
Compares ranked AGT vs HRS bounds with sound analytical beta.
"""

import sys
import copy
import math
import logging

import torch
import torch.utils.data
import numpy as np
from sklearn.datasets import make_moons

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")

import abstract_gradient_training as agt
from abstract_gradient_training.bounded_models import IntervalBoundedModel
from abstract_gradient_training.generalization import (
    compute_per_index_bounds,
    compute_ranked_certificate,
    compute_hrs_bound,
    compute_hrs_bound_high_prob,
    compute_beta_mlp_sound,
)

# ──────────────────────────────────────────────────────────────────────
N_TRAIN = 50
N_VAL = 200
N_REPLACEMENT = 30
LEARNING_RATE = 0.1
CLIP_GAMMA = 1.0
DELTA = 0.05
NOISE = 0.2
SEED = 42
HIDDEN_DIM = 8
STEPS_TO_TRY = [1, 2, 3, 5, 10]
# ──────────────────────────────────────────────────────────────────────


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    agt_logger = logging.getLogger("abstract_gradient_training")
    agt_logger.setLevel(logging.ERROR)


def generate_data():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    X_train, y_train = make_moons(n_samples=N_TRAIN, noise=NOISE, random_state=SEED)
    X_train = torch.tensor(X_train, dtype=torch.float64)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_val, y_val = make_moons(n_samples=N_VAL, noise=NOISE, random_state=SEED + 1)
    X_val = torch.tensor(X_val, dtype=torch.float64)
    y_val = torch.tensor(y_val, dtype=torch.long)
    X_replace, y_replace = make_moons(n_samples=N_REPLACEMENT, noise=NOISE, random_state=SEED + 2)
    X_replace = torch.tensor(X_replace, dtype=torch.float64)
    y_replace = torch.tensor(y_replace, dtype=torch.long)
    return X_train, y_train, X_val, y_val, X_replace, y_replace


def create_model():
    torch.manual_seed(SEED)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, HIDDEN_DIM),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_DIM, 2),
    ).double()
    return model


def clamped_sgd_step(model, X, y, lr, clip_gamma):
    """One step of per-sample clamped SGD matching AGT semantics."""
    n = X.shape[0]
    params = list(model.parameters())
    model.zero_grad()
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


def train_clamped(model, X_train, y_train, n_epochs):
    model = copy.deepcopy(model)
    for _ in range(n_epochs):
        clamped_sgd_step(model, X_train, y_train, LEARNING_RATE, CLIP_GAMMA)
    return model


def compute_ground_truth(init_model, X_train, y_train, X_val, y_val, X_replace, y_replace, n_epochs):
    w_S = train_clamped(init_model, X_train, y_train, n_epochs)
    with torch.no_grad():
        pred_nom = w_S(X_val).argmax(dim=1)
        loss_nom = (pred_nom != y_val).float()

    n_train, n_val, n_replace = X_train.shape[0], X_val.shape[0], X_replace.shape[0]
    stability_matrix = torch.zeros(n_train, n_val)

    for i in range(n_train):
        max_diff = torch.zeros(n_val)
        for u in range(n_replace):
            X_mod, y_mod = X_train.clone(), y_train.clone()
            X_mod[i], y_mod[i] = X_replace[u], y_replace[u]
            w_mod = train_clamped(init_model, X_mod, y_mod, n_epochs)
            with torch.no_grad():
                loss_mod = (w_mod(X_val).argmax(dim=1) != y_val).float()
            max_diff = torch.maximum(max_diff, loss_nom - loss_mod)
        stability_matrix[i] = max_diff

    g_S = stability_matrix.mean(dim=0)
    eps1_true = stability_matrix.max(dim=0).values
    return g_S, eps1_true, stability_matrix


def main():
    setup_logging()
    X_train, y_train, X_val, y_val, X_replace, y_replace = generate_data()
    init_model = create_model()
    n_params = sum(p.numel() for p in init_model.parameters())
    hoeffding = math.sqrt(math.log(1.0 / DELTA) / (2.0 * N_VAL))

    print("=" * 120)
    print(f"Half-Moons (MLP 2->{HIDDEN_DIM}->2 ReLU): Ranked AGT vs Sound HRS Bounds")
    print(f"Config: m={N_TRAIN}, n_val={N_VAL}, d={n_params}, lr={LEARNING_RATE}, tau={CLIP_GAMMA}, delta={DELTA}")
    print(f"Hoeffding correction = {hoeffding:.4f}")

    # Print beta for each step count (beta depends on T via weight norm bounds)
    print(f"\nSound beta per step count:")
    for n_steps in STEPS_TO_TRY:
        beta = compute_beta_mlp_sound(init_model, X_train, n_steps, LEARNING_RATE, CLIP_GAMMA)
        valid = LEARNING_RATE <= 2.0 / beta
        print(f"  T={n_steps}: beta={beta:.2f}, 2/beta={2.0/beta:.4f}, "
              f"alpha<2/beta? {'YES' if valid else 'NO (HRS invalid!)'}")

    print("=" * 120)

    # Header
    print(f"\n{'Steps':>5} | {'Tr':>5} {'Val':>5} {'Gap':>6} | {'GT g_S':>7} | "
          f"{'Raw e1':>7} {'Raw avg':>7} | {'Bd e1':>7} {'Bd avg':>7} | "
          f"{'HRS(E)':>7} {'HRS(hp)':>7} {'beta':>7} | {'Sound':>5}")
    print("-" * 115)

    for n_steps in STEPS_TO_TRY:
        # Nominal training
        nom = train_clamped(init_model, X_train, y_train, n_steps)
        with torch.no_grad():
            train_acc = (nom(X_train).argmax(1) == y_train).float().mean().item()
            val_acc = (nom(X_val).argmax(1) == y_val).float().mean().item()
        gen_gap = (1 - val_acc) - (1 - train_acc)

        # Ground truth
        g_S, eps1_true, gt_stab = compute_ground_truth(
            init_model, X_train, y_train, X_val, y_val, X_replace, y_replace, n_steps
        )
        gt_gS_mean = g_S.mean().item()

        # Per-index bounds
        per_index_bounds = compute_per_index_bounds(
            init_model, X_train, y_train, n_steps, LEARNING_RATE, CLIP_GAMMA
        )

        # Ranked certificate (full m)
        cert = compute_ranked_certificate(
            per_index_bounds, IntervalBoundedModel, init_model,
            [(X_val, y_val)], N_TRAIN, DELTA, top_k=N_TRAIN,
        )

        # Sound HRS bounds (beta depends on T)
        beta = compute_beta_mlp_sound(init_model, X_train, n_steps, LEARNING_RATE, CLIP_GAMMA)
        hrs_exp = compute_hrs_bound(beta, LEARNING_RATE, n_steps, N_TRAIN)
        hrs_hp = compute_hrs_bound_high_prob(beta, LEARNING_RATE, n_steps, N_TRAIN, DELTA)

        # Soundness
        violations = (cert['stability_matrix'] < gt_stab - 1e-10).sum().item()
        sound = "✓" if violations == 0 else f"✗({violations})"

        raw_e1 = cert['epsilon_1_mean']
        raw_avg = cert['epsilon_avg_mean']
        bd_e1 = cert['gen_gap_bound_worst']
        bd_avg = cert['gen_gap_bound_ranked']

        print(f"{n_steps:>5} | {train_acc:>5.3f} {val_acc:>5.3f} {gen_gap:>+6.3f} | {gt_gS_mean:>7.4f} | "
              f"{raw_e1:>7.4f} {raw_avg:>7.4f} | {bd_e1:>7.4f} {bd_avg:>7.4f} | "
              f"{hrs_exp:>7.4f} {hrs_hp:>7.4f} {beta:>7.1f} | {sound:>5}")

    print(f"\nRaw = E[eps] over val set (no Hoeffding)")
    print(f"Bd = Raw + {hoeffding:.4f} (Hoeffding correction for n_val={N_VAL})")
    print(f"d = {n_params} parameters ({HIDDEN_DIM} hidden units)")
    print(f"beta = sound upper bound (grows with T due to weight norm growth)")
    print(f"HRS bounds are clipped to 1.0 (since loss in [0,1])")


if __name__ == "__main__":
    main()
