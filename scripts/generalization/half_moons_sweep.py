"""
Half-Moons: Sweep over gradient steps comparing AGT certificate types.

Compares:
- AGT ranked (per-index): m separate per-index AGT runs, sort scalar stability values
- AGT ranked (elementwise): single-pass elementwise sort-by-rank (Path B)
- HRS bounds (expectation + high-probability)
- Ground truth stability via sample-based retraining (few replacements per index)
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
    compute_ranked_bounds_elementwise,
    compute_ranked_certificate,
    compute_hrs_bound,
    compute_hrs_bound_high_prob,
    compute_beta_logistic_regression,
)

# ──────────────────────────────────────────────────────────────────────
N_TRAIN = 50
N_VAL = 200
N_REPLACEMENT = 5        # small sample for quick ground truth estimate
LEARNING_RATE = 0.5
CLIP_GAMMA = 1.0
DELTA = 0.05
NOISE = 0.2
SEED = 42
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
    return torch.nn.Sequential(torch.nn.Linear(2, 2)).double()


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
    """Sample-based ground truth estimate using a few replacements per index."""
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

    # Sort per-column to get ground truth ranked stability
    sorted_gt, _ = stability_matrix.sort(dim=0, descending=True)
    g_S = stability_matrix.mean(dim=0)
    return g_S, stability_matrix, sorted_gt


def main():
    setup_logging()
    X_train, y_train, X_val, y_val, X_replace, y_replace = generate_data()
    init_model = create_model()
    n_params = sum(p.numel() for p in init_model.parameters())

    beta = compute_beta_logistic_regression(X_train)
    hoeffding = math.sqrt(math.log(1.0 / DELTA) / (2.0 * N_VAL))

    print("=" * 140)
    print("Half-Moons (Linear): Per-Index vs Elementwise-Rank AGT Certificates")
    print(f"Config: m={N_TRAIN}, n_val={N_VAL}, n_replace={N_REPLACEMENT}, d={n_params}, "
          f"lr={LEARNING_RATE}, tau={CLIP_GAMMA}, delta={DELTA}")
    print(f"Smoothness: beta={beta:.4f}, Hoeffding correction={hoeffding:.4f}")
    print("=" * 140)

    # Header
    print(f"\n{'Steps':>5} | {'GT g_S':>7} | "
          f"{'PI e1':>7} {'PI avg':>7} {'PI bd':>7} | "
          f"{'EW e1':>7} {'EW avg':>7} {'EW bd':>7} | "
          f"{'HRS(E)':>7} {'HRS(hp)':>7} | {'PI✓':>4} {'EW✓':>4}")
    print("-" * 125)

    for n_steps in STEPS_TO_TRY:
        # Nominal training
        nom = train_clamped(init_model, X_train, y_train, n_steps)
        with torch.no_grad():
            train_acc = (nom(X_train).argmax(1) == y_train).float().mean().item()
            val_acc = (nom(X_val).argmax(1) == y_val).float().mean().item()

        # Ground truth (sample-based)
        g_S, gt_stab, sorted_gt = compute_ground_truth(
            init_model, X_train, y_train, X_val, y_val, X_replace, y_replace, n_steps
        )
        gt_gS_mean = g_S.mean().item()

        # ── Method 1: Per-index bounds (Path A) ──
        per_index_bounds = compute_per_index_bounds(
            init_model, X_train, y_train, n_steps, LEARNING_RATE, CLIP_GAMMA
        )
        cert_pi = compute_ranked_certificate(
            per_index_bounds, IntervalBoundedModel, init_model,
            [(X_val, y_val)], N_TRAIN, DELTA, top_k=N_TRAIN,
        )

        # ── Method 2: Elementwise rank bounds (Path B) ──
        ew_rank_bounds = compute_ranked_bounds_elementwise(
            init_model, X_train, y_train, n_steps, LEARNING_RATE, CLIP_GAMMA
        )
        cert_ew = compute_ranked_certificate(
            ew_rank_bounds, IntervalBoundedModel, init_model,
            [(X_val, y_val)], N_TRAIN, DELTA, top_k=N_TRAIN,
        )

        # Soundness checks: compare SORTED stability matrices
        # PI: stability_matrix rows are per-index => sort matches gt_stab sorting
        sorted_pi = cert_pi['sorted_stability']
        sorted_ew = cert_ew['sorted_stability']

        # For soundness: each rank k's cert stability must >= ground truth rank k
        # (gt is a LOWER bound on the true worst case since we only sample replacements)
        pi_violations = (sorted_pi < sorted_gt - 1e-10).sum().item()
        ew_violations = (sorted_ew < sorted_gt - 1e-10).sum().item()
        pi_sound = "✓" if pi_violations == 0 else f"✗{pi_violations}"
        ew_sound = "✓" if ew_violations == 0 else f"✗{ew_violations}"

        # Per-index results
        pi_e1 = cert_pi['epsilon_1_mean']
        pi_avg = cert_pi['epsilon_avg_mean']
        pi_bd = cert_pi['gen_gap_bound_ranked']

        # Elementwise rank results
        ew_e1 = cert_ew['epsilon_1_mean']
        ew_avg = cert_ew['epsilon_avg_mean']
        ew_bd = cert_ew['gen_gap_bound_ranked']

        # HRS bounds
        hrs_exp = compute_hrs_bound(beta, LEARNING_RATE, n_steps, N_TRAIN)
        hrs_hp = compute_hrs_bound_high_prob(beta, LEARNING_RATE, n_steps, N_TRAIN, DELTA)

        print(f"{n_steps:>5} | {gt_gS_mean:>7.4f} | "
              f"{pi_e1:>7.4f} {pi_avg:>7.4f} {pi_bd:>7.4f} | "
              f"{ew_e1:>7.4f} {ew_avg:>7.4f} {ew_bd:>7.4f} | "
              f"{hrs_exp:>7.4f} {hrs_hp:>7.4f} | {pi_sound:>4} {ew_sound:>4}")

    print(f"\nPI = Per-Index bounds (Path A: m separate per-index intervals)")
    print(f"EW = Elementwise Rank bounds (Path B: single-pass, per-coordinate sort)")
    print(f"e1 = E[epsilon_1] (worst-case), avg = E[epsilon_avg] (ranked average)")
    print(f"bd = avg + {hoeffding:.4f} (Hoeffding correction for n_val={N_VAL})")
    print(f"GT is sample-based ({N_REPLACEMENT} replacements) — a LOWER bound on true worst case")
    print(f"✓/✗ = soundness: cert sorted stability >= GT sorted stability at each rank")


if __name__ == "__main__":
    main()
