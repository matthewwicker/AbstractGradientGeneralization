"""
Half-Moons Generalization Certificate Experiment (Tier A)

This script:
  1. Generates a half-moons dataset (train + validation).
  2. Trains a logistic regression (Linear(2, 2)) using:
     (a) Standard SGD to get the nominal model.
     (b) AGT privacy-certified training with k_private=1 to get parameter bounds
         representing the reachable set under worst-case single-point replacement.
  3. Computes the generalization certificate:
     - Per-point 0-1 stability on the validation set.
     - Hoeffding concentration term.
  4. Computes ground truth via brute-force retraining:
     - For each training index i and replacement u from a finite pool U,
       retrain on S^{(i<-u)} and check if the 0-1 loss changes on each validation point.
  5. Computes the K-L baseline bound for comparison.
  6. Reports and compares all quantities.

Usage:
    source /vol/bitbucket/mwicker/antigravity-env/bin/activate
    python scripts/generalization/half_moons.py
"""

import sys
import copy
import math
import logging

import torch
import torch.utils.data
import numpy as np
from sklearn.datasets import make_moons

# Add the project root to path
sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")

import abstract_gradient_training as agt
from abstract_gradient_training.generalization import (
    compute_pointwise_stability,
    compute_generalization_certificate,
    compute_kl_bound,
)

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

N_TRAIN = 50           # training set size (m)
N_VAL = 100            # validation set size (n)
N_REPLACEMENT = 20     # size of finite replacement pool |U|
BATCH_SIZE = N_TRAIN   # full-batch training for simplicity
N_EPOCHS = 20          # training epochs
LEARNING_RATE = 0.5    # learning rate
CLIP_GAMMA = 1.0       # gradient clipping bound (tau)
DELTA = 0.05           # Hoeffding confidence parameter
NOISE = 0.2            # half-moons noise level
SEED = 42              # random seed


def setup_logging():
    """Set up logging for the experiment."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    agt_logger = logging.getLogger("abstract_gradient_training")
    agt_logger.setLevel(logging.WARNING)


def generate_data(seed=SEED):
    """Generate half-moons data and a finite replacement pool."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Training data
    X_train, y_train = make_moons(n_samples=N_TRAIN, noise=NOISE, random_state=seed)
    X_train = torch.tensor(X_train, dtype=torch.float64)
    y_train = torch.tensor(y_train, dtype=torch.long)

    # Validation data
    X_val, y_val = make_moons(n_samples=N_VAL, noise=NOISE, random_state=seed + 1)
    X_val = torch.tensor(X_val, dtype=torch.float64)
    y_val = torch.tensor(y_val, dtype=torch.long)

    # Finite replacement pool U (drawn from same distribution)
    X_replace, y_replace = make_moons(n_samples=N_REPLACEMENT, noise=NOISE, random_state=seed + 2)
    X_replace = torch.tensor(X_replace, dtype=torch.float64)
    y_replace = torch.tensor(y_replace, dtype=torch.long)

    return X_train, y_train, X_val, y_val, X_replace, y_replace


def create_model(seed=SEED):
    """Create a logistic regression model (Linear(2, 2))."""
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(2, 2)).double()
    return model


def train_standard(model, X_train, y_train, n_epochs=N_EPOCHS, lr=LEARNING_RATE):
    """Train a model using standard SGD (for nominal parameters and ground truth)."""
    model = copy.deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    for _ in range(n_epochs):
        optimizer.zero_grad()
        logits = model(X_train)
        loss = criterion(logits, y_train)
        loss.backward()

        # Apply gradient clamping to match AGT semantics
        for p in model.parameters():
            if p.grad is not None:
                p.grad.data.clamp_(-CLIP_GAMMA, CLIP_GAMMA)

        optimizer.step()

    return model


def train_agt(model, X_train, y_train, X_val, y_val):
    """Train with AGT privacy-certified training (k_private=1) to get parameter bounds."""
    bounded_model = agt.bounded_models.IntervalBoundedModel(copy.deepcopy(model))

    config = agt.AGTConfig(
        n_epochs=N_EPOCHS,
        learning_rate=LEARNING_RATE,
        loss="cross_entropy",
        k_private=1,
        clip_gamma=CLIP_GAMMA,
        clip_method="clamp",
        device="cpu",
    )

    dl_train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=True,
    )

    dl_val = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_val, y_val),
        batch_size=N_VAL,
        shuffle=False,
    )

    agt.privacy_certified_training(bounded_model, config, dl_train, dl_val)

    return bounded_model, config


def compute_ground_truth(
    init_model, X_train, y_train, X_val, y_val, X_replace, y_replace
):
    """
    Compute ground-truth stability via brute-force retraining.

    For each training index i and replacement (x_u, y_u) from pool U:
      1. Create S^{(i <- u)}
      2. Retrain from same initialization
      3. Evaluate 0-1 loss on validation set

    Returns:
        per_index_stability: shape [N_TRAIN], max over U of [ell(w_S, z_j) - ell(w_{S^(i<-u)}, z_j)]
                             averaged over validation points
        per_point_stability: shape [N_VAL], max over i of per-index stability at that val point
        g_S: shape [N_VAL], the index-averaged stability g_S(z_j)
    """
    # Train the nominal model
    w_S = train_standard(init_model, X_train, y_train)

    # Nominal predictions on validation set
    with torch.no_grad():
        logits_nom = w_S(X_val)
        pred_nom = logits_nom.argmax(dim=1)
        loss_nom = (pred_nom != y_val).float()  # 0-1 loss, shape [N_VAL]

    # For each (i, u), compute the 0-1 loss on validation set
    # a_i(S; z_j) = max_u [ell(w_S, z_j) - ell(w_{S^{(i<-u)}}, z_j)]
    n_train = X_train.shape[0]
    n_val = X_val.shape[0]
    n_replace = X_replace.shape[0]

    # stability_per_index[i, j] = max_u a_i(S; z_j) for training point i and val point j
    stability_matrix = torch.zeros(n_train, n_val)

    print(f"\nBrute-force retraining: {n_train} indices × {n_replace} replacements = "
          f"{n_train * n_replace} retraining runs")

    for i in range(n_train):
        max_diff_for_i = torch.zeros(n_val)

        for u_idx in range(n_replace):
            # Create modified dataset S^{(i <- u)}
            X_mod = X_train.clone()
            y_mod = y_train.clone()
            X_mod[i] = X_replace[u_idx]
            y_mod[i] = y_replace[u_idx]

            # Retrain from same initialization
            w_mod = train_standard(init_model, X_mod, y_mod)

            # Evaluate 0-1 loss
            with torch.no_grad():
                logits_mod = w_mod(X_val)
                pred_mod = logits_mod.argmax(dim=1)
                loss_mod = (pred_mod != y_val).float()

            # Difference: ell(w_S, z) - ell(w_{S^{(i<-u)}}, z)
            diff = loss_nom - loss_mod
            max_diff_for_i = torch.maximum(max_diff_for_i, diff)

        stability_matrix[i] = max_diff_for_i

        if (i + 1) % 10 == 0 or i == 0:
            print(f"  Index {i+1}/{n_train} done")

    # g_S(z_j) = (1/m) sum_i a_i(S; z_j)
    g_S = stability_matrix.mean(dim=0)  # average over training indices

    # epsilon_1(S; z_j) = max_i a_i(S; z_j)
    epsilon_1_true = stability_matrix.max(dim=0).values

    # Per-index stability: a_i(S) = E_z[a_i(S; z)] averaged over val set
    per_index_stability = stability_matrix.mean(dim=1)

    return {
        'stability_matrix': stability_matrix,  # [n_train, n_val]
        'g_S': g_S,                            # [n_val]
        'epsilon_1_true': epsilon_1_true,       # [n_val]
        'per_index_stability': per_index_stability,  # [n_train]
        'loss_nom': loss_nom,                   # [n_val]
    }


def main():
    setup_logging()
    print("=" * 70)
    print("Half-Moons Generalization Certificate Experiment")
    print("=" * 70)

    # ── Generate Data ─────────────────────────────────────────────────
    print(f"\n[1/5] Generating data: {N_TRAIN} train, {N_VAL} val, {N_REPLACEMENT} replacement pool")
    X_train, y_train, X_val, y_val, X_replace, y_replace = generate_data()

    # ── Create initial model ──────────────────────────────────────────
    init_model = create_model()
    print(f"  Model: Linear(2, 2) — {sum(p.numel() for p in init_model.parameters())} parameters")

    # ── Standard training (nominal) ───────────────────────────────────
    print(f"\n[2/5] Training nominal model ({N_EPOCHS} epochs, lr={LEARNING_RATE}, "
          f"clip_gamma={CLIP_GAMMA})")
    nominal_model = train_standard(init_model, X_train, y_train)

    with torch.no_grad():
        pred_train = nominal_model(X_train).argmax(dim=1)
        train_acc = (pred_train == y_train).float().mean().item()
        pred_val = nominal_model(X_val).argmax(dim=1)
        val_acc = (pred_val == y_val).float().mean().item()

    print(f"  Train accuracy: {train_acc:.4f}")
    print(f"  Val accuracy:   {val_acc:.4f}")
    print(f"  Empirical train loss (0-1): {1 - train_acc:.4f}")
    print(f"  Empirical val loss (0-1):   {1 - val_acc:.4f}")
    print(f"  Actual gen gap:  {(1 - val_acc) - (1 - train_acc):.4f}")

    # ── AGT training ──────────────────────────────────────────────────
    print(f"\n[3/5] AGT privacy-certified training (k_private=1)")
    bounded_model, config = train_agt(init_model, X_train, y_train, X_val, y_val)

    # Verify nominal parameters match
    with torch.no_grad():
        pred_agt = bounded_model.forward(X_val).argmax(dim=1)
        agt_val_acc = (pred_agt == y_val).float().mean().item()
    print(f"  AGT nominal val accuracy: {agt_val_acc:.4f}")

    # Check parameter interval widths
    total_width = 0
    for pl, pu in zip(bounded_model.param_l, bounded_model.param_u):
        w = (pu - pl).mean().item()
        total_width += w
        print(f"  Param interval avg width: {w:.6f}")

    # ── Compute AGT certificate ───────────────────────────────────────
    print(f"\n[4/5] Computing AGT generalization certificate")
    val_batches = [(X_val, y_val)]
    cert = compute_generalization_certificate(
        bounded_model, val_batches, n_train=N_TRAIN, delta=DELTA
    )

    # ── K-L baseline ──────────────────────────────────────────────────
    n_params = sum(p.numel() for p in init_model.parameters())
    n_batches_per_epoch = max(1, N_TRAIN // BATCH_SIZE)
    n_steps = N_EPOCHS * n_batches_per_epoch
    kl_bound = compute_kl_bound(
        n_params=n_params,
        n_train=N_TRAIN,
        n_steps=n_steps,
        learning_rate=LEARNING_RATE,
        clip_gamma=CLIP_GAMMA,
        batch_size=BATCH_SIZE,
    )

    # ── Ground truth ──────────────────────────────────────────────────
    print(f"\n[5/5] Computing ground truth via brute-force retraining")
    gt = compute_ground_truth(init_model, X_train, y_train, X_val, y_val, X_replace, y_replace)

    # ── Report ────────────────────────────────────────────────────────
    hoeffding = math.sqrt(math.log(1.0 / DELTA) / (2.0 * N_VAL))

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    print(f"\n{'Quantity':<45} {'Value':>10}")
    print("-" * 57)

    # Model performance
    print(f"{'Train accuracy':<45} {train_acc:>10.4f}")
    print(f"{'Val accuracy':<45} {val_acc:>10.4f}")
    print(f"{'Actual gen gap (val - train 0-1 loss)':<45} {(1-val_acc)-(1-train_acc):>10.4f}")
    print()

    # Ground truth stability
    gt_g_S_mean = gt['g_S'].mean().item()
    gt_eps1_mean = gt['epsilon_1_true'].mean().item()
    print(f"{'[Ground Truth] E[g_S(z)] (avg stability)':<45} {gt_g_S_mean:>10.6f}")
    print(f"{'[Ground Truth] E[eps_1(S;z)] (worst-case)':<45} {gt_eps1_mean:>10.6f}")
    print(f"{'[Ground Truth] + Hoeffding':<45} {gt_eps1_mean + hoeffding:>10.6f}")
    print()

    # AGT certificate
    print(f"{'[AGT cert] E[eps_1(S;z)]':<45} {cert['epsilon_1_mean']:>10.6f}")
    print(f"{'[AGT cert] Hoeffding term (delta=' + str(DELTA) + ')':<45} {hoeffding:>10.6f}")
    print(f"{'[AGT cert] Gen gap bound':<45} {cert['gen_gap_bound']:>10.6f}")
    print()

    # K-L baseline
    print(f"{'[K-L bound] Gen gap bound':<45} {kl_bound:>10.6f}")
    print()

    # Comparison
    print(f"{'Overestimation: AGT / Ground Truth':<45}", end="")
    if gt_eps1_mean > 0:
        print(f" {cert['epsilon_1_mean'] / gt_eps1_mean:>9.2f}x")
    else:
        print(f" {'N/A (GT=0)':>10}")

    print(f"{'Overestimation: K-L / Ground Truth':<45}", end="")
    if gt_eps1_mean > 0:
        print(f" {kl_bound / gt_eps1_mean:>9.2f}x")
    else:
        print(f" {'N/A (GT=0)':>10}")

    # Soundness check
    print("\n--- Soundness Check ---")
    n_violations = (cert['per_point_stability'] < gt['epsilon_1_true']).sum().item()
    print(f"Points where AGT eps_1 < GT eps_1: {n_violations} / {N_VAL} "
          f"({'SOUND ✓' if n_violations == 0 else 'UNSOUND ✗'})")

    # Distribution of stability values
    print("\n--- Stability Distribution ---")
    n_stable = (cert['per_point_stability'] == 0).sum().item()
    n_unstable = (cert['per_point_stability'] == 1).sum().item()
    print(f"AGT: {n_stable} stable (eps=0), {n_unstable} unstable (eps=1) out of {N_VAL}")

    gt_stable = (gt['epsilon_1_true'] == 0).sum().item()
    gt_unstable = (gt['epsilon_1_true'] > 0).sum().item()
    print(f"GT:  {gt_stable} stable (eps=0), {gt_unstable} unstable (eps>0) out of {N_VAL}")


if __name__ == "__main__":
    main()
