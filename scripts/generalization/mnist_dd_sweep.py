#!/usr/bin/env python3
"""
MNIST Even-Odd Data-Dependent Stability Sweep.

Architecture: 784 → 64 → 32 → 2 (ReLU), ~52K parameters.
Binary classification: even digits (0,2,4,6,8) vs odd digits (1,3,5,7,9).

Computes: AGB-DD (validation-based), KL (convex + nonconvex), HRS (corrected).
All bounds include McDiarmid concentration correction.

Usage:
    source /vol/bitbucket/mwicker/antigravity-env/bin/activate
    python scripts/generalization/mnist_dd_sweep.py --device cuda
"""

import os
import sys
import json
import time
import math
import copy
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")

from abstract_gradient_training.generalization import (
    compute_dd_stability_per_step,
    compute_hrs_bound,
    compute_hrs_bound_high_prob,
    compute_beta_mlp_sound,
    compute_L_mlp_sound,
    compute_rho_mlp_sound,
    compute_kl_bound_nonconvex,
    compute_gamma_kl,
    compute_sigma_squared,
    compute_hessian_spectral_norm_at_init,
    estimate_constants_kl_style,
)

# ══════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════

SEED = 42
DELTA = 0.05
N_TEST = 500
N_STEPS = 10          # 10 epochs (MNIST converges faster)
LEARNING_RATE = 0.01  # Lower lr for higher-dim
CLIP_GAMMA = 0.5      # Matches existing MNIST script
N_BATCHES = 4
CHECKPOINT_EVERY = 2  # Checkpoints at 2, 4, 6, 8, 10

MCDIARMID_EPS = 0.1
MCDIARMID_DELTA = 0.1

M_VALUES = [100, 500, 1000]
DEVICE = "cpu"
HIDDEN_DIMS = [64, 32]  # Two hidden layers

RESULTS_DIR = "/data/mwicker/AbstractGradientGeneralization/results/data_dependent_sweep_mnist"


def mcdiarmid_correction(n, eps=MCDIARMID_EPS, delta=MCDIARMID_DELTA):
    """McDiarmid finite-sample concentration correction."""
    return eps * math.sqrt(math.log(2.0 / delta) / (2.0 * n))


# ══════════════════════════════════════════════════════════════════════
# MNIST data loading
# ══════════════════════════════════════════════════════════════════════

def load_mnist_even_odd(n_train, n_test, seed):
    """Load MNIST, relabel as even=0 / odd=1, subsample, normalize."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_dataset = datasets.MNIST('/tmp/mnist', train=True, download=True,
                                   transform=transforms.ToTensor())
    test_dataset = datasets.MNIST('/tmp/mnist', train=False, download=True,
                                  transform=transforms.ToTensor())

    # Flatten and convert to double
    X_train_full = train_dataset.data.reshape(-1, 784).double() / 255.0
    y_train_full = (train_dataset.targets % 2).long()  # even=0, odd=1

    X_test_full = test_dataset.data.reshape(-1, 784).double() / 255.0
    y_test_full = (test_dataset.targets % 2).long()

    # Normalize by train stats
    mean, std = X_train_full.mean(), X_train_full.std()
    X_train_full = (X_train_full - mean) / (std + 1e-8)
    X_test_full = (X_test_full - mean) / (std + 1e-8)

    # Subsample
    perm_train = torch.randperm(len(X_train_full))
    perm_test = torch.randperm(len(X_test_full))

    X_train = X_train_full[perm_train[:n_train]]
    y_train = y_train_full[perm_train[:n_train]]
    X_test = X_test_full[perm_test[:n_test]]
    y_test = y_test_full[perm_test[:n_test]]

    return X_train, y_train, X_test, y_test


def create_model(seed):
    """784 → 64 → ReLU → 32 → ReLU → 2."""
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(784, HIDDEN_DIMS[0]),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_DIMS[0], HIDDEN_DIMS[1]),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_DIMS[1], 2),
    ).double()


# ══════════════════════════════════════════════════════════════════════
# Training with mini-batch SGD + decaying step sizes
# ══════════════════════════════════════════════════════════════════════

def train_minibatch_decaying(init_model, X_train, y_train, n_epochs, n_batches,
                              lr_init, schedule, clip_gamma):
    model = copy.deepcopy(init_model)
    m = len(X_train)
    batch_size = m // n_batches

    per_step_lrs = []
    epoch_models = {}
    epoch_losses = {}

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

            per_step_lrs.append(lr_t)

            model.zero_grad()
            logits = model(X_b)
            loss = F.cross_entropy(logits, y_b)
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.clamp_(-clip_gamma, clip_gamma)
                        p.data -= lr_t * p.grad

        with torch.no_grad():
            logits = model(X_train)
            train_loss = F.cross_entropy(logits, y_train).item()
        epoch_losses[epoch] = train_loss
        if epoch % CHECKPOINT_EVERY == 0 or epoch == n_epochs:
            epoch_models[epoch] = copy.deepcopy(model)

    return epoch_models, epoch_losses, per_step_lrs


def compute_true_gen_gap(model, X_train, y_train, X_test, y_test):
    with torch.no_grad():
        train_err = (model(X_train).argmax(dim=1) != y_train).float().mean().item()
        test_err = (model(X_test).argmax(dim=1) != y_test).float().mean().item()
        gap_01 = test_err - train_err
        ce_train = F.cross_entropy(model(X_train), y_train).item()
        ce_test = F.cross_entropy(model(X_test), y_test).item()
        gap_ce = ce_test - ce_train
    return {'train_err': train_err, 'test_err': test_err,
            'gap_01': gap_01, 'ce_train': ce_train, 'ce_test': ce_test, 'gap_ce': gap_ce}


# (Empirical constant estimation now uses estimate_constants_kl_style from the library)


# ══════════════════════════════════════════════════════════════════════
# Per-configuration runner
# ══════════════════════════════════════════════════════════════════════

def run_single_config(m):
    """Run one m value for both schedules."""
    X_train, y_train, X_test, y_test = load_mnist_even_odd(m, N_TEST, SEED)
    init_model = create_model(SEED)

    device = torch.device(DEVICE)
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)
    init_model = init_model.to(device)

    n_params = sum(p.numel() for p in init_model.parameters())
    print(f"    Model: 784→{HIDDEN_DIMS[0]}→{HIDDEN_DIMS[1]}→2, {n_params:,} params")

    # ─── Spectral constants ───
    T_total = N_STEPS * N_BATCHES
    L_spec = compute_L_mlp_sound(init_model, X_train, T_total, LEARNING_RATE, CLIP_GAMMA)
    beta_spec = compute_beta_mlp_sound(init_model, X_train, T_total, LEARNING_RATE, CLIP_GAMMA)
    rho_spec = compute_rho_mlp_sound(init_model, X_train, T_total, LEARNING_RATE, CLIP_GAMMA)

    # ─── Init-time quantities ───
    R_w1 = F.cross_entropy(init_model(X_test), y_test).item()
    R_star = 0.0
    hessian_init = compute_hessian_spectral_norm_at_init(init_model, X_train, y_train)
    sigma_init = compute_sigma_squared(init_model, X_train, y_train, n_batches=N_BATCHES)

    # ─── AGB-DD ───
    print(f"    Computing AGB-DD (per-sample gradients)...", end="", flush=True)
    t0 = time.time()
    dd_certs = compute_dd_stability_per_step(
        init_model, X_train, y_train, X_test, y_test,
        n_steps=N_STEPS, learning_rate=LEARNING_RATE, clip_gamma=CLIP_GAMMA,
        checkpoint_every=CHECKPOINT_EVERY,
    )
    print(f" {time.time()-t0:.1f}s")

    c = LEARNING_RATE
    results = []

    for schedule in ['convex', 'nonconvex']:
        epoch_models, epoch_losses, lrs = train_minibatch_decaying(
            init_model, X_train, y_train, N_STEPS, N_BATCHES,
            LEARNING_RATE, schedule, CLIP_GAMMA,
        )

        # ─── KL-style empirical constants (max tracking, converged power iter) ───
        print(f"    Estimating KL-style constants ({schedule})...", end="", flush=True)
        t0 = time.time()
        kl_est = estimate_constants_kl_style(
            init_model, X_train, y_train, N_STEPS, N_BATCHES,
            LEARNING_RATE, schedule, CLIP_GAMMA,
            n_power_iterations=10,
        )
        print(f" {time.time()-t0:.1f}s")
        L_kl = kl_est['L_kl']
        beta_kl = kl_est['beta_kl']
        rho_kl = kl_est['rho_kl']
        print(f"      L_kl={L_kl:.4f}, beta_kl={beta_kl:.4f}, rho_kl={rho_kl:.4f}")

        # Check lr constraint: c ≤ min(1/β, 1/(4·(2β·ln(T))²))
        T_total_steps = N_STEPS * N_BATCHES
        import math as _m
        lr_constraint_kl = min(1.0 / beta_kl, 1.0 / (4.0 * (2.0 * beta_kl * _m.log(T_total_steps))**2)) if beta_kl > 0 else float('inf')
        lr_constraint_spec = min(1.0 / beta_spec, 1.0 / (4.0 * (2.0 * beta_spec * _m.log(T_total_steps))**2)) if beta_spec > 0 else float('inf')
        print(f"      LR constraint: c ≤ {lr_constraint_kl:.2e} (KL), c ≤ {lr_constraint_spec:.2e} (spec), actual c={c}")
        print(f"      KL valid? {c <= lr_constraint_kl} | Spec valid? {c <= lr_constraint_spec}")

        # Compute gammas for KL bound
        gamma_spec = compute_gamma_kl(beta_spec, hessian_init, rho_spec, c, sigma_init, R_w1, R_star)
        gamma_kl = compute_gamma_kl(beta_kl, hessian_init, rho_kl, c, sigma_init, R_w1, R_star)

        for epoch in sorted(dd_certs.keys()):
            T_mb = epoch * N_BATCHES

            if epoch not in epoch_models:
                continue

            trained_model = epoch_models[epoch]
            true = compute_true_gen_gap(trained_model, X_train, y_train, X_test, y_test)
            R_hat = true['ce_train']

            mc_train = mcdiarmid_correction(m)
            mc_val = mcdiarmid_correction(N_TEST)

            alpha_sum = sum(lrs[:T_mb])

            # HRS bounds
            hrs_spec = 2.0 * L_spec**2 * alpha_sum / m + mc_train
            hrs_kl = 2.0 * L_kl**2 * alpha_sum / m + mc_train
            hrs_hp = hrs_spec + math.sqrt(math.log(1.0 / DELTA) / (2.0 * m))

            # KL non-convex bounds (convex bound excluded — model is non-convex)
            kl_nonconvex_spec = compute_kl_bound_nonconvex(L_spec, gamma_spec, c, R_hat, T_mb, m) + mc_train
            kl_nonconvex_kl = compute_kl_bound_nonconvex(L_kl, gamma_kl, c, R_hat, T_mb, m) + mc_train

            # AGB-DD
            cert = dd_certs[epoch]
            agb_dd_ce = cert['expected_stability_ce'] + mc_val
            agb_dd_01 = cert['expected_stability_01'] + mc_val

            row = {
                'dataset': 'mnist_even_odd', 'm': m,
                'schedule': schedule, 'step': epoch, 'T_minibatch': T_mb,
                'train_err': round(true['train_err'], 6),
                'test_err': round(true['test_err'], 6),
                'gap_01': round(true['gap_01'], 6),
                'gap_ce': round(true['gap_ce'], 6),
                'ce_train': round(true['ce_train'], 6),
                'ce_test': round(true['ce_test'], 6),
                # Spectral bounds
                'hrs_spectral': round(hrs_spec, 8),
                'hrs_high_prob': round(hrs_hp, 8),
                'kl_nonconvex_spectral': round(kl_nonconvex_spec, 8),
                # KL-style empirical bounds (max tracking)
                'hrs_kl': round(hrs_kl, 8),
                'kl_nonconvex_kl': round(kl_nonconvex_kl, 8),
                # AGB-DD
                'agb_dd_ce': round(agb_dd_ce, 8),
                'agb_dd_01': round(agb_dd_01, 8),
                'n_val': cert['n_val'],
                'mcdiarmid_train': round(mc_train, 8),
                'mcdiarmid_val': round(mc_val, 8),
                # Constants
                'R_w1': round(R_w1, 6),
                'sigma': round(sigma_init, 6),
                'hessian_init': round(hessian_init, 6),
                'gamma_spectral': round(gamma_spec, 6),
                'gamma_kl': round(gamma_kl, 6),
                'L_spectral': round(L_spec, 6),
                'L_kl': round(L_kl, 6),
                'beta_spectral': round(beta_spec, 6),
                'beta_kl': round(beta_kl, 6),
                'rho_spectral': round(rho_spec, 6),
                'rho_kl': round(rho_kl, 6),
                'R_hat': round(R_hat, 6),
                'n_params': n_params,
                'lr_constraint_kl': round(lr_constraint_kl, 12),
                'lr_constraint_spec': round(lr_constraint_spec, 12),
            }
            results.append(row)

        print(f"    {schedule}: epochs={sorted(epoch_models.keys())}")

    return results


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    sweep_start = time.time()

    print(f"\n{'='*80}")
    print(f"  MNIST Even-Odd | 784→{HIDDEN_DIMS[0]}→{HIDDEN_DIMS[1]}→2 ReLU MLP")
    print(f"  LR={LEARNING_RATE} Clip={CLIP_GAMMA} Steps={N_STEPS} Batches={N_BATCHES}")
    print(f"  m values: {M_VALUES} | n_val={N_TEST}")
    print(f"  McDiarmid: eps={MCDIARMID_EPS}, delta={MCDIARMID_DELTA}")
    print(f"{'='*80}")

    all_results = []
    for idx, m in enumerate(M_VALUES):
        t0 = time.time()
        print(f"\n  [{idx+1}/{len(M_VALUES)}] m={m}")
        try:
            results = run_single_config(m)
            all_results.extend(results)
            elapsed = time.time() - t0
            print(f"    ✓ {len(results)} rows ({elapsed:.1f}s)")
        except Exception as e:
            print(f"    ✗ FAILED: {e}")
            import traceback; traceback.print_exc()
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    fname = os.path.join(RESULTS_DIR, "sweep_combined.json")
    with open(fname, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  → {fname} ({len(all_results)} total rows)")
    print(f"\n  Total sweep time: {time.time() - sweep_start:.1f}s")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    DEVICE = args.device
    main()
