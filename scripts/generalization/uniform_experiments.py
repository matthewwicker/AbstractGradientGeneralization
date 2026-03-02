#!/usr/bin/env python3
"""
Uniform Stability Experiments — Reproduces reference plots exactly.

Runs a systematic sweep over (dataset, m, T) for 2→32→ReLU→2 MLP
on three planar datasets (half_moons, blobs, circles).

Computes at each (dataset, m, T):
  - AGB CE bound   (our method: grid-based uniform CE stability via interval model)
  - HRS Analytical  (2TαL²/m using β from spectral norm on Hessian)
  - HRS Empirical   (2TαL²/m using empirically estimated β)
  - True CE Gap     (test CE − train CE on held-out test set)

All results saved to results/uniform_experiments_<dataset>.json.

Usage:
    source /vol/bitbucket/mwicker/antigravity-env/bin/activate
    python scripts/generalization/uniform_experiments.py [--dataset DATASET] [--gpu GPU_ID]
"""

import sys
import os
import copy
import math
import json
import time
import gc
import logging
import argparse
from datetime import datetime

import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")

import abstract_gradient_training as agt
from abstract_gradient_training.bounded_models import IntervalBoundedModel
from abstract_gradient_training.generalization import (
    discretize_input_domain,
    compute_uniform_stability_certificate,
    compute_uniform_stability_per_step,
    compute_hrs_bound,
    compute_hrs_bound_high_prob,
    compute_beta_logistic_regression,
    compute_beta_empirical,
    compute_beta_mlp_sound,
)

# ──────────────────────────────────────────────────────────────────────
# Configuration (matches reference plots exactly)
# ──────────────────────────────────────────────────────────────────────
SEED = 42
DELTA = 0.05
LEARNING_RATE = 0.5
CLIP_GAMMA = 1.0
N_TEST = 500
MLP_HIDDEN = 32          # 2→32→ReLU→2
N_CELLS_PER_DIM = 100    # 100×100 grid

DATASETS = ["half_moons", "blobs", "circles"]

# From the reference plots
M_VALUES = [100, 500, 1000, 5000, 10000]
T_MAX = 20               # max training steps
CHECKPOINT_EVERY = 1     # record every step

# ──────────────────────────────────────────────────────────────────────
# Data generation (normalized to [0,1]^2)
# ──────────────────────────────────────────────────────────────────────

def generate_data(dataset_name, n_train, n_test, seed):
    from sklearn.datasets import make_moons, make_blobs, make_circles
    np.random.seed(seed)
    n_total = n_train + n_test

    if dataset_name == "half_moons":
        X, y = make_moons(n_samples=n_total, noise=0.2, random_state=seed)
    elif dataset_name == "blobs":
        X, y = make_blobs(n_samples=n_total, centers=2, cluster_std=0.6, random_state=seed)
    elif dataset_name == "circles":
        X, y = make_circles(n_samples=n_total, noise=0.1, factor=0.5, random_state=seed)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Normalize to [0, 1]
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X = (X - X_min) / (X_max - X_min + 1e-10)

    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    X_train = torch.tensor(X_train, dtype=torch.float64)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float64)
    y_test = torch.tensor(y_test, dtype=torch.long)

    return X_train, y_train, X_test, y_test


def create_model(seed, mlp_hidden=MLP_HIDDEN):
    torch.manual_seed(seed)
    if mlp_hidden > 0:
        return torch.nn.Sequential(
            torch.nn.Linear(2, mlp_hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(mlp_hidden, 2),
        ).double()
    return torch.nn.Sequential(torch.nn.Linear(2, 2)).double()


# ──────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────

def clamped_sgd_step(model, X, y, lr, clip_gamma):
    n = X.shape[0]
    params = list(model.parameters())
    logits = model(X)
    losses = F.cross_entropy(logits, y, reduction='none')
    avg_grads = [torch.zeros_like(p) for p in params]
    for i in range(n):
        model.zero_grad()
        losses[i].backward(retain_graph=(i < n - 1))
        for j, p in enumerate(params):
            avg_grads[j] += p.grad.data.clamp(-clip_gamma, clip_gamma)
    with torch.no_grad():
        for j, p in enumerate(params):
            p.data -= lr * avg_grads[j] / n


def train_clamped(model, X_train, y_train, n_steps, lr, clip_gamma):
    model = copy.deepcopy(model)
    for _ in range(n_steps):
        clamped_sgd_step(model, X_train, y_train, lr, clip_gamma)
    return model


def compute_true_gen_gap(model, X_train, y_train, X_test, y_test):
    with torch.no_grad():
        ce_train = F.cross_entropy(model(X_train), y_train).item()
        ce_test = F.cross_entropy(model(X_test), y_test).item()
        train_err = (model(X_train).argmax(1) != y_train).float().mean().item()
        test_err = (model(X_test).argmax(1) != y_test).float().mean().item()
    return {
        'ce_train': ce_train, 'ce_test': ce_test,
        'ce_gap': ce_test - ce_train,
        'train_err': train_err, 'test_err': test_err,
        'gap_01': test_err - train_err,
    }


# ──────────────────────────────────────────────────────────────────────
# Main sweep
# ──────────────────────────────────────────────────────────────────────

def run_sweep_for_dataset(dataset_name, results_dir, device='cpu'):
    print(f"\n{'='*80}")
    print(f"Dataset: {dataset_name} (device={device})")
    print(f"{'='*80}")

    all_results = []

    for m in M_VALUES:
        print(f"\n  m = {m}")
        print(f"  {'-'*70}")

        # Generate data and move to device
        X_train, y_train, X_test, y_test = generate_data(dataset_name, m, N_TEST, SEED)
        X_train, y_train = X_train.to(device), y_train.to(device)
        X_test, y_test = X_test.to(device), y_test.to(device)
        init_model = create_model(SEED).to(device)
        n_params = sum(p.numel() for p in init_model.parameters())

        # Compute Lipschitz constant
        L = float(X_train.norm(dim=1).max())

        # Compute beta (smoothness)
        beta_emp_result = compute_beta_empirical(
            init_model, X_train, y_train, T_MAX, LEARNING_RATE, CLIP_GAMMA
        )
        beta_empirical = beta_emp_result['beta_empirical']

        # For MLP: compute analytical beta via spectral norm bound
        beta_analytical = compute_beta_mlp_sound(
            init_model, X_train, T_MAX, LEARNING_RATE, CLIP_GAMMA
        )

        print(f"    d={n_params}, L={L:.4f}, β_ana={beta_analytical:.4f}, β_emp={beta_empirical:.4f}")

        # ── Run AGT per-step certificates ──
        t0 = time.time()
        step_certs = compute_uniform_stability_per_step(
            init_model, X_train, y_train,
            n_steps=T_MAX,
            learning_rate=LEARNING_RATE,
            clip_gamma=CLIP_GAMMA,
            n_cells_per_dim=N_CELLS_PER_DIM,
            x_min=0.0, x_max=1.0,
            n_classes=2,
            checkpoint_every=CHECKPOINT_EVERY,
        )
        t_agb = time.time() - t0
        print(f"    AGB certificates: {t_agb:.1f}s")

        # ── Evaluate at each step ──
        for step in sorted(step_certs.keys()):
            nom_model = train_clamped(init_model, X_train, y_train, step, LEARNING_RATE, CLIP_GAMMA)
            true = compute_true_gen_gap(nom_model, X_train, y_train, X_test, y_test)

            cert = step_certs[step]
            agb_ce = cert['expected_stability_ce']
            agb_01 = cert['expected_stability_01']

            # HRS uniform stability bounds: ε ≤ 2T·α·β/m
            # Analytical uses β from spectral norm, empirical uses estimated β
            hrs_ana = 2.0 * step * LEARNING_RATE * beta_analytical / m
            hrs_emp = 2.0 * step * LEARNING_RATE * beta_empirical / m

            row = {
                'dataset': dataset_name,
                'm': m,
                'T': step,
                'n_params': n_params,
                'agb_ce': round(agb_ce, 8),
                'agb_01': round(agb_01, 8),
                'agb_ce_sup': round(cert['stability_ce'], 8),
                'hrs_analytical': round(hrs_ana, 8),
                'hrs_empirical': round(hrs_emp, 8),
                'true_ce_gap': round(true['ce_gap'], 8),
                'true_01_gap': round(true['gap_01'], 8),
                'ce_train': round(true['ce_train'], 8),
                'ce_test': round(true['ce_test'], 8),
                'train_err': round(true['train_err'], 8),
                'test_err': round(true['test_err'], 8),
                'avg_interval_width': round(cert['avg_param_interval_width'], 8),
                'fraction_unstable': round(cert['fraction_unstable'], 8),
                'beta_analytical': round(beta_analytical, 6),
                'beta_empirical': round(beta_empirical, 6),
                'L': round(L, 6),
                'lr': LEARNING_RATE,
                'gamma': CLIP_GAMMA,
            }
            all_results.append(row)

            if step in [1, 5, 10, 15, 20]:
                print(f"    T={step:3d}: AGB_CE={agb_ce:.6f}  HRS_ana={hrs_ana:.6f}  "
                      f"HRS_emp={hrs_emp:.6f}  CE_gap={true['ce_gap']:.6f}")

        gc.collect()

    # Save results
    outfile = os.path.join(results_dir, f"uniform_experiments_{dataset_name}.json")
    with open(outfile, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  ✓ Saved {len(all_results)} records to {outfile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=None,
                        help="Run single dataset (default: all three)")
    parser.add_argument("--gpu", type=int, default=None)
    args = parser.parse_args()

    setup_logging()

    if args.gpu is not None:
        device = torch.device(f'cuda:{args.gpu}')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f'Device: {device}')

    results_dir = "/data/mwicker/AbstractGradientGeneralization/results"
    os.makedirs(results_dir, exist_ok=True)

    datasets = [args.dataset] if args.dataset else DATASETS
    global_start = time.time()

    for ds in datasets:
        run_sweep_for_dataset(ds, results_dir, device=device)

    print(f"\n{'='*80}")
    print(f"✅ All done in {time.time()-global_start:.0f}s")
    print(f"{'='*80}")


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    agt_logger = logging.getLogger("abstract_gradient_training")
    agt_logger.setLevel(logging.WARNING)


if __name__ == "__main__":
    main()
