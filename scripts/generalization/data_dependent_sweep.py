#!/usr/bin/env python3
"""
Data-Dependent Stability Sweep: KL (2018) + corrected HRS + AGB-DD (validation-based).

Matches the uniform sweep configuration (same datasets, m values, lr, etc.)
but uses:
  - Mini-batch SGD with decaying step sizes for KL bounds
  - Validation-based AGB-DD (evaluates stability at actual data points, no grid)

Usage:
    source /vol/bitbucket/mwicker/antigravity-env/bin/activate
    python scripts/generalization/data_dependent_sweep.py --model linear --device cuda
    python scripts/generalization/data_dependent_sweep.py --model mlp --device cuda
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

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")

from abstract_gradient_training.generalization import (
    # AGB data-dependent (validation-based, no grid)
    compute_dd_stability_per_step,
    # Corrected HRS bounds (L² not β)
    compute_hrs_bound,
    compute_hrs_bound_high_prob,
    # β (smoothness) constants
    compute_beta_logistic_regression,
    compute_beta_mlp_sound,
    compute_beta_empirical,
    # L (Lipschitz) constants
    compute_L_logistic_regression,
    compute_L_mlp_sound,
    # ρ (Hessian-Lipschitz)
    compute_rho_logistic_regression,
    compute_rho_mlp_sound,
    # KL (2018) bounds
    compute_kl_bound_convex,
    compute_kl_bound_nonconvex,
    compute_gamma_kl,
    compute_sigma_squared,
    compute_hessian_spectral_norm_at_init,
    # KL-style empirical estimation (max tracking)
    estimate_constants_kl_style,
)

# ══════════════════════════════════════════════════════════════════════
# Configuration — matched to uniform stability sweep
# ══════════════════════════════════════════════════════════════════════

SEED = 42
DELTA = 0.05
N_TEST = 500
N_STEPS = 20           # Same as uniform: 20 epochs of full data
LEARNING_RATE = 0.5    # Same as uniform: initial lr = c
CLIP_GAMMA = 1.0       # Same as uniform
N_BATCHES = 4          # Mini-batches per epoch (for KL σ² > 0)
CHECKPOINT_EVERY = 5   # Same as uniform: checkpoints at 5, 10, 15, 20

# McDiarmid concentration correction parameters
MCDIARMID_EPS = 0.1    # Bounded difference (range of per-sample function)
MCDIARMID_DELTA = 0.1  # Failure probability

DATASETS = ["half_moons", "blobs", "circles"]
M_VALUES = [100, 500, 1000, 5000, 10000]
DEVICE = "cpu"
MODEL_TYPE = "linear"

RESULTS_DIR = "/data/mwicker/AbstractGradientGeneralization/results/data_dependent_sweep"


def mcdiarmid_correction(n, eps=MCDIARMID_EPS, delta=MCDIARMID_DELTA):
    """McDiarmid finite-sample concentration correction: eps * sqrt(ln(2/delta) / (2n))."""
    return eps * math.sqrt(math.log(2.0 / delta) / (2.0 * n))

# ══════════════════════════════════════════════════════════════════════
# Data generation (identical to uniform sweep)
# ══════════════════════════════════════════════════════════════════════

def generate_data(dataset_name, n_train, n_test, seed):
    from sklearn.datasets import make_moons, make_blobs, make_circles
    np.random.seed(seed)
    n = n_train + n_test
    if dataset_name == "half_moons":
        X, y = make_moons(n_samples=n, noise=0.2, random_state=seed)
    elif dataset_name == "blobs":
        X, y = make_blobs(n_samples=n, centers=2, cluster_std=0.6, random_state=seed)
    elif dataset_name == "circles":
        X, y = make_circles(n_samples=n, noise=0.1, factor=0.5, random_state=seed)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler(feature_range=(0, 1))
    X = scaler.fit_transform(X)
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]
    return (torch.tensor(X_train, dtype=torch.float64),
            torch.tensor(y_train, dtype=torch.long),
            torch.tensor(X_test, dtype=torch.float64),
            torch.tensor(y_test, dtype=torch.long))


def create_model(seed):
    torch.manual_seed(seed)
    if MODEL_TYPE == "mlp":
        return torch.nn.Sequential(
            torch.nn.Linear(2, 32), torch.nn.ReLU(), torch.nn.Linear(32, 2),
        ).double()
    else:
        return torch.nn.Sequential(torch.nn.Linear(2, 2)).double()


# ══════════════════════════════════════════════════════════════════════
# Training with mini-batch SGD + decaying step sizes
# ══════════════════════════════════════════════════════════════════════

def train_minibatch_decaying(init_model, X_train, y_train, n_epochs, n_batches,
                              lr_init, schedule, clip_gamma):
    """
    Train with mini-batch SGD and decaying step sizes.
    Returns model at each checkpoint epoch, plus per-step tracking info.
    """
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

            # Clamped SGD step
            model.zero_grad()
            logits = model(X_b)
            loss = F.cross_entropy(logits, y_b)
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.clamp_(-clip_gamma, clip_gamma)
                        p.data -= lr_t * p.grad

        # End of epoch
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


# ══════════════════════════════════════════════════════════════════════
# Empirical constants: track throughout training, mean + 3σ (Sec 5.2.1)
# ══════════════════════════════════════════════════════════════════════

def estimate_constants_empirical(init_model, X_train, y_train, n_epochs, n_batches,
                                  lr_init, schedule, clip_gamma):
    """Track L̂, β̂ via gradient and Hessian norms throughout training, then mean+3σ."""
    model = copy.deepcopy(init_model)
    m = len(X_train)
    batch_size = m // n_batches

    all_grad_norms = []
    all_hessian_norms = []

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

            # Gradient norm for L estimate
            model.zero_grad()
            logits = model(X_b)
            loss = F.cross_entropy(logits, y_b)
            loss.backward()
            grad_norm = math.sqrt(sum(p.grad.norm().item()**2 for p in model.parameters() if p.grad is not None))
            all_grad_norms.append(grad_norm)

            # Hessian spectral norm (1-step power iteration)
            params = list(model.parameters())
            model.zero_grad()
            logits2 = model(X_b)
            loss2 = F.cross_entropy(logits2, y_b)
            grads = torch.autograd.grad(loss2, params, create_graph=True)

            v = torch.cat([g.flatten() for g in grads]).detach()
            v_norm = v.norm()
            if v_norm > 1e-8:
                v = v / v_norm
                v_split, offset = [], 0
                for p in params:
                    n = p.numel()
                    v_split.append(v[offset:offset + n].reshape(p.shape))
                    offset += n
                gvp = sum((g * vs).sum() for g, vs in zip(grads, v_split))
                hvp = torch.autograd.grad(gvp, params)
                hv = torch.cat([h.flatten() for h in hvp]).detach()
                all_hessian_norms.append(hv.norm().item())
            else:
                all_hessian_norms.append(0.0)

            # Apply update
            model.zero_grad()
            logits3 = model(X_b)
            loss3 = F.cross_entropy(logits3, y_b)
            loss3.backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.clamp_(-clip_gamma, clip_gamma)
                        p.data -= lr_t * p.grad

    grad_arr = np.array(all_grad_norms)
    hess_arr = np.array(all_hessian_norms)
    return {
        'L_empirical': float(grad_arr.mean() + 3.0 * grad_arr.std()),
        'beta_empirical': float(hess_arr.mean() + 3.0 * hess_arr.std()),
    }


# ══════════════════════════════════════════════════════════════════════
# Per-configuration runner
# ══════════════════════════════════════════════════════════════════════

def run_single_config(dataset_name, m):
    """Run one (dataset, m) for both schedules, with per-epoch checkpoints."""
    X_train, y_train, X_test, y_test = generate_data(dataset_name, m, N_TEST, SEED)
    init_model = create_model(SEED)

    device = torch.device(DEVICE)
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)
    init_model = init_model.to(device)

    # ─── Spectral constants ───
    if MODEL_TYPE == "mlp":
        L_spec = compute_L_mlp_sound(init_model, X_train, N_STEPS * N_BATCHES, LEARNING_RATE, CLIP_GAMMA)
        beta_spec = compute_beta_mlp_sound(init_model, X_train, N_STEPS * N_BATCHES, LEARNING_RATE, CLIP_GAMMA)
        rho_spec = compute_rho_mlp_sound(init_model, X_train, N_STEPS * N_BATCHES, LEARNING_RATE, CLIP_GAMMA)
    else:
        L_spec = compute_L_logistic_regression(X_train)
        beta_spec = compute_beta_logistic_regression(X_train)
        rho_spec = compute_rho_logistic_regression(X_train)

    # ─── Init-time data-dependent quantities ───
    R_w1 = F.cross_entropy(init_model(X_test), y_test).item()
    R_star = 0.0
    hessian_init = compute_hessian_spectral_norm_at_init(init_model, X_train, y_train)
    sigma_init = compute_sigma_squared(init_model, X_train, y_train, n_batches=N_BATCHES)

    # ─── AGB-DD: validation-based (no grid, uses test data directly) ───
    dd_certs = compute_dd_stability_per_step(
        init_model, X_train, y_train, X_test, y_test,
        n_steps=N_STEPS, learning_rate=LEARNING_RATE, clip_gamma=CLIP_GAMMA,
        checkpoint_every=CHECKPOINT_EVERY,
    )

    c = LEARNING_RATE
    results = []

    for schedule in ['convex', 'nonconvex']:
        # ─── Train with mini-batch + decaying lr ───
        epoch_models, epoch_losses, lrs = train_minibatch_decaying(
            init_model, X_train, y_train, N_STEPS, N_BATCHES,
            LEARNING_RATE, schedule, CLIP_GAMMA,
        )

        # ─── KL-style empirical constants (max tracking, converged power iter) ───
        kl_est = estimate_constants_kl_style(
            init_model, X_train, y_train, N_STEPS, N_BATCHES,
            LEARNING_RATE, schedule, CLIP_GAMMA,
            n_power_iterations=10,
        )
        L_kl = kl_est['L_kl']
        beta_kl = kl_est['beta_kl']
        rho_kl = kl_est['rho_kl']

        # ─── γ computation ───
        gamma_spec = compute_gamma_kl(beta_spec, hessian_init, rho_spec, c, sigma_init, R_w1, R_star)
        gamma_kl = compute_gamma_kl(beta_kl, hessian_init, rho_kl, c, sigma_init, R_w1, R_star)

        # ─── Per-epoch results ───
        for epoch in sorted(dd_certs.keys()):
            T_mb = epoch * N_BATCHES  # Total mini-batch steps at this epoch

            if epoch not in epoch_models:
                continue

            trained_model = epoch_models[epoch]
            true = compute_true_gen_gap(trained_model, X_train, y_train, X_test, y_test)
            R_hat = true['ce_train']

            # McDiarmid correction terms
            mc_train = mcdiarmid_correction(m)         # for training-data-based bounds
            mc_val = mcdiarmid_correction(N_TEST)       # for validation-data-based bounds

            # HRS (corrected) — using Σαₜ for decaying schedule + McDiarmid
            alpha_sum = sum(lrs[:T_mb])
            hrs_spec = 2.0 * L_spec**2 * alpha_sum / m + mc_train
            hrs_kl = 2.0 * L_kl**2 * alpha_sum / m + mc_train
            hrs_hp = hrs_spec + math.sqrt(math.log(1.0 / DELTA) / (2.0 * m))

            # KL Convex (Theorem 3) + McDiarmid
            kl_convex = compute_kl_bound_convex(R_w1, R_star, sigma_init, c, T_mb, m) + mc_train

            # KL Non-convex (Theorem 4) + McDiarmid
            kl_nonconvex_spec = compute_kl_bound_nonconvex(L_spec, gamma_spec, c, R_hat, T_mb, m) + mc_train
            kl_nonconvex_kl = compute_kl_bound_nonconvex(L_kl, gamma_kl, c, R_hat, T_mb, m) + mc_train

            # AGB-DD (validation-based, no grid!) + McDiarmid
            cert = dd_certs[epoch]
            agb_dd_ce = cert['expected_stability_ce'] + mc_val
            agb_dd_01 = cert['expected_stability_01'] + mc_val

            row = {
                'dataset': dataset_name, 'm': m,
                'schedule': schedule, 'step': epoch, 'T_minibatch': T_mb,
                # True gaps
                'train_err': round(true['train_err'], 6),
                'test_err': round(true['test_err'], 6),
                'gap_01': round(true['gap_01'], 6),
                'gap_ce': round(true['gap_ce'], 6),
                'ce_train': round(true['ce_train'], 6),
                'ce_test': round(true['ce_test'], 6),
                # HRS corrected + McDiarmid
                'hrs_spectral': round(hrs_spec, 8),
                'hrs_kl': round(hrs_kl, 8),
                'hrs_high_prob': round(hrs_hp, 8),
                # KL bounds + McDiarmid
                'kl_convex': round(kl_convex, 8),
                'kl_nonconvex_spectral': round(kl_nonconvex_spec, 8),
                'kl_nonconvex_kl': round(kl_nonconvex_kl, 8),
                # AGB data-dependent (validation-based) + McDiarmid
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
            }
            results.append(row)

        print(f"    {schedule}: epochs={sorted(epoch_models.keys())}")

    return results


def main():
    output_dir = RESULTS_DIR + (f"_{MODEL_TYPE}" if MODEL_TYPE != "linear" else "")
    os.makedirs(output_dir, exist_ok=True)
    sweep_start = time.time()

    all_combined = []
    for ds in DATASETS:
        print(f"\n{'='*80}\n  Dataset: {ds} | {len(M_VALUES)} m values\n{'='*80}")
        ds_results = []
        for idx, m in enumerate(M_VALUES):
            t0 = time.time()
            print(f"\n  [{idx+1}/{len(M_VALUES)}] m={m}")
            try:
                results = run_single_config(ds, m)
                ds_results.extend(results)
                elapsed = time.time() - t0
                print(f"    ✓ {len(results)} rows ({elapsed:.1f}s)")
            except Exception as e:
                print(f"    ✗ FAILED: {e}")
                import traceback; traceback.print_exc()

        fname = os.path.join(output_dir, f"sweep_{ds}.json")
        with open(fname, 'w') as f:
            json.dump(ds_results, f, indent=2)
        print(f"\n  → {fname} ({len(ds_results)} rows)")
        all_combined.extend(ds_results)

    fname = os.path.join(output_dir, "sweep_combined.json")
    with open(fname, 'w') as f:
        json.dump(all_combined, f, indent=2)
    print(f"\n  → {fname} ({len(all_combined)} total rows)")
    print(f"\n  Total sweep time: {time.time() - sweep_start:.1f}s")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="linear", choices=["linear", "mlp"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    MODEL_TYPE = args.model
    DEVICE = args.device
    print(f"Model={MODEL_TYPE} Device={DEVICE} LR={LEARNING_RATE} Steps={N_STEPS} Batches={N_BATCHES}")
    main()
