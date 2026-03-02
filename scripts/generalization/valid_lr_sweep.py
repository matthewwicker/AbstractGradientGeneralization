#!/usr/bin/env python3
"""
Valid Learning Rate Sweep: Comparing HRS and KL bounds under sound preconditions vs AGB-DD.

For each m value, this script:
  1. Estimates constants (spectral & KL-style)
  2. Computes valid learning rates for HRS (α ≤ 2/β) and KL non-convex (c ≤ min(1/β, 1/(4(2β ln T)²)))
  3. Trains with: (a) our current LR=0.01, (b) HRS-valid LR (from β_kl), (c) KL-valid LR (from β_kl)
  4. Computes all bounds for each LR regime
  5. Reports which bounds are sound

Key insight: AGB-DD imposes NO learning rate constraint — it is always valid.

Usage:
    source /vol/bitbucket/mwicker/antigravity-env/bin/activate
    python scripts/generalization/valid_lr_sweep.py --device cuda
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
N_STEPS = 10
N_BATCHES = 4
CLIP_GAMMA = 0.5
CHECKPOINT_EVERY = 2

MCDIARMID_EPS = 0.1
MCDIARMID_DELTA = 0.1

CURRENT_LR = 0.01
M_VALUES = [100, 500, 1000]
HIDDEN_DIMS = [64, 32]
DEVICE = "cpu"

RESULTS_DIR = "/data/mwicker/AbstractGradientGeneralization/results/valid_lr_sweep"


def mcdiarmid_correction(n, eps=MCDIARMID_EPS, delta=MCDIARMID_DELTA):
    return eps * math.sqrt(math.log(2.0 / delta) / (2.0 * n))


# ══════════════════════════════════════════════════════════════════════
# Data & model
# ══════════════════════════════════════════════════════════════════════

def load_mnist_even_odd(n_train, n_test, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_dataset = datasets.MNIST('/tmp/mnist', train=True, download=True,
                                   transform=transforms.ToTensor())
    test_dataset = datasets.MNIST('/tmp/mnist', train=False, download=True,
                                  transform=transforms.ToTensor())
    X_train_full = train_dataset.data.reshape(-1, 784).double() / 255.0
    y_train_full = (train_dataset.targets % 2).long()
    X_test_full = test_dataset.data.reshape(-1, 784).double() / 255.0
    y_test_full = (test_dataset.targets % 2).long()
    mean, std = X_train_full.mean(), X_train_full.std()
    X_train_full = (X_train_full - mean) / (std + 1e-8)
    X_test_full = (X_test_full - mean) / (std + 1e-8)
    perm_train = torch.randperm(len(X_train_full))
    perm_test = torch.randperm(len(X_test_full))
    return (X_train_full[perm_train[:n_train]], y_train_full[perm_train[:n_train]],
            X_test_full[perm_test[:n_test]], y_test_full[perm_test[:n_test]])


def create_model(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(784, HIDDEN_DIMS[0]), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_DIMS[0], HIDDEN_DIMS[1]), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_DIMS[1], 2),
    ).double()


# ══════════════════════════════════════════════════════════════════════
# Training (mini-batch SGD with decaying schedule)
# ══════════════════════════════════════════════════════════════════════

def train_and_evaluate(init_model, X_train, y_train, X_test, y_test,
                       n_epochs, n_batches, lr_init, schedule, clip_gamma):
    """Train model and return final model, loss trajectory, per-step LRs."""
    model = copy.deepcopy(init_model)
    m = len(X_train)
    batch_size = m // n_batches
    per_step_lrs = []
    loss_trajectory = []

    global_step = 0
    for epoch in range(1, n_epochs + 1):
        perm = torch.randperm(m, device=X_train.device)
        X_s, y_s = X_train[perm], y_train[perm]

        for b in range(n_batches):
            global_step += 1
            lr_t = lr_init / math.sqrt(global_step) if schedule == 'convex' else lr_init / global_step
            per_step_lrs.append(lr_t)

            si, ei = b * batch_size, min((b + 1) * batch_size, m)
            model.zero_grad()
            loss = F.cross_entropy(model(X_s[si:ei]), y_s[si:ei])
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.clamp_(-clip_gamma, clip_gamma)
                        p.data -= lr_t * p.grad

        with torch.no_grad():
            train_loss = F.cross_entropy(model(X_train), y_train).item()
        loss_trajectory.append(train_loss)

    # Evaluate
    with torch.no_grad():
        train_err = (model(X_train).argmax(1) != y_train).float().mean().item()
        test_err = (model(X_test).argmax(1) != y_test).float().mean().item()
        ce_train = F.cross_entropy(model(X_train), y_train).item()
        ce_test = F.cross_entropy(model(X_test), y_test).item()

    return {
        'model': model,
        'per_step_lrs': per_step_lrs,
        'loss_trajectory': loss_trajectory,
        'train_err': train_err, 'test_err': test_err,
        'ce_train': ce_train, 'ce_test': ce_test,
        'gap_01': test_err - train_err,
        'gap_ce': ce_test - ce_train,
    }


# ══════════════════════════════════════════════════════════════════════
# Valid LR computation
# ══════════════════════════════════════════════════════════════════════

def compute_valid_lrs(beta, T):
    """Compute valid learning rates for HRS and KL non-convex bounds."""
    if beta <= 0:
        return {'hrs': float('inf'), 'kl': float('inf')}
    c_hrs = 2.0 / beta
    ln_T = math.log(T) if T > 1 else 1.0
    c_kl = min(1.0 / beta, 1.0 / (4.0 * (2.0 * beta * ln_T)**2))
    return {'hrs': c_hrs, 'kl': c_kl}


def check_validity(lr, beta, T):
    """Check whether HRS and KL preconditions are satisfied."""
    valid_lrs = compute_valid_lrs(beta, T)
    return {
        'hrs_valid': lr <= valid_lrs['hrs'],
        'kl_valid': lr <= valid_lrs['kl'],
        'hrs_max_lr': valid_lrs['hrs'],
        'kl_max_lr': valid_lrs['kl'],
    }


# ══════════════════════════════════════════════════════════════════════
# Single configuration runner
# ══════════════════════════════════════════════════════════════════════

def run_single_m(m):
    """Run all LR regimes for one m value."""
    X_train, y_train, X_test, y_test = load_mnist_even_odd(m, N_TEST, SEED)
    init_model = create_model(SEED)
    device = torch.device(DEVICE)
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)
    init_model = init_model.to(device)
    n_params = sum(p.numel() for p in init_model.parameters())

    T_total = N_STEPS * N_BATCHES  # total minibatch steps

    # ─── Spectral constants ───
    L_spec = compute_L_mlp_sound(init_model, X_train, T_total, CURRENT_LR, CLIP_GAMMA)
    beta_spec = compute_beta_mlp_sound(init_model, X_train, T_total, CURRENT_LR, CLIP_GAMMA)
    rho_spec = compute_rho_mlp_sound(init_model, X_train, T_total, CURRENT_LR, CLIP_GAMMA)

    # ─── KL-style empirical constants (at current LR) ───
    # Use nonconvex schedule for KL estimation (it's what the MNIST sweep used)
    kl_est = estimate_constants_kl_style(
        init_model, X_train, y_train, N_STEPS, N_BATCHES,
        CURRENT_LR, 'nonconvex', CLIP_GAMMA, n_power_iterations=10,
    )
    L_kl = kl_est['L_kl']
    beta_kl = kl_est['beta_kl']
    rho_kl = kl_est['rho_kl']

    # ─── Init-time quantities ───
    R_w1 = F.cross_entropy(init_model(X_test), y_test).item()
    R_star = 0.0
    hessian_init = compute_hessian_spectral_norm_at_init(init_model, X_train, y_train)
    sigma_init = compute_sigma_squared(init_model, X_train, y_train, n_batches=N_BATCHES)

    # ─── Compute valid LRs ───
    valid_lrs_kl_est = compute_valid_lrs(beta_kl, T_total)
    valid_lrs_spec = compute_valid_lrs(beta_spec, T_total)

    print(f"    Constants: L_kl={L_kl:.4f}, β_kl={beta_kl:.4f}, ρ_kl={rho_kl:.4f}")
    print(f"    Constants: L_spec={L_spec:.4f}, β_spec={beta_spec:.4f}, ρ_spec={rho_spec:.4f}")
    print(f"    Valid LRs (KL-est): HRS={valid_lrs_kl_est['hrs']:.6f}, KL={valid_lrs_kl_est['kl']:.2e}")
    print(f"    Valid LRs (spec):   HRS={valid_lrs_spec['hrs']:.2e}, KL={valid_lrs_spec['kl']:.2e}")

    # ─── Define LR regimes ───
    lr_regimes = [
        ('current',      CURRENT_LR,               'Our training LR'),
        ('hrs_kl_valid',  valid_lrs_kl_est['hrs'],  'Max valid LR for HRS (β_kl)'),
        ('kl_kl_valid',   valid_lrs_kl_est['kl'],   'Max valid LR for KL NC (β_kl)'),
        ('hrs_spec_valid', valid_lrs_spec['hrs'],    'Max valid LR for HRS (β_spec)'),
        # Skip kl_spec_valid — it's ~10⁻¹⁵, model won't move at all
        # ('kl_spec_valid', valid_lrs_spec['kl'],    'Max valid LR for KL NC (β_spec)'),
    ]

    results = []
    schedule = 'nonconvex'  # Use non-convex schedule throughout

    for lr_name, lr_val, lr_desc in lr_regimes:
        print(f"    Training with {lr_name}: c={lr_val:.2e} ... ", end="", flush=True)
        t0 = time.time()

        # Train
        tr = train_and_evaluate(
            init_model, X_train, y_train, X_test, y_test,
            N_STEPS, N_BATCHES, lr_val, schedule, CLIP_GAMMA,
        )
        print(f"{time.time()-t0:.1f}s | train_err={tr['train_err']:.3f} test_err={tr['test_err']:.3f}")

        # ─── AGB-DD (validation-based) ───
        t0 = time.time()
        dd_certs = compute_dd_stability_per_step(
            init_model, X_train, y_train, X_test, y_test,
            n_steps=N_STEPS, learning_rate=lr_val, clip_gamma=CLIP_GAMMA,
            checkpoint_every=CHECKPOINT_EVERY,
        )
        print(f"      AGB-DD: {time.time()-t0:.1f}s")

        # Use final epoch
        final_epoch = max(dd_certs.keys())
        T_mb = final_epoch * N_BATCHES
        cert = dd_certs[final_epoch]
        R_hat = tr['ce_train']

        mc_train = mcdiarmid_correction(m)
        mc_val = mcdiarmid_correction(N_TEST)

        # Sum of step sizes
        alpha_sum = sum(tr['per_step_lrs'][:T_mb])

        # ─── Compute bounds ───
        # HRS with spectral L
        hrs_spec = 2.0 * L_spec**2 * alpha_sum / m + mc_train
        # HRS with KL-style L
        hrs_kl = 2.0 * L_kl**2 * alpha_sum / m + mc_train

        # KL non-convex with spectral constants
        gamma_spec = compute_gamma_kl(beta_spec, hessian_init, rho_spec, lr_val, sigma_init, R_w1, R_star)
        kl_nc_spec = compute_kl_bound_nonconvex(L_spec, gamma_spec, lr_val, R_hat, T_mb, m) + mc_train

        # KL non-convex with KL-style constants
        gamma_kl = compute_gamma_kl(beta_kl, hessian_init, rho_kl, lr_val, sigma_init, R_w1, R_star)
        kl_nc_kl = compute_kl_bound_nonconvex(L_kl, gamma_kl, lr_val, R_hat, T_mb, m) + mc_train

        # AGB-DD
        agb_dd_ce = cert['expected_stability_ce'] + mc_val

        # ─── Check validity of preconditions ───
        v_spec = check_validity(lr_val, beta_spec, T_mb)
        v_kl = check_validity(lr_val, beta_kl, T_mb)

        row = {
            'dataset': 'mnist_even_odd', 'm': m,
            'lr_name': lr_name, 'lr_value': lr_val, 'lr_desc': lr_desc,
            'schedule': schedule, 'step': final_epoch, 'T_minibatch': T_mb,
            # Training metrics
            'train_err': round(tr['train_err'], 6),
            'test_err': round(tr['test_err'], 6),
            'gap_01': round(tr['gap_01'], 6),
            'gap_ce': round(tr['gap_ce'], 6),
            'ce_train': round(tr['ce_train'], 6),
            'ce_test': round(tr['ce_test'], 6),
            'loss_trajectory': [round(x, 6) for x in tr['loss_trajectory']],
            # Bounds
            'hrs_spectral': round(hrs_spec, 8),
            'hrs_kl': round(hrs_kl, 8),
            'kl_nc_spectral': round(kl_nc_spec, 8),
            'kl_nc_kl': round(kl_nc_kl, 8),
            'agb_dd_ce': round(agb_dd_ce, 8),
            # Validity
            'hrs_valid_spec': v_spec['hrs_valid'],
            'hrs_valid_kl': v_kl['hrs_valid'],
            'kl_valid_spec': v_spec['kl_valid'],
            'kl_valid_kl': v_kl['kl_valid'],
            # Constants
            'L_spectral': round(L_spec, 6),   'L_kl': round(L_kl, 6),
            'beta_spectral': round(beta_spec, 6), 'beta_kl': round(beta_kl, 6),
            'rho_spectral': round(rho_spec, 6), 'rho_kl': round(rho_kl, 6),
            'gamma_spectral': round(gamma_spec, 6), 'gamma_kl': round(gamma_kl, 6),
            'R_w1': round(R_w1, 6), 'sigma': round(sigma_init, 6),
            'hessian_init': round(hessian_init, 6),
            'n_params': n_params,
            'alpha_sum': round(alpha_sum, 8),
            'hrs_max_lr_spec': round(v_spec['hrs_max_lr'], 12),
            'hrs_max_lr_kl': round(v_kl['hrs_max_lr'], 8),
            'kl_max_lr_spec': round(v_spec['kl_max_lr'], 15),
            'kl_max_lr_kl': round(v_kl['kl_max_lr'], 8),
        }
        results.append(row)

    return results


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    sweep_start = time.time()

    print(f"\n{'='*80}")
    print(f"  Valid LR Sweep: MNIST Even-Odd | 784→{HIDDEN_DIMS[0]}→{HIDDEN_DIMS[1]}→2")
    print(f"  Current LR={CURRENT_LR}, Clip={CLIP_GAMMA}, Steps={N_STEPS}, Batches={N_BATCHES}")
    print(f"  m values: {M_VALUES} | n_val={N_TEST}")
    print(f"{'='*80}")

    all_results = []
    for idx, m in enumerate(M_VALUES):
        print(f"\n  [{idx+1}/{len(M_VALUES)}] m={m}")
        t0 = time.time()
        try:
            results = run_single_m(m)
            all_results.extend(results)
            print(f"    ✓ {len(results)} rows ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"    ✗ FAILED: {e}")
            import traceback; traceback.print_exc()
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ─── Print summary table ───
    print(f"\n{'='*120}")
    print(f"  {'m':>5} | {'LR Regime':<16} | {'c':>10} | {'train_err':>9} | {'test_err':>8} | {'AGB-DD':>8} | "
          f"{'HRS(kl)':>8} {'✓?':>2} | {'HRS(sp)':>10} {'✓?':>2} | {'KL(kl)':>8} {'✓?':>2} | {'KL(sp)':>10} {'✓?':>2}")
    print(f"  {'-'*118}")
    for r in all_results:
        h_kl_s = '✓' if r['hrs_valid_kl'] else '✗'
        h_sp_s = '✓' if r['hrs_valid_spec'] else '✗'
        k_kl_s = '✓' if r['kl_valid_kl'] else '✗'
        k_sp_s = '✓' if r['kl_valid_spec'] else '✗'
        print(f"  {r['m']:>5} | {r['lr_name']:<16} | {r['lr_value']:>10.2e} | "
              f"{r['train_err']:>9.4f} | {r['test_err']:>8.4f} | "
              f"{r['agb_dd_ce']:>8.4f} | "
              f"{r['hrs_kl']:>8.4f} {h_kl_s:>2} | {r['hrs_spectral']:>10.2f} {h_sp_s:>2} | "
              f"{r['kl_nc_kl']:>8.4f} {k_kl_s:>2} | {r['kl_nc_spectral']:>10.4f} {k_sp_s:>2}")
    print(f"{'='*120}")

    # Save
    fname = os.path.join(RESULTS_DIR, "sweep_combined.json")
    with open(fname, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  → {fname} ({len(all_results)} rows)")
    print(f"  Total sweep time: {time.time() - sweep_start:.1f}s\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    DEVICE = args.device
    main()
