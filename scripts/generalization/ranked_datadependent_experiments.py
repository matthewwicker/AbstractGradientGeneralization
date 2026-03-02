#!/usr/bin/env python3
"""
Ranked Data-Dependent Generalization — MNIST Even-Odd.

Computes AGB bounds at multiple ranks simultaneously using epoch-level
compounding. For each batch size, ranks = [1, b//4, b//2, 3b//4, b].
Also computes KL non-convex and HRS baselines for comparison.

Usage:
    source /vol/bitbucket/mwicker/antigravity-env/bin/activate
    CUDA_VISIBLE_DEVICES=1 python scripts/generalization/ranked_datadependent_experiments.py --gpu 0
"""

import os
import sys
import json
import time
import math
import copy
import gc
import logging
import argparse
import numpy as np

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")

from abstract_gradient_training.generalization import (
    compute_dd_stability_certificate,
    compute_kl_bound_nonconvex,
    compute_gamma_kl,
    compute_sigma_squared,
    _compute_per_sample_grads_vmap,
    _compute_per_sample_clamped_grads_stacked,
    _hessian_spectral_norm_power_iter,
)
from abstract_gradient_training.bounded_models import IntervalBoundedModel

# ══════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════

SEEDS = [42, 123, 7]
M_FULL = 60000
N_TEST = 10000
N_EPOCHS = 10
CLIP_GAMMA = 0.5
HOEFFDING_B = 0.5
HOEFFDING_DELTA = 0.25

HIDDEN_DIMS = [64, 32]
BATCH_SIZES = [100, 250, 500, 1000, 2500, 5000]
RESULTS_DIR = "/data/mwicker/AbstractGradientGeneralization/results"


# ══════════════════════════════════════════════════════════════════════
# MNIST data loading
# ══════════════════════════════════════════════════════════════════════

def load_mnist_even_odd(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_ds = datasets.MNIST('/tmp/mnist', train=True, download=True,
                               transform=transforms.ToTensor())
    test_ds = datasets.MNIST('/tmp/mnist', train=False, download=True,
                              transform=transforms.ToTensor())
    X_train = train_ds.data.reshape(-1, 784).double() / 255.0
    y_train = (train_ds.targets % 2).long()
    X_test = test_ds.data.reshape(-1, 784).double() / 255.0
    y_test = (test_ds.targets % 2).long()
    mean, std = X_train.mean(), X_train.std()
    X_train = (X_train - mean) / (std + 1e-8)
    X_test = (X_test - mean) / (std + 1e-8)
    return X_train, y_train, X_test, y_test


def create_model(seed, hidden_dims=None):
    if hidden_dims is None:
        hidden_dims = HIDDEN_DIMS
    torch.manual_seed(seed)
    layers = []
    in_dim = 784
    for h in hidden_dims:
        layers.append(torch.nn.Linear(in_dim, h))
        layers.append(torch.nn.ReLU())
        in_dim = h
    layers.append(torch.nn.Linear(in_dim, 2))
    return torch.nn.Sequential(*layers).double()


# ══════════════════════════════════════════════════════════════════════
# Per-sample constant estimation (for KL bound)
# ══════════════════════════════════════════════════════════════════════

def compute_max_persample_grad_norm(model, X, y, chunk_size=100):
    """max_i ||∇_w f(w, z_i)||₂ over all samples."""
    max_norm_sq = 0.0
    m = len(X)
    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        grads = _compute_per_sample_grads_vmap(model, X[start:end], y[start:end])
        norms_sq = sum(g.flatten(1).pow(2).sum(1) for g in grads)
        max_norm_sq = max(max_norm_sq, norms_sq.max().item())
        del grads, norms_sq
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return math.sqrt(max_norm_sq)


def estimate_constants_persample(
    init_model, X_train, y_train,
    n_epochs, batch_size, lr, clip_gamma,
    chunk_size=100, n_power_iters=50,
):
    """Estimate L, β, ρ by tracking per-sample max along training trajectory."""
    model = copy.deepcopy(init_model)
    m = len(X_train)
    n_batches = m // batch_size

    max_L = 0.0
    max_beta = 0.0
    max_rho = 0.0
    prev_beta = None
    prev_params = None

    for epoch in range(1, n_epochs + 1):
        perm = torch.randperm(m, device=X_train.device)
        X_s, y_s = X_train[perm], y_train[perm]
        for b_idx in range(n_batches):
            X_b = X_s[b_idx*batch_size:(b_idx+1)*batch_size]
            y_b = y_s[b_idx*batch_size:(b_idx+1)*batch_size]
            model.zero_grad()
            loss = F.cross_entropy(model(X_b), y_b)
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.clamp_(-clip_gamma, clip_gamma)
                        p.data -= lr * p.grad

        L_epoch = compute_max_persample_grad_norm(model, X_train, y_train, chunk_size)
        beta_epoch, _ = _hessian_spectral_norm_power_iter(
            model, X_train, y_train, n_power_iterations=n_power_iters, v_init=None)
        max_L = max(max_L, L_epoch)
        max_beta = max(max_beta, beta_epoch)

        cur_params = torch.cat([p.data.flatten() for p in model.parameters()])
        if prev_beta is not None and prev_params is not None:
            pdiff = (cur_params - prev_params).norm().item()
            if pdiff > 1e-12:
                max_rho = max(max_rho, abs(beta_epoch - prev_beta) / pdiff)
        prev_beta = beta_epoch
        prev_params = cur_params.clone()
        print(f"      Epoch {epoch}: L={L_epoch:.4f}, β={beta_epoch:.4f}")

    init_L = compute_max_persample_grad_norm(init_model, X_train, y_train, chunk_size)
    init_beta, _ = _hessian_spectral_norm_power_iter(
        init_model, X_train, y_train, n_power_iterations=n_power_iters, v_init=None)
    max_L = max(max_L, init_L)
    max_beta = max(max_beta, init_beta)
    print(f"      Init:    L={init_L:.4f}, β={init_beta:.4f}")
    print(f"      Max:     L={max_L:.4f}, β={max_beta:.4f}, ρ={max_rho:.4f}")

    return {'L': max_L, 'beta': max_beta, 'rho': max_rho, 'hess_init': init_beta}


# ══════════════════════════════════════════════════════════════════════
# Piecewise RMS computation
# ══════════════════════════════════════════════════════════════════════

def compute_piecewise_rms(ranked_stabilities, ranks, n):
    """
    ranked_stabilities: [β_{r_1}, β_{r_2}, ..., β_{r_K}] (descending)
    ranks: [r_1, r_2, ..., r_K] (ascending, 1-indexed)
    n: total training set size
    """
    K = len(ranks)
    sum_sq = 0.0
    for j in range(K):
        if j + 1 < K:
            count = ranks[j + 1] - ranks[j]
        else:
            count = n - ranks[j] + 1
        sum_sq += count * ranked_stabilities[j] ** 2
    return math.sqrt(sum_sq / n)


# ══════════════════════════════════════════════════════════════════════
# Main sweep
# ══════════════════════════════════════════════════════════════════════

def run_sweep(device, learning_rate, tag, seed, hidden_dims=None):
    hoeffding_correction = HOEFFDING_B * math.sqrt(
        math.log(1.0 / HOEFFDING_DELTA) / (2.0 * N_TEST)
    )

    print(f"\n{'='*80}")
    print(f"  MNIST Even-Odd | Ranked Epoch-Level Compounding (seed={seed})")
    print(f"  m={M_FULL}, LR={learning_rate}, Clip={CLIP_GAMMA}, Epochs={N_EPOCHS}")
    print(f"  Hoeffding: B={HOEFFDING_B}, δ={HOEFFDING_DELTA}, correction={hoeffding_correction:.6f}")
    print(f"  Batch sizes: {BATCH_SIZES}")
    print(f"  Device: {device}")
    print(f"{'='*80}")

    X_train, y_train, X_test, y_test = load_mnist_even_odd(seed)
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)
    init_model = create_model(seed, hidden_dims).to(device)
    n_params = sum(p.numel() for p in init_model.parameters())
    m = len(X_train)
    n_val = len(X_test)
    print(f"  Samples: {m}, Test: {n_val}, Params: {n_params}")

    sigma_init = compute_sigma_squared(init_model, X_train, y_train, n_batches=60)
    R_w1 = F.cross_entropy(init_model(X_test), y_test).item()
    R_star = 0.0
    print(f"  σ_init={sigma_init:.6f}, R(w₁)={R_w1:.6f}")

    all_results = []

    for batch_size in BATCH_SIZES:
        n_batches = m // batch_size
        T_total = N_EPOCHS * n_batches
        print(f"\n  batch_size = {batch_size}  ({n_batches}/epoch, T={T_total})")
        print(f"  {'-'*70}")

        # Ranks for this batch size
        ranks = sorted(set([1, batch_size // 4, batch_size // 2,
                            3 * batch_size // 4, batch_size]))
        ranks = [max(1, min(r, batch_size)) for r in ranks]
        ranks = sorted(set(ranks))
        K = len(ranks)
        print(f"    Ranks: {ranks}")

        # ─── Per-sample max constants (for KL bound) ───
        print(f"    Estimating per-sample max constants...")
        t0 = time.time()
        consts = estimate_constants_persample(
            init_model, X_train, y_train,
            N_EPOCHS, batch_size, learning_rate, CLIP_GAMMA,
            chunk_size=100, n_power_iters=50,
        )
        L = consts['L']
        beta = consts['beta']
        rho = consts['rho']
        hess_init = consts['hess_init']
        elapsed = time.time() - t0
        print(f"    → L={L:.4f}, β={beta:.4f}, ρ={rho:.4f} ({elapsed:.1f}s)")

        gamma = compute_gamma_kl(beta, hess_init, rho, learning_rate, sigma_init, R_w1, R_star)
        print(f"    γ={gamma:.4f}")

        lr_max = min(1.0/beta, 1.0/(4.0*(2.0*beta*math.log(max(T_total,2)))**2)) if beta > 0 else float('inf')
        print(f"    LR valid? c={learning_rate} ≤ {lr_max:.8f} → {learning_rate <= lr_max}")

        # ─── Multi-rank AGB epoch-level compounding ───
        print(f"    Computing ranked AGB epoch bounds...", end="", flush=True)
        t0 = time.time()

        model = copy.deepcopy(init_model)
        params = list(model.parameters())
        n_layers = len(params)

        # Per-rank offsets: K separate offset pairs
        offsets_l = [[torch.zeros_like(p) for p in params] for _ in range(K)]
        offsets_u = [[torch.zeros_like(p) for p in params] for _ in range(K)]

        epoch_bounds = {}  # epoch -> per-rank bounds
        nominal_cps = {}

        for epoch in range(1, N_EPOCHS + 1):
            worst_dl = [None] * K
            worst_du = [None] * K

            for b_idx in range(n_batches):
                start = b_idx * batch_size
                end = min(start + batch_size, m)
                X_b = X_train[start:end]
                y_b = y_train[start:end]
                b_size = end - start

                grad_stacks = _compute_per_sample_clamped_grads_stacked(
                    model, X_b, y_b, CLIP_GAMMA
                )
                total_grads = [gs.sum(dim=0) for gs in grad_stacks]
                nominal_descent = [g / b_size for g in total_grads]

                # Compute deltas for all K ranks
                for r_idx, r in enumerate(ranks):
                    batch_dl_r = []
                    batch_du_r = []
                    for j in range(n_layers):
                        sorted_grads, _ = grad_stacks[j].sort(dim=0, descending=True)
                        clean_sum_top_r = total_grads[j] - sorted_grads[r - 1]  # remove r-th largest
                        clean_sum_bot_r = total_grads[j] - sorted_grads[-r]     # remove r-th smallest
                        # Corrected: upper uses bot+γ, lower uses top-γ
                        d_u_r = (clean_sum_bot_r + CLIP_GAMMA) / b_size
                        d_l_r = (clean_sum_top_r - CLIP_GAMMA) / b_size
                        batch_dl_r.append(-learning_rate * (d_u_r - nominal_descent[j]))
                        batch_du_r.append(-learning_rate * (d_l_r - nominal_descent[j]))
                        del sorted_grads

                    if worst_dl[r_idx] is None:
                        worst_dl[r_idx] = [dl.detach() for dl in batch_dl_r]
                        worst_du[r_idx] = [du.detach() for du in batch_du_r]
                    else:
                        for j in range(n_layers):
                            worst_dl[r_idx][j] = torch.min(worst_dl[r_idx][j], batch_dl_r[j]).detach()
                            worst_du[r_idx][j] = torch.max(worst_du[r_idx][j], batch_du_r[j]).detach()

                del grad_stacks

                # Nominal SGD step
                with torch.no_grad():
                    for j, p in enumerate(params):
                        p.data -= learning_rate * nominal_descent[j]

            # Epoch end: accumulate
            for r_idx in range(K):
                for j in range(n_layers):
                    offsets_l[r_idx][j] = (offsets_l[r_idx][j] + worst_dl[r_idx][j]).detach()
                    offsets_u[r_idx][j] = (offsets_u[r_idx][j] + worst_du[r_idx][j]).detach()

            # Snapshot bounds and nominal params
            current_params = [p.data.clone() for p in params]
            epoch_bounds[epoch] = {
                'params': current_params,
                'offsets_l': [[ol[j].clone() for j in range(n_layers)] for ol in offsets_l],
                'offsets_u': [[ou[j].clone() for j in range(n_layers)] for ou in offsets_u],
            }

            with torch.no_grad():
                ce_train = F.cross_entropy(model(X_train), y_train).item()
                ce_test = F.cross_entropy(model(X_test), y_test).item()
                train_err = (model(X_train).argmax(1) != y_train).float().mean().item()
                test_err = (model(X_test).argmax(1) != y_test).float().mean().item()
            nominal_cps[epoch] = {
                'ce_train': ce_train, 'ce_test': ce_test,
                'ce_gap': ce_test - ce_train,
                'train_err': train_err, 'test_err': test_err,
            }

        print(f" {time.time()-t0:.1f}s")

        # ─── Evaluate per-rank stability certificates ───
        for epoch in range(1, N_EPOCHS + 1):
            eb = epoch_bounds[epoch]
            nm = nominal_cps[epoch]
            T_mb = epoch * n_batches

            per_rank_certs = []
            for r_idx, r in enumerate(ranks):
                bm = IntervalBoundedModel(create_model(seed, hidden_dims).to(device))
                for j in range(n_layers):
                    bm.param_l[j].copy_(eb['params'][j] + eb['offsets_l'][r_idx][j])
                    bm.param_n[j].copy_(eb['params'][j])
                    bm.param_u[j].copy_(eb['params'][j] + eb['offsets_u'][r_idx][j])

                cert = compute_dd_stability_certificate(bm, X_test, y_test)
                avg_width = sum(
                    (eb['offsets_u'][r_idx][j] - eb['offsets_l'][r_idx][j]).mean().item()
                    for j in range(n_layers)
                ) / n_layers

                per_rank_certs.append({
                    'rank': r,
                    'agb_dd_ce': round(cert['expected_stability_ce'], 8),
                    'agb_dd_ce_max': round(cert['stability_ce'], 8),
                    'agb_dd_01': round(cert['expected_stability_01'], 8),
                    'avg_width': round(avg_width, 12),
                })

            # Piecewise RMS
            ranked_stabs = [c['agb_dd_ce'] for c in per_rank_certs]
            rms_ce = compute_piecewise_rms(ranked_stabs, ranks, m)

            # KL and HRS baselines (rank-independent)
            kl = compute_kl_bound_nonconvex(L, gamma, learning_rate, nm['ce_train'], T_mb, m)
            hrs = 2.0 * L**2 * T_mb * learning_rate / m

            row = {
                'dataset': 'mnist_even_odd', 'seed': seed,
                'hidden_dims': list(hidden_dims or HIDDEN_DIMS),
                'm': m, 'batch_size': batch_size,
                'epoch': epoch, 'T_minibatch': T_mb,
                'n_params': n_params,
                'ranks': ranks,
                'per_rank': per_rank_certs,
                'rms_ce': round(rms_ce, 8),
                'improvement_ratio': round(rms_ce / per_rank_certs[0]['agb_dd_ce'], 6)
                    if per_rank_certs[0]['agb_dd_ce'] > 0 else 0.0,
                'kl_nonconvex': round(kl, 8),
                'hrs': round(hrs, 8),
                'true_ce_gap': round(nm['ce_gap'], 8),
                'true_01_gap': round(nm['test_err'] - nm['train_err'], 8),
                'ce_train': round(nm['ce_train'], 8),
                'ce_test': round(nm['ce_test'], 8),
                'train_err': round(nm['train_err'], 8),
                'test_err': round(nm['test_err'], 8),
                'hoeffding_correction': round(hoeffding_correction, 8),
                'L': round(L, 6), 'beta': round(beta, 6),
                'gamma': round(gamma, 6), 'rho': round(rho, 6),
                'lr': learning_rate, 'clip_gamma': CLIP_GAMMA,
            }
            all_results.append(row)

        # Print summary at final epoch
        last = [r for r in all_results if r['batch_size'] == batch_size and r['epoch'] == N_EPOCHS][0]
        rank_strs = [f"r{c['rank']}={c['agb_dd_ce']:.6f}" for c in last['per_rank']]
        print(f"    Final: " + "  ".join(rank_strs))
        print(f"    RMS={last['rms_ce']:.6f}  KL={last['kl_nonconvex']:.6f}  "
              f"HRS={last['hrs']:.6f}  Gap={last['true_ce_gap']:.6f}")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--seeds", type=int, nargs='+', default=None,
                        help="Seeds to run (default: all 3)")
    parser.add_argument("--hidden", type=int, nargs='+', default=None,
                        help="Hidden layer dims (default: 64 32)")
    args = parser.parse_args()

    hidden_dims = args.hidden if args.hidden else HIDDEN_DIMS
    print(f'Architecture: 784 → {" → ".join(str(h) for h in hidden_dims)} → 2')

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("abstract_gradient_training").setLevel(logging.WARNING)

    device = torch.device(f'cuda:{args.gpu}') if args.gpu is not None else (
        torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    print(f'Device: {device}')

    seeds = args.seeds if args.seeds else SEEDS
    all_results = []
    for seed in seeds:
        print(f"\n{'#'*80}")
        print(f"  SEED {seed} ({seeds.index(seed)+1}/{len(seeds)})")
        print(f"{'#'*80}")
        results = run_sweep(device, args.lr, args.tag, seed, hidden_dims)
        all_results.extend(results)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    outfile = os.path.join(RESULTS_DIR, f"ranked_datadependent_mnist{suffix}.json")
    with open(outfile, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✓ Saved {len(all_results)} records to {outfile}")


if __name__ == "__main__":
    main()
