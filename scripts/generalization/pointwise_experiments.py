#!/usr/bin/env python3
"""
Pointwise Stability — Ranked AGB Bounds on MNIST Even-Odd.

Computes AGB bounds at multiple ranks simultaneously using epoch-level
compounding. Each rank r bounds β_r (the r-th largest stability value).
The piecewise RMS bound is then: √(Σ count_j · β_{r_j}² / n).

Usage:
    source /vol/bitbucket/mwicker/antigravity-env/bin/activate
    CUDA_VISIBLE_DEVICES=1 python scripts/generalization/pointwise_experiments.py --gpu 0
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

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")

from abstract_gradient_training.generalization import (
    compute_dd_stability_certificate,
    _compute_per_sample_clamped_grads_stacked,
)
from abstract_gradient_training.bounded_models import IntervalBoundedModel

# ══════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════

SEED = 42
M_FULL = 60000
N_TEST = 10000
N_EPOCHS = 10
CLIP_GAMMA = 0.5
HOEFFDING_B = 0.5
HOEFFDING_DELTA = 0.25

HIDDEN_DIMS = [64, 32]
RESULTS_DIR = "/data/mwicker/AbstractGradientGeneralization/results"


# ══════════════════════════════════════════════════════════════════════
# Data & Model
# ══════════════════════════════════════════════════════════════════════

def load_mnist_even_odd(seed):
    torch.manual_seed(seed)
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


def create_model(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(784, HIDDEN_DIMS[0]),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_DIMS[0], HIDDEN_DIMS[1]),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_DIMS[1], 2),
    ).double()


# ══════════════════════════════════════════════════════════════════════
# Piecewise RMS computation
# ══════════════════════════════════════════════════════════════════════

def compute_piecewise_rms(ranked_stabilities, ranks, n):
    """
    Compute piecewise RMS bound from K evaluated ranks.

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
# Ranked AGB epoch-level compounding (single pass, K ranks)
# ══════════════════════════════════════════════════════════════════════

def run_ranked_agb(init_model, X_train, y_train, X_test, y_test,
                   n_epochs, batch_size, learning_rate, ranks, device):
    """
    Run AGB epoch-level compounding for multiple ranks simultaneously.

    ranks: list of rank indices (1-indexed, ascending).
           rank 1 = worst case (β_1). rank b = best case.

    Returns: dict with per-epoch, per-rank results.
    """
    m = len(X_train)
    n_batches = m // batch_size
    K = len(ranks)

    model = copy.deepcopy(init_model)
    params = list(model.parameters())
    n_layers = len(params)

    # Per-rank offsets: K separate offset pairs
    offsets_l = [[torch.zeros_like(p) for p in params] for _ in range(K)]
    offsets_u = [[torch.zeros_like(p) for p in params] for _ in range(K)]

    epoch_results = {}

    for epoch in range(1, n_epochs + 1):
        # Per-rank running worst-case deltas for this epoch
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

            # Compute deltas for all K ranks from sorted grads
            for r_idx, r in enumerate(ranks):
                batch_dl_r = []
                batch_du_r = []
                for j in range(n_layers):
                    sorted_grads, _ = grad_stacks[j].sort(dim=0, descending=True)
                    # rank r: remove the (r-1)-th entry (0-indexed) = r-th largest
                    clean_sum_top_r = total_grads[j] - sorted_grads[r - 1]   # remove r-th largest
                    clean_sum_bot_r = total_grads[j] - sorted_grads[-r]      # remove r-th smallest
                    d_u_r = (clean_sum_bot_r + CLIP_GAMMA) / b_size   # max: remove smallest, add +γ
                    d_l_r = (clean_sum_top_r - CLIP_GAMMA) / b_size   # min: remove largest, add -γ
                    batch_dl_r.append(-learning_rate * (d_u_r - nominal_descent[j]))
                    batch_du_r.append(-learning_rate * (d_l_r - nominal_descent[j]))
                    del sorted_grads

                # Incremental worst-case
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

        # Epoch end: accumulate worst-case deltas into per-rank offsets
        for r_idx in range(K):
            for j in range(n_layers):
                offsets_l[r_idx][j] = (offsets_l[r_idx][j] + worst_dl[r_idx][j]).detach()
                offsets_u[r_idx][j] = (offsets_u[r_idx][j] + worst_du[r_idx][j]).detach()

        # Per-epoch nominal metrics
        with torch.no_grad():
            ce_train = F.cross_entropy(model(X_train), y_train).item()
            ce_test = F.cross_entropy(model(X_test), y_test).item()
            train_err = (model(X_train).argmax(1) != y_train).float().mean().item()
            test_err = (model(X_test).argmax(1) != y_test).float().mean().item()

        # Evaluate stability at each rank
        per_rank_certs = []
        for r_idx, r in enumerate(ranks):
            bm = IntervalBoundedModel(create_model(SEED).to(device))
            current_params = [p.data for p in params]
            for j in range(n_layers):
                bm.param_l[j].copy_(current_params[j] + offsets_l[r_idx][j])
                bm.param_n[j].copy_(current_params[j])
                bm.param_u[j].copy_(current_params[j] + offsets_u[r_idx][j])

            cert = compute_dd_stability_certificate(bm, X_test, y_test)
            avg_width = sum(
                (offsets_u[r_idx][j] - offsets_l[r_idx][j]).mean().item()
                for j in range(n_layers)
            ) / n_layers
            per_rank_certs.append({
                'rank': r,
                'agb_dd_ce': cert['expected_stability_ce'],
                'agb_dd_ce_max': cert['stability_ce'],
                'avg_width': avg_width,
            })

        epoch_results[epoch] = {
            'ce_train': ce_train, 'ce_test': ce_test,
            'ce_gap': ce_test - ce_train,
            'train_err': train_err, 'test_err': test_err,
            'per_rank': per_rank_certs,
        }

        # Print summary
        rank_strs = [f"r{c['rank']}={c['agb_dd_ce']:.6f}" for c in per_rank_certs]
        print(f"    Epoch {epoch}: gap={ce_test-ce_train:.6f}  " + "  ".join(rank_strs))

    return epoch_results


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("abstract_gradient_training").setLevel(logging.WARNING)

    device = torch.device(f'cuda:{args.gpu}') if args.gpu is not None else (
        torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))

    batch_size = args.batch_size
    learning_rate = args.lr
    m = M_FULL
    n_batches = m // batch_size

    # Ranks to evaluate (evenly spaced from 1 to b)
    ranks = sorted(set([1, batch_size // 4, batch_size // 2, 3 * batch_size // 4, batch_size]))
    ranks = [max(1, min(r, batch_size)) for r in ranks]
    ranks = sorted(set(ranks))

    hoeffding_correction = HOEFFDING_B * math.sqrt(
        math.log(1.0 / HOEFFDING_DELTA) / (2.0 * N_TEST)
    )

    print(f"\n{'='*80}")
    print(f"  Pointwise Stability — MNIST Even-Odd")
    print(f"  m={m}, b={batch_size}, LR={learning_rate}, Epochs={N_EPOCHS}")
    print(f"  Ranks: {ranks}")
    print(f"  Hoeffding: B={HOEFFDING_B}, δ={HOEFFDING_DELTA}, correction={hoeffding_correction:.6f}")
    print(f"  Device: {device}")
    print(f"{'='*80}")

    X_train, y_train, X_test, y_test = load_mnist_even_odd(SEED)
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)
    init_model = create_model(SEED).to(device)

    print(f"  Running ranked AGB with {len(ranks)} ranks...")
    t0 = time.time()
    epoch_results = run_ranked_agb(
        init_model, X_train, y_train, X_test, y_test,
        N_EPOCHS, batch_size, learning_rate, ranks, device,
    )
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    # Compute piecewise RMS at final epoch
    final = epoch_results[N_EPOCHS]
    ranked_stabilities = [c['agb_dd_ce'] for c in final['per_rank']]

    # Verify monotonicity (should be descending)
    print(f"\n  Per-rank stabilities at epoch {N_EPOCHS}:")
    for c in final['per_rank']:
        print(f"    Rank {c['rank']:>4d}: β = {c['agb_dd_ce']:.6f}  (width = {c['avg_width']:.10f})")

    rms = compute_piecewise_rms(ranked_stabilities, ranks, m)
    uniform = ranked_stabilities[0]  # rank 1 = worst case

    print(f"\n  Uniform β_1 (CE)   = {uniform:.6f}")
    print(f"  Piecewise RMS (CE) = {rms:.6f}")
    print(f"  Improvement ratio  = {rms/uniform:.4f}x")
    print(f"  True CE gap        = {final['ce_gap']:.6f}")
    print(f"  Hoeffding corr     = {hoeffding_correction:.6f}")
    print(f"  Uniform + Hoeff    = {uniform + hoeffding_correction:.6f}")
    print(f"  Pointwise + Hoeff  = {rms + hoeffding_correction:.6f}")

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    outfile = os.path.join(RESULTS_DIR, f"pointwise_mnist_b{batch_size}{suffix}.json")
    save_data = {
        'config': {
            'batch_size': batch_size, 'lr': learning_rate, 'm': m,
            'n_epochs': N_EPOCHS, 'ranks': ranks,
        },
        'epochs': {str(k): v for k, v in epoch_results.items()},
        'summary': {
            'uniform_ce': uniform,
            'rms_ce': rms,
            'improvement_ratio': rms / uniform if uniform > 0 else 0,
            'true_ce_gap': final['ce_gap'],
            'hoeffding_correction': hoeffding_correction,
        },
    }
    with open(outfile, 'w') as f:
        json.dump(save_data, f, indent=2)
    print(f"\n  ✓ Saved to {outfile}")


if __name__ == "__main__":
    main()
