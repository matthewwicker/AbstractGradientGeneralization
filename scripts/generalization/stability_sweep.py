"""
Uniform Stability Sweep: AGT vs HRS across Planar Datasets

Sweep over:
  - Datasets: half_moons, blobs, circles (all logistic regression)
  - m (training size): 100, 500
  - n_cells (discretization): 50, 100
  - n_steps: 20 (bounds evaluated every 5 steps)

Total: 3 datasets × 2 m × 2 grids = 12 runs
Parallelizable via --dataset flag.

Usage:
    source /vol/bitbucket/mwicker/antigravity-env/bin/activate

    # Run all datasets sequentially:
    python scripts/generalization/stability_sweep.py

    # Run one dataset (for parallel execution):
    python scripts/generalization/stability_sweep.py --dataset half_moons
    python scripts/generalization/stability_sweep.py --dataset blobs
    python scripts/generalization/stability_sweep.py --dataset circles
"""

import sys
import os
import copy
import math
import json
import time
import logging
import argparse
from datetime import datetime

import torch
import torch.utils.data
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
    compute_beta_mlp_sound,
    compute_beta_empirical,
    compute_L_logistic_regression,
    compute_L_mlp_sound,
)

# ══════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════

SEED = 42
DELTA = 0.05
N_TEST = 500
N_STEPS = 20
LEARNING_RATE = 0.5
CLIP_GAMMA = 1.0
CHECKPOINT_EVERY = 5

DATASETS = ["half_moons", "blobs", "circles"]
M_VALUES = [100, 500, 1000]
NCELLS_VALUES = [50, 100]
DEVICE = "cpu"  # Updated by CLI --device flag
MODEL_TYPE = "linear"  # Updated by CLI --model flag

RESULTS_DIR = "/data/mwicker/AbstractGradientGeneralization/results/stability_sweep"
HEATMAP_DIR = os.path.join(RESULTS_DIR, "heatmaps")

# ══════════════════════════════════════════════════════════════════════
# Data generation
# ══════════════════════════════════════════════════════════════════════

def generate_data(dataset_name, n_train, n_test, seed):
    """Generate normalized planar data in [0, 1]^2."""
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

    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X = (X - X_min) / (X_max - X_min + 1e-10)

    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    return (torch.tensor(X_train, dtype=torch.float64),
            torch.tensor(y_train, dtype=torch.long),
            torch.tensor(X_test, dtype=torch.float64),
            torch.tensor(y_test, dtype=torch.long))


def create_model(seed):
    """Create model based on MODEL_TYPE: 'linear' or 'mlp'."""
    torch.manual_seed(seed)
    if MODEL_TYPE == "mlp":
        return torch.nn.Sequential(
            torch.nn.Linear(2, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 2),
        ).double()
    else:
        return torch.nn.Sequential(torch.nn.Linear(2, 2)).double()

# ══════════════════════════════════════════════════════════════════════
# Training utilities
# ══════════════════════════════════════════════════════════════════════

def clamped_sgd_step(model, X, y, lr, clip_gamma):
    """One step of clamped full-batch SGD using vmap for per-sample gradients."""
    from abstract_gradient_training.generalization import _compute_per_sample_clamped_grads_stacked
    n = X.shape[0]
    params = list(model.parameters())
    # Vectorized per-sample clamped gradients: list of [n, *param_shape]
    grad_stacks = _compute_per_sample_clamped_grads_stacked(model, X, y, clip_gamma)
    with torch.no_grad():
        for j, p in enumerate(params):
            p.data -= lr * grad_stacks[j].sum(dim=0) / n


def train_clamped(model, X_train, y_train, n_steps, lr, clip_gamma):
    model = copy.deepcopy(model)
    for _ in range(n_steps):
        clamped_sgd_step(model, X_train, y_train, lr, clip_gamma)
    return model


def compute_true_gen_gap(model, X_train, y_train, X_test, y_test):
    with torch.no_grad():
        train_err = (model(X_train).argmax(dim=1) != y_train).float().mean().item()
        test_err = (model(X_test).argmax(dim=1) != y_test).float().mean().item()
        gap_01 = test_err - train_err
        ce_train = torch.nn.functional.cross_entropy(model(X_train), y_train).item()
        ce_test = torch.nn.functional.cross_entropy(model(X_test), y_test).item()
        gap_ce = ce_test - ce_train
    return {'train_err': train_err, 'test_err': test_err,
            'gap_01': gap_01, 'ce_train': ce_train, 'ce_test': ce_test, 'gap_ce': gap_ce}


# ══════════════════════════════════════════════════════════════════════
# Heatmap plotting
# ══════════════════════════════════════════════════════════════════════

def save_heatmap(cert, X_train, y_train, dataset_name, step, m, n_cells, output_dir):
    """Save heatmap data as .npy files (fast; render plots separately)."""
    n_cells_per_dim = int(math.sqrt(cert['n_total_cells']))
    os.makedirs(output_dir, exist_ok=True)
    prefix = f"heatmap_{dataset_name}_m{m}_cells{n_cells}_step{step}"
    np.save(os.path.join(output_dir, f"{prefix}_01.npy"),
            cert['per_cell_stability_01'].cpu().numpy().reshape(n_cells_per_dim, n_cells_per_dim))
    np.save(os.path.join(output_dir, f"{prefix}_ce.npy"),
            cert['per_cell_stability_ce'].cpu().numpy().reshape(n_cells_per_dim, n_cells_per_dim))
    fpath = os.path.join(output_dir, f"{prefix}_01.npy")
    return fpath


# ══════════════════════════════════════════════════════════════════════
# Single configuration runner
# ══════════════════════════════════════════════════════════════════════

def run_single_config(dataset_name, m, n_cells):
    """Run one (dataset, m, n_cells) configuration and return per-step results."""
    X_train, y_train, X_test, y_test = generate_data(dataset_name, m, N_TEST, SEED)
    init_model = create_model(SEED)

    # Move to device (GPU/CPU)
    device = torch.device(DEVICE)
    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_test = X_test.to(device)
    y_test = y_test.to(device)
    init_model = init_model.to(device)
    n_params = sum(p.numel() for p in init_model.parameters())

    # Compute β values — use correct formula for each model type
    if MODEL_TYPE == "mlp":
        beta_analytical = compute_beta_mlp_sound(init_model, X_train, N_STEPS, LEARNING_RATE, CLIP_GAMMA)
        L_analytical = compute_L_mlp_sound(init_model, X_train, N_STEPS, LEARNING_RATE, CLIP_GAMMA)
    else:
        beta_analytical = compute_beta_logistic_regression(X_train)
        L_analytical = compute_L_logistic_regression(X_train)
    beta_emp_result = compute_beta_empirical(
        init_model, X_train, y_train, N_STEPS, LEARNING_RATE, CLIP_GAMMA
    )
    beta_empirical = beta_emp_result['beta_empirical']

    # Run AGT per-step
    step_certs = compute_uniform_stability_per_step(
        init_model, X_train, y_train,
        n_steps=N_STEPS, learning_rate=LEARNING_RATE, clip_gamma=CLIP_GAMMA,
        n_cells_per_dim=n_cells, x_min=0.0, x_max=1.0, n_classes=2,
        checkpoint_every=CHECKPOINT_EVERY,
    )

    # Evaluate at each step
    results = []
    all_steps = sorted(step_certs.keys())
    heatmap_steps = {1, 10, 20}  # save heatmaps at these steps

    for step in all_steps:
        nom_model = train_clamped(init_model, X_train, y_train, step, LEARNING_RATE, CLIP_GAMMA)
        true = compute_true_gen_gap(nom_model, X_train, y_train, X_test, y_test)

        cert = step_certs[step]
        hrs_ana = compute_hrs_bound(L_analytical, beta_analytical, LEARNING_RATE, step, m)
        hrs_emp = compute_hrs_bound(L_analytical, beta_empirical, LEARNING_RATE, step, m)
        hrs_hp = compute_hrs_bound_high_prob(L_analytical, beta_analytical, LEARNING_RATE, step, m, DELTA)

        row = {
            'dataset': dataset_name, 'm': m, 'n_cells': n_cells, 'step': step,
            # True gaps
            'train_err': round(true['train_err'], 6),
            'test_err': round(true['test_err'], 6),
            'gap_01': round(true['gap_01'], 6),
            'gap_ce': round(true['gap_ce'], 6),
            # AGT certificates
            'agt_expected_01': round(cert['expected_stability_01'], 6),
            'agt_expected_ce': round(cert['expected_stability_ce'], 6),
            'agt_sup_01': round(cert['stability_01'], 6),
            'agt_sup_ce': round(cert['stability_ce'], 6),
            'fraction_unstable': round(cert['fraction_unstable'], 6),
            'n_unstable_cells': cert['n_unstable_cells'],
            'n_total_cells': cert['n_total_cells'],
            'avg_param_interval_width': round(cert['avg_param_interval_width'], 10),
            # HRS bounds
            'hrs_analytical': round(hrs_ana, 6),
            'hrs_empirical': round(hrs_emp, 6),
            'hrs_high_prob': round(hrs_hp, 6),
            # Beta values
            'beta_analytical': round(beta_analytical, 6),
            'beta_empirical': round(beta_empirical, 6),
        }
        results.append(row)

        # Heatmap
        if step in heatmap_steps:
            fpath = save_heatmap(cert, X_train, y_train, dataset_name, step, m, n_cells, HEATMAP_DIR)
            if fpath:
                print(f"      Heatmap: {fpath}")

    return results


# ══════════════════════════════════════════════════════════════════════
# Dataset-level sweep
# ══════════════════════════════════════════════════════════════════════

def run_dataset_sweep(dataset_name):
    """Run all (m, n_cells) configs for one dataset."""
    configs = [(m, nc) for m in M_VALUES for nc in NCELLS_VALUES]
    n_configs = len(configs)
    all_results = []
    sweep_start = time.time()

    print(f"\n{'='*90}")
    print(f"  Dataset: {dataset_name} | {n_configs} configurations")
    print(f"{'='*90}")

    for idx, (m, n_cells) in enumerate(configs):
        config_start = time.time()
        print(f"\n  [{idx+1}/{n_configs}] {dataset_name}, m={m}, {n_cells}×{n_cells}")

        try:
            results = run_single_config(dataset_name, m, n_cells)
            all_results.extend(results)

            # Print summary for this config
            final = results[-1]
            print(f"    Step {final['step']:>2}: gap_01={final['gap_01']:+.4f}  "
                  f"AGT_01={final['agt_expected_01']:.4f}  AGT_CE={final['agt_expected_ce']:.4f}  "
                  f"HRS_hp={final['hrs_high_prob']:.4f}")

            # Soundness check
            ok_01 = final['agt_expected_01'] >= final['gap_01'] - 1e-6
            ok_ce = final['agt_expected_ce'] >= final['gap_ce'] - 1e-6
            if not ok_01 or not ok_ce:
                print(f"    ⚠️  SOUNDNESS VIOLATION: ok_01={ok_01}, ok_ce={ok_ce}")
            else:
                print(f"    ✓ Sound")

        except Exception as e:
            print(f"    ✗ FAILED: {e}")
            import traceback
            traceback.print_exc()
            continue

        # Save incremental results
        os.makedirs(RESULTS_DIR, exist_ok=True)
        outfile = os.path.join(RESULTS_DIR, f"sweep_{dataset_name}.json")
        with open(outfile, 'w') as f:
            json.dump(all_results, f, indent=2)

        # ETA
        elapsed = time.time() - config_start
        total_elapsed = time.time() - sweep_start
        avg_per_config = total_elapsed / (idx + 1)
        eta = avg_per_config * (n_configs - idx - 1)
        print(f"    Time: {elapsed:.0f}s | ETA: {eta:.0f}s ({eta/60:.1f}min)")

    # Save — merge with existing data to avoid overwriting parallel runs
    outfile = os.path.join(RESULTS_DIR, f"sweep_{dataset_name}.json")
    existing = []
    if os.path.exists(outfile):
        try:
            with open(outfile) as f:
                existing = json.load(f)
        except (json.JSONDecodeError, IOError):
            existing = []
    # Remove any existing rows for configs we just ran, then append new
    ran_configs = set((r['m'], r['n_cells'], r['step']) for r in all_results)
    merged = [r for r in existing if (r['m'], r['n_cells'], r['step']) not in ran_configs]
    merged.extend(all_results)
    merged.sort(key=lambda r: (r['m'], r['n_cells'], r['step']))
    with open(outfile, 'w') as f:
        json.dump(merged, f, indent=2)
    print(f"\n  Saved {len(all_results)} new + {len(existing)} existing = {len(merged)} total rows to {outfile}")

    return all_results


# ══════════════════════════════════════════════════════════════════════
# Summary table
# ══════════════════════════════════════════════════════════════════════

def print_summary_table(all_results):
    """Print a summary table for the final step of each configuration."""
    print(f"\n{'='*120}")
    print("SUMMARY TABLE (Final Step)")
    print(f"{'='*120}")

    header = (f"{'Dataset':<12} {'m':>5} {'Grid':>7} | "
              f"{'Gap01':>7} {'GapCE':>7} | "
              f"{'AGT_01':>7} {'AGT_CE':>7} | "
              f"{'HRS_a':>7} {'HRS_e':>7} {'HRS_hp':>7} | "
              f"{'Sound':>5}")
    print(header)
    print("-" * len(header))

    # Group by (dataset, m, n_cells) and take the last step
    configs_seen = {}
    for row in all_results:
        key = (row['dataset'], row['m'], row['n_cells'])
        configs_seen[key] = row  # last step wins since results are ordered

    violations = 0
    for key in sorted(configs_seen.keys()):
        r = configs_seen[key]
        ok_01 = r['agt_expected_01'] >= r['gap_01'] - 1e-6
        ok_ce = r['agt_expected_ce'] >= r['gap_ce'] - 1e-6
        sound = "✓" if (ok_01 and ok_ce) else "✗"
        if not (ok_01 and ok_ce):
            violations += 1

        print(f"{r['dataset']:<12} {r['m']:>5} {r['n_cells']:>3}×{r['n_cells']:<3} | "
              f"{r['gap_01']:>+7.4f} {r['gap_ce']:>+7.4f} | "
              f"{r['agt_expected_01']:>7.4f} {r['agt_expected_ce']:>7.4f} | "
              f"{r['hrs_analytical']:>7.4f} {r['hrs_empirical']:>7.4f} {r['hrs_high_prob']:>7.4f} | "
              f"{sound:>5}")

    print(f"\nSoundness: {len(configs_seen) - violations}/{len(configs_seen)} configs sound")
    if violations:
        print(f"⚠️  {violations} soundness violation(s) detected!")


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Uniform Stability Sweep")
    parser.add_argument("--dataset", type=str, default=None,
                        choices=DATASETS,
                        help="Run only this dataset (for parallel execution)")
    parser.add_argument("--m-values", type=int, nargs="+", default=None,
                        help="Override m values (e.g. --m-values 1000)")
    parser.add_argument("--checkpoint-every", type=int, default=None,
                        help="Override checkpoint frequency (e.g. --checkpoint-every 10)")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to use (e.g. 'cuda:0', 'cpu')")
    parser.add_argument("--model", type=str, default="linear", choices=["linear", "mlp"],
                        help="Model type: 'linear' (logistic regression) or 'mlp' (2→32→ReLU→2)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("abstract_gradient_training").setLevel(logging.ERROR)

    # Apply CLI overrides
    global M_VALUES, CHECKPOINT_EVERY, DEVICE, MODEL_TYPE, RESULTS_DIR, HEATMAP_DIR
    if args.m_values:
        M_VALUES = args.m_values
    if args.checkpoint_every:
        CHECKPOINT_EVERY = args.checkpoint_every
    DEVICE = args.device
    MODEL_TYPE = args.model
    RESULTS_DIR = f"/data/mwicker/AbstractGradientGeneralization/results/stability_sweep_{MODEL_TYPE}"
    HEATMAP_DIR = os.path.join(RESULTS_DIR, "heatmaps")

    datasets_to_run = [args.dataset] if args.dataset else DATASETS
    global_start = time.time()
    all_results = []

    print(f"Uniform Stability Sweep")
    print(f"  Datasets: {datasets_to_run}")
    print(f"  m values: {M_VALUES}")
    print(f"  Grid sizes: {NCELLS_VALUES}")
    print(f"  Steps: {N_STEPS}, lr={LEARNING_RATE}, γ={CLIP_GAMMA}")
    print(f"  Total configs per dataset: {len(M_VALUES) * len(NCELLS_VALUES)}")

    for ds_name in datasets_to_run:
        results = run_dataset_sweep(ds_name)
        all_results.extend(results)

    # Save combined results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if len(datasets_to_run) > 1:
        combined_file = os.path.join(RESULTS_DIR, "sweep_combined.json")
        with open(combined_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nCombined results: {combined_file}")

    # Summary
    print_summary_table(all_results)

    total_time = time.time() - global_start
    print(f"\nTotal time: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"Timestamp: {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()
