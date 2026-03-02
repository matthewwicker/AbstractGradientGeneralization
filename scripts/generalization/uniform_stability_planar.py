"""
Uniform Stability Generalization Bounds — Planar Datasets

Certifies the uniform stability generalization bound from Bousquet & Elisseeff /
Hardt et al. (2016) using AGT with input-space discretization.

For each (dataset, m, step) triple, compares:
  1. True generalization error (0-1 and CE loss gaps on a test set)
  2. AGT 0-1 loss certificate (unique to AGT — directly bounds accuracy gap)
  3. AGT CE loss certificate (comparable to HRS)
  4. HRS bound with analytical β (spectral norm)
  5. HRS bound with empirical β (max + 3σ)

Also produces a heatmap showing which input regions are certified stable/unstable.

Usage:
    source /vol/bitbucket/mwicker/antigravity-env/bin/activate
    python scripts/generalization/uniform_stability_planar.py \
        --dataset half_moons --m 1000 --n_steps 10 --n_cells 50
"""

import sys
import os
import copy
import math
import json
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
    compute_beta_empirical,
)

# ──────────────────────────────────────────────────────────────────────
# Configuration defaults
# ──────────────────────────────────────────────────────────────────────
LEARNING_RATE = 0.5
CLIP_GAMMA = 1.0
DELTA = 0.05
SEED = 42
N_TEST = 500          # test set size for true gen gap
N_CELLS_PER_DIM = 50  # discretization resolution
CHECKPOINT_EVERY = 1  # compute certificate every N steps


def parse_args():
    parser = argparse.ArgumentParser(description="Uniform Stability Planar Experiments")
    parser.add_argument("--dataset", type=str, default="half_moons",
                        choices=["blobs", "half_moons", "circles"],
                        help="Dataset to use")
    parser.add_argument("--m", type=int, default=1000,
                        help="Training set size")
    parser.add_argument("--n_steps", type=int, default=20,
                        help="Number of training steps (full-batch)")
    parser.add_argument("--n_cells", type=int, default=N_CELLS_PER_DIM,
                        help="Discretization cells per dimension")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--clip_gamma", type=float, default=CLIP_GAMMA)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--checkpoint_every", type=int, default=CHECKPOINT_EVERY)
    parser.add_argument("--mlp_hidden", type=int, default=0,
                        help="Hidden layer size for MLP (0 = logistic regression)")
    parser.add_argument("--output_dir", type=str,
                        default="/data/mwicker/output/uniform_stability")
    return parser.parse_args()


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    agt_logger = logging.getLogger("abstract_gradient_training")
    agt_logger.setLevel(logging.WARNING)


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

    # Normalize to [0, 1] in each dimension
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X = (X - X_min) / (X_max - X_min + 1e-10)

    # Split into train and test
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    X_train = torch.tensor(X_train, dtype=torch.float64)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float64)
    y_test = torch.tensor(y_test, dtype=torch.long)

    return X_train, y_train, X_test, y_test


def create_model(seed, mlp_hidden=0):
    """Create a model: logistic regression or single-hidden-layer MLP."""
    torch.manual_seed(seed)
    if mlp_hidden > 0:
        return torch.nn.Sequential(
            torch.nn.Linear(2, mlp_hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(mlp_hidden, 2),
        ).double()
    return torch.nn.Sequential(torch.nn.Linear(2, 2)).double()


def clamped_sgd_step(model, X, y, lr, clip_gamma):
    """One step of per-sample clamped SGD matching AGT semantics."""
    n = X.shape[0]
    params = list(model.parameters())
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


def train_clamped(model, X_train, y_train, n_steps, lr, clip_gamma):
    """Train model with clamped SGD for n_steps full-batch steps."""
    model = copy.deepcopy(model)
    for _ in range(n_steps):
        clamped_sgd_step(model, X_train, y_train, lr, clip_gamma)
    return model


def compute_true_gen_gap(model, X_train, y_train, X_test, y_test):
    """Compute actual generalization gaps for both 0-1 and CE loss."""
    with torch.no_grad():
        # 0-1 loss
        train_err = (model(X_train).argmax(dim=1) != y_train).float().mean().item()
        test_err = (model(X_test).argmax(dim=1) != y_test).float().mean().item()
        gap_01 = test_err - train_err

        # Cross-entropy loss
        ce_train = torch.nn.functional.cross_entropy(model(X_train), y_train).item()
        ce_test = torch.nn.functional.cross_entropy(model(X_test), y_test).item()
        gap_ce = ce_test - ce_train

    return {
        'train_err': train_err, 'test_err': test_err, 'gap_01': gap_01,
        'ce_train': ce_train, 'ce_test': ce_test, 'gap_ce': gap_ce,
    }


def plot_stability_heatmap(cert, X_train, y_train, dataset_name, step, m, output_dir):
    """Plot a heatmap of per-cell stability overlaid with training data."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [WARN] matplotlib not available, skipping heatmap")
        return None

    n_cells_per_dim = int(math.sqrt(cert['n_total_cells']))
    cell_l = cert['cell_lower']
    cell_u = cert['cell_upper']
    extent = [cell_l[:, 0].min().item(), cell_u[:, 0].max().item(),
              cell_l[:, 1].min().item(), cell_u[:, 1].max().item()]
    X_np = X_train.numpy()
    y_np = y_train.numpy()
    colors = ['#2196F3', '#FF5722']

    # Two-panel figure: 0-1 loss and CE loss
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Panel 1: 0-1 loss stability
    stab_01 = cert['per_cell_stability_01'].numpy().reshape(n_cells_per_dim, n_cells_per_dim)
    im0 = axes[0].imshow(stab_01.T, origin='lower', extent=extent, aspect='auto',
                         cmap='RdYlGn_r', vmin=0, vmax=1, alpha=0.6)
    for cls in [0, 1]:
        mask = y_np == cls
        axes[0].scatter(X_np[mask, 0], X_np[mask, 1], c=colors[cls], s=15,
                        edgecolors='white', linewidths=0.3, label=f'Class {cls}', zorder=5)
    cbar0 = plt.colorbar(im0, ax=axes[0])
    cbar0.set_label('0-1 Stability', fontsize=11)
    n_unstable = cert['n_unstable_cells']
    n_total = cert['n_total_cells']
    axes[0].set_title(f"0-1 Loss | Unstable: {n_unstable}/{n_total} "
                      f"({100*n_unstable/n_total:.1f}%)", fontsize=13)
    axes[0].set_xlabel('$x_1$', fontsize=12)
    axes[0].set_ylabel('$x_2$', fontsize=12)
    axes[0].legend(loc='upper right', fontsize=9)

    # Panel 2: CE loss stability
    stab_ce = cert['per_cell_stability_ce'].numpy().reshape(n_cells_per_dim, n_cells_per_dim)
    im1 = axes[1].imshow(stab_ce.T, origin='lower', extent=extent, aspect='auto',
                         cmap='Reds', vmin=0, alpha=0.6)
    for cls in [0, 1]:
        mask = y_np == cls
        axes[1].scatter(X_np[mask, 0], X_np[mask, 1], c=colors[cls], s=15,
                        edgecolors='white', linewidths=0.3, label=f'Class {cls}', zorder=5)
    cbar1 = plt.colorbar(im1, ax=axes[1])
    cbar1.set_label('CE Stability', fontsize=11)
    axes[1].set_title(f"CE Loss | E[ε]={cert['expected_stability_ce']:.4f}, "
                      f"sup={cert['stability_ce']:.4f}", fontsize=13)
    axes[1].set_xlabel('$x_1$', fontsize=12)
    axes[1].set_ylabel('$x_2$', fontsize=12)
    axes[1].legend(loc='upper right', fontsize=9)

    fig.suptitle(f"{dataset_name} | m={m}, step={step}", fontsize=15, fontweight='bold')
    fig.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    fname = f"heatmap_{dataset_name}_m{m}_step{step}.png"
    fpath = os.path.join(output_dir, fname)
    fig.savefig(fpath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Heatmap saved: {fpath}")
    return fpath


def main():
    args = parse_args()
    setup_logging()

    model_type = f"MLP(2→{args.mlp_hidden}→2)" if args.mlp_hidden > 0 else "LogReg(2→2)"
    print("=" * 120)
    print(f"Uniform Stability Experiment: {args.dataset}, m={args.m}, {model_type}")
    print("=" * 120)

    # ── Generate data ────────────────────────────────────────────────
    X_train, y_train, X_test, y_test = generate_data(
        args.dataset, args.m, N_TEST, args.seed
    )
    init_model = create_model(args.seed, mlp_hidden=args.mlp_hidden)
    n_params = sum(p.numel() for p in init_model.parameters())

    print(f"\nConfig:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Model: {model_type}, d={n_params}")
    print(f"  m={args.m}, n_test={N_TEST}")
    print(f"  lr={args.lr}, clip_gamma={args.clip_gamma}, n_steps={args.n_steps}")
    print(f"  Grid: {args.n_cells}x{args.n_cells} = {args.n_cells**2} cells")

    # ── Compute baselines ────────────────────────────────────────────
    if args.mlp_hidden == 0:
        beta_analytical = compute_beta_logistic_regression(X_train)
        print(f"\nSmoothing constants:")
        print(f"  β_analytical (spectral, logreg): {beta_analytical:.4f}")
    else:
        beta_analytical = None
        print(f"\nSmoothing constants:")
        print(f"  β_analytical: N/A (only valid for logistic regression)")

    beta_emp_result = compute_beta_empirical(
        init_model, X_train, y_train, args.n_steps, args.lr, args.clip_gamma
    )
    beta_empirical = beta_emp_result['beta_empirical']
    print(f"  β_empirical (max+3σ): {beta_empirical:.4f}")

    # ── Run AGT with per-step certificates ───────────────────────────
    header = (f"{'Step':>5} | {'TrnErr':>6} {'TstErr':>6} {'Gap01':>6} {'GapCE':>7} | "
              f"{'AGT_01':>7} {'AGT_CE':>7} {'Un%':>5} | "
              f"{'HRS_a':>6} {'HRS_e':>6} {'HRS_hp':>7}")
    print(f"\n{header}")
    print("-" * len(header))

    step_certs = compute_uniform_stability_per_step(
        init_model, X_train, y_train,
        n_steps=args.n_steps,
        learning_rate=args.lr,
        clip_gamma=args.clip_gamma,
        n_cells_per_dim=args.n_cells,
        x_min=0.0, x_max=1.0,
        n_classes=2,
        checkpoint_every=args.checkpoint_every,
    )

    # For each checkpoint, also compute baselines and true gen gap
    results = []
    heatmap_steps = set()

    # Determine which steps get heatmaps (first, last, every 5th)
    all_steps = sorted(step_certs.keys())
    for s in all_steps:
        if s == 1 or s == all_steps[-1] or s % 5 == 0:
            heatmap_steps.add(s)

    for step in all_steps:
        # Train nominal model to this step for true gen gap
        nom_model = train_clamped(init_model, X_train, y_train, step, args.lr, args.clip_gamma)
        true = compute_true_gen_gap(nom_model, X_train, y_train, X_test, y_test)

        cert = step_certs[step]
        agt_01 = cert['expected_stability_01']
        agt_ce = cert['expected_stability_ce']
        frac_unstable = cert['fraction_unstable']

        # HRS bounds (these bound CE loss gap, comparable to agt_ce)
        hrs_ana = compute_hrs_bound(beta_analytical, args.lr, step, args.m) if beta_analytical else None
        hrs_emp = compute_hrs_bound(beta_empirical, args.lr, step, args.m)
        hrs_hp = compute_hrs_bound_high_prob(
            beta_analytical if beta_analytical else beta_empirical,
            args.lr, step, args.m, DELTA
        )

        hrs_ana_str = f"{hrs_ana:>6.4f}" if hrs_ana is not None else "   N/A"
        print(f"{step:>5} | {true['train_err']:>6.4f} {true['test_err']:>6.4f} "
              f"{true['gap_01']:>6.4f} {true['gap_ce']:>7.4f} | "
              f"{agt_01:>7.4f} {agt_ce:>7.4f} {100*frac_unstable:>4.1f}% | "
              f"{hrs_ana_str} {hrs_emp:>6.4f} {hrs_hp:>7.4f}")

        step_result = {
            'step': step,
            **true,
            'agt_expected_01': agt_01,
            'agt_expected_ce': agt_ce,
            'agt_sup_01': cert['stability_01'],
            'agt_sup_ce': cert['stability_ce'],
            'fraction_unstable': frac_unstable,
            'n_unstable_cells': cert['n_unstable_cells'],
            'n_total_cells': cert['n_total_cells'],
            'avg_param_interval_width': cert['avg_param_interval_width'],
            'hrs_analytical': hrs_ana,
            'hrs_empirical': hrs_emp,
            'hrs_high_prob': hrs_hp,
        }
        results.append(step_result)

        # Save heatmap for selected steps
        if step in heatmap_steps:
            plot_stability_heatmap(
                cert, X_train, y_train,
                args.dataset, step, args.m, args.output_dir
            )

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 120)
    print("SUMMARY")
    print("=" * 120)
    print(f"  Dataset: {args.dataset}, m={args.m}, model={model_type}")
    ba_str = f"{beta_analytical:.4f}" if beta_analytical else "N/A"
    print(f"  β_analytical={ba_str}, β_empirical={beta_empirical:.4f}")

    final = results[-1]
    print(f"\n  Final step ({final['step']}):")
    print(f"    True 0-1 gap:        {final['gap_01']:.4f}")
    print(f"    True CE gap:         {final['gap_ce']:.4f}")
    print(f"    AGT E[ε] (0-1):      {final['agt_expected_01']:.4f}")
    print(f"    AGT E[ε] (CE):       {final['agt_expected_ce']:.4f}")
    if final['hrs_analytical'] is not None:
        print(f"    HRS (analytical β):  {final['hrs_analytical']:.4f}")
    else:
        print(f"    HRS (analytical β):  N/A (not valid for MLP)")
    print(f"    HRS (empirical β):   {final['hrs_empirical']:.4f}")
    print(f"    HRS (high-prob):     {final['hrs_high_prob']:.4f}")

    # Soundness checks
    print(f"\n  Soundness checks:")
    ok_01 = final['agt_expected_01'] >= final['gap_01'] - 1e-6
    print(f"    AGT 0-1 ({final['agt_expected_01']:.4f}) >= 0-1 gap ({final['gap_01']:.4f}): "
          f"{'✓' if ok_01 else '✗'}")
    ok_ce = final['agt_expected_ce'] >= final['gap_ce'] - 1e-6
    print(f"    AGT CE  ({final['agt_expected_ce']:.4f}) >= CE gap  ({final['gap_ce']:.4f}): "
          f"{'✓' if ok_ce else '✗'}")
    if final['hrs_analytical'] is not None:
        ok_hrs = final['hrs_analytical'] >= final['gap_ce'] - 1e-6
        print(f"    HRS ana ({final['hrs_analytical']:.4f}) >= CE gap  ({final['gap_ce']:.4f}): "
              f"{'✓' if ok_hrs else '✗'}")
    ok_hrs_hp = final['hrs_high_prob'] >= final['gap_ce'] - 1e-6
    print(f"    HRS hp  ({final['hrs_high_prob']:.4f}) >= CE gap  ({final['gap_ce']:.4f}): "
          f"{'✓' if ok_hrs_hp else '✗'}")

    # ── Save results ─────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(
        args.output_dir,
        f"results_{args.dataset}_m{args.m}_steps{args.n_steps}.json"
    )
    output = {
        'config': {
            'dataset': args.dataset,
            'm': args.m,
            'n_steps': args.n_steps,
            'n_cells': args.n_cells,
            'lr': args.lr,
            'clip_gamma': args.clip_gamma,
            'seed': args.seed,
            'n_test': N_TEST,
        },
        'beta_analytical': beta_analytical,
        'beta_empirical': beta_empirical,
        'per_step_results': results,
        'timestamp': datetime.now().isoformat(),
    }
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved: {out_path}")


if __name__ == "__main__":
    main()
