#!/usr/bin/env python3
"""
Data-Dependent Plots — MNIST Even-Odd.
Plots AGB-DD (with and without Hoeffding correction), KL, and True CE Gap.

Usage:
    python scripts/generalization/datadependent_plots.py
"""

import os
import json
import math
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import scienceplots
    plt.style.use(['science', 'no-latex', 'grid'])
except ImportError:
    pass

plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'axes.titlesize': 16,
    'legend.fontsize': 11,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'lines.linewidth': 2.0,
    'lines.markersize': 7,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})

RESULTS_PATH = "/data/mwicker/AbstractGradientGeneralization/results/datadependent_mnist.json"
FIGURE_DIR = "/data/mwicker/AbstractGradientGeneralization/figure/datadependent"

# Hoeffding params
HOEFFDING_B = 0.5
HOEFFDING_DELTA = 0.25

C_TRUE = 'black'
C_AGB  = 'red'
C_AGB_CORR = 'darkred'
C_KL   = 'blue'


def load_results():
    if not os.path.exists(RESULTS_PATH):
        print(f"⚠ {RESULTS_PATH} not found")
        return None
    with open(RESULTS_PATH) as f:
        return json.load(f)


def hoeffding_correction(n_val):
    return HOEFFDING_B * math.sqrt(math.log(1.0 / HOEFFDING_DELTA) / (2.0 * n_val))


def plot_bounds_vs_batch_size(recs, epoch_fixed, fig_dir):
    subset = [r for r in recs if r['epoch'] == epoch_fixed]
    subset.sort(key=lambda r: r['batch_size'])
    if not subset:
        return

    n_val = subset[0].get('n_val', 10000)
    h_corr = hoeffding_correction(n_val)

    b_vals   = [r['batch_size'] for r in subset]
    true_gap = [max(abs(r['true_ce_gap']), 1e-10) for r in subset]
    agb_raw  = [r['agb_dd_ce'] for r in subset]
    agb_corr = [r['agb_dd_ce'] + h_corr for r in subset]
    kl       = [r.get('kl_nonconvex', r.get('kl_nonconvex_kl', 0)) for r in subset]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(b_vals, true_gap, 'o-', color=C_TRUE, label='|True CE Gap|', zorder=6, ms=6)
    ax.plot(b_vals, agb_raw, 's--', color=C_AGB, label='AGB-DD (raw)', zorder=5, ms=6)
    ax.plot(b_vals, agb_corr, 's-', color=C_AGB_CORR, label=f'AGB-DD + Hoeffding', zorder=4, ms=6)
    ax.plot(b_vals, kl, '^-.', color=C_KL, label='KL Non-convex', zorder=3, ms=6)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Batch Size (b)')
    ax.set_ylabel(f'CE Bound (epoch {epoch_fixed})')
    ax.set_title(f'MNIST: CE Bounds vs Batch Size (m=60K, {epoch_fixed} epochs)')
    ax.legend(loc='best', frameon=True, fancybox=True, framealpha=0.9)
    plt.tight_layout()
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(fig_dir, f"mnist_ce_vs_batchsize_ep{epoch_fixed}.{ext}"),
                    dpi=300 if ext == 'pdf' else 150)
    plt.close(fig)
    print(f"  ✓ mnist_ce_vs_batchsize_ep{epoch_fixed}")


def plot_bounds_vs_epoch(recs, batch_size_fixed, fig_dir):
    subset = [r for r in recs if r['batch_size'] == batch_size_fixed]
    subset.sort(key=lambda r: r['epoch'])
    if not subset:
        return

    n_val = subset[0].get('n_val', 10000)
    h_corr = hoeffding_correction(n_val)

    epochs   = [r['epoch'] for r in subset]
    true_gap = [max(abs(r['true_ce_gap']), 1e-10) for r in subset]
    agb_raw  = [r['agb_dd_ce'] for r in subset]
    agb_corr = [r['agb_dd_ce'] + h_corr for r in subset]
    kl       = [r.get('kl_nonconvex', r.get('kl_nonconvex_kl', 0)) for r in subset]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(epochs, true_gap, 'o-', color=C_TRUE, label='|True CE Gap|', zorder=6, ms=6)
    ax.plot(epochs, agb_raw, 's--', color=C_AGB, label='AGB-DD (raw)', zorder=5, ms=6)
    ax.plot(epochs, agb_corr, 's-', color=C_AGB_CORR, label=f'AGB-DD + Hoeffding', zorder=4, ms=6)
    ax.plot(epochs, kl, '^-.', color=C_KL, label='KL Non-convex', zorder=3, ms=6)

    ax.set_yscale('log')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('CE Gen. Gap / Bound')
    ax.set_title(f'MNIST: CE Bounds vs Epoch (b={batch_size_fixed}, m=60K)')
    ax.legend(loc='upper left', frameon=True, fancybox=True, framealpha=0.9)
    plt.tight_layout()
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(fig_dir, f"mnist_ce_vs_epoch_b{batch_size_fixed}.{ext}"),
                    dpi=300 if ext == 'pdf' else 150)
    plt.close(fig)
    print(f"  ✓ mnist_ce_vs_epoch_b{batch_size_fixed}")


def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)
    recs = load_results()
    if recs is None:
        return

    n_val = recs[0].get('n_val', 10000)
    h_corr = hoeffding_correction(n_val)

    print(f"Loaded {len(recs)} records")
    batch_sizes = sorted(set(r['batch_size'] for r in recs))
    epochs = sorted(set(r['epoch'] for r in recs))
    print(f"  Batch sizes: {batch_sizes}")
    print(f"  Epochs: {epochs}")
    print(f"  Hoeffding: B={HOEFFDING_B}, δ={HOEFFDING_DELTA}, correction={h_corr:.6f}")

    print(f"\nGenerating figures in {FIGURE_DIR}")
    print("-" * 60)

    max_epoch = max(epochs)
    plot_bounds_vs_batch_size(recs, epoch_fixed=max_epoch, fig_dir=FIGURE_DIR)

    for b in batch_sizes:
        plot_bounds_vs_epoch(recs, batch_size_fixed=b, fig_dir=FIGURE_DIR)

    # Summary table
    print(f"\n{'='*90}")
    print(f"  Summary (epoch {max_epoch}, Hoeffding B={HOEFFDING_B} δ={HOEFFDING_DELTA})")
    print(f"{'='*90}")
    print(f"  {'Batch':>6s} | {'AGB raw':>9s} | {'+ Hoeff':>9s} | {'AGB Total':>9s} | {'KL':>9s} | {'|True Gap|':>10s}")
    print(f"  {'-'*70}")
    for r in sorted([r for r in recs if r['epoch'] == max_epoch], key=lambda x: x['batch_size']):
        agb = r['agb_dd_ce']
        kl = r.get('kl_nonconvex', r.get('kl_nonconvex_kl', 0))
        print(f"  {r['batch_size']:6d} | {agb:9.6f} | {h_corr:9.6f} | {agb+h_corr:9.6f} | {kl:9.6f} | {abs(r['true_ce_gap']):10.6f}")

    print(f"\n✅ All figures saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
