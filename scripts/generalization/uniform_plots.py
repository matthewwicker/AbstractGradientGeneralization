#!/usr/bin/env python3
"""
Uniform Stability Plots — Reproduces the 4 reference plot types exactly.

Reads results from uniform_experiments_<dataset>.json and creates:
  1. CE Bounds vs m (linear scale, T=20)    — with red fill between AGB and True CE Gap
  2. CE Bounds vs m (log scale, T=20)
  3. CE Bounds vs T (linear scale, m=1000)  — with red fill
  4. CE Bounds vs T (log scale, m=5000)

Usage:
    python scripts/generalization/uniform_plots.py
"""

import os
import sys
import json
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
    'legend.fontsize': 10,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'lines.linewidth': 2.0,
    'lines.markersize': 7,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})

RESULTS_DIR = "/data/mwicker/AbstractGradientGeneralization/results"
FIGURE_DIR = "/data/mwicker/AbstractGradientGeneralization/figure/uniform"

DATASETS = ["half_moons", "blobs", "circles"]
DATASET_LABELS = {"half_moons": "Half-Moons", "blobs": "Blobs", "circles": "Circles"}

# Colours matching reference plots
C_TRUE = 'black'     # True CE Gap
C_AGB  = 'red'       # AGB (ours)
C_HRS_A = 'blue'     # HRS Analytical
C_HRS_E = 'green'    # HRS Empirical


def load_results(dataset):
    path = os.path.join(RESULTS_DIR, f"uniform_experiments_{dataset}.json")
    if not os.path.exists(path):
        print(f"  ⚠ {path} not found, skipping")
        return None
    with open(path) as f:
        return json.load(f)


def group_by(recs, key):
    groups = {}
    for r in recs:
        groups.setdefault(r[key], []).append(r)
    return groups


# ═══════════════════════════════════════════════════════════════════════
# Plot 1 & 2: CE Bounds vs m (at fixed T)
# ═══════════════════════════════════════════════════════════════════════

def plot_bounds_vs_m(all_data, T_fixed, fig_dir, n_batches_label=""):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), squeeze=False)
    axes = axes[0]

    for idx, ds in enumerate(DATASETS):
        ax = axes[idx]
        recs = all_data.get(ds)
        if recs is None:
            ax.set_title(DATASET_LABELS[ds])
            continue

        # Filter to T=T_fixed
        subset = [r for r in recs if r['T'] == T_fixed]
        subset.sort(key=lambda r: r['m'])

        if not subset:
            ax.set_title(DATASET_LABELS[ds])
            continue

        m_vals    = [r['m'] for r in subset]
        true_gap  = [abs(r['true_ce_gap']) for r in subset]
        agb_ce    = [r['agb_ce'] for r in subset]
        hrs_ana   = [r['hrs_analytical'] for r in subset]
        hrs_emp   = [r['hrs_empirical'] for r in subset]

        # Lines
        ax.plot(m_vals, true_gap, 'o-', color=C_TRUE, label='True CE Gap', zorder=6, ms=5)
        ax.plot(m_vals, agb_ce, 's--', color=C_AGB, label='AGB (ours)', zorder=5, ms=5)
        ax.plot(m_vals, hrs_ana, '^-.', color=C_HRS_A, label='HRS Analytical', zorder=4, ms=5)
        ax.plot(m_vals, hrs_emp, 'D-', color=C_HRS_E, label='HRS Empirical', zorder=4, ms=5)


        ax.set_xlabel('m (sample size)')
        if idx == 0:
            ax.set_ylabel(f'CE Bound at T={T_fixed}')
        ax.set_title(DATASET_LABELS[ds])

        ax.set_xscale('log')
        ax.set_yscale('log')

        if idx == 0:
            ax.legend(loc='upper right', frameon=True, fancybox=True, framealpha=0.9, fontsize=9)

    n_label = n_batches_label if n_batches_label else ""
    title = f"MLP (2→32→ReLU→2): CE Bounds vs Sample Size m (T={T_fixed}, {N_CELLS}×{N_CELLS} grid){n_label}"
    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()

    suffix = f"{n_batches_label.replace(' ', '_')}"
    for ext in ['pdf', 'png']:
        path = os.path.join(fig_dir, f"ce_vs_m_T{T_fixed}{suffix}.{ext}")
        fig.savefig(path, dpi=300 if ext == 'pdf' else 150)
    plt.close(fig)
    print(f"  ✓ ce_vs_m_T{T_fixed}{suffix}")


# ═══════════════════════════════════════════════════════════════════════
# Plot 3 & 4: CE Bounds vs T (at fixed m)
# ═══════════════════════════════════════════════════════════════════════

def plot_bounds_vs_T(all_data, m_fixed, fig_dir, n_batches_label=""):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), squeeze=False)
    axes = axes[0]

    for idx, ds in enumerate(DATASETS):
        ax = axes[idx]
        recs = all_data.get(ds)
        if recs is None:
            ax.set_title(DATASET_LABELS[ds])
            continue

        subset = [r for r in recs if r['m'] == m_fixed]
        subset.sort(key=lambda r: r['T'])

        if not subset:
            ax.set_title(DATASET_LABELS[ds])
            continue

        T_vals   = [r['T'] for r in subset]
        true_gap = [abs(r['true_ce_gap']) for r in subset]
        agb_ce   = [r['agb_ce'] for r in subset]
        hrs_ana  = [r['hrs_analytical'] for r in subset]
        hrs_emp  = [r['hrs_empirical'] for r in subset]

        ax.plot(T_vals, true_gap, 'o-', color=C_TRUE, label='True CE Gap', zorder=6, ms=5)
        ax.plot(T_vals, agb_ce, 's--', color=C_AGB, label='AGB (ours)', zorder=5, ms=5)
        ax.plot(T_vals, hrs_ana, '^-.', color=C_HRS_A, label='HRS Analytical', zorder=4, ms=5)
        ax.plot(T_vals, hrs_emp, 'D-', color=C_HRS_E, label='HRS Empirical', zorder=4, ms=5)

        ax.set_xlabel('Training Step (T)')
        if idx == 0:
            ax.set_ylabel('CE Gen. Gap / Bound')
        ax.set_title(DATASET_LABELS[ds])

        ax.set_yscale('log')

        if idx == 0:
            ax.legend(loc='upper left', frameon=True, fancybox=True, framealpha=0.9, fontsize=9)

    n_label = n_batches_label if n_batches_label else ""
    title = f"MLP (2→32→ReLU→2): CE Bounds vs T (m={m_fixed}, {N_CELLS}×{N_CELLS} grid){n_label}"
    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()

    suffix = f"{n_batches_label.replace(' ', '_')}"
    for ext in ['pdf', 'png']:
        path = os.path.join(fig_dir, f"ce_vs_T_m{m_fixed}{suffix}.{ext}")
        fig.savefig(path, dpi=300 if ext == 'pdf' else 150)
    plt.close(fig)
    print(f"  ✓ ce_vs_T_m{m_fixed}{suffix}")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

N_CELLS = 100  # for labels

def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)

    # Load all results
    all_data = {}
    for ds in DATASETS:
        recs = load_results(ds)
        if recs:
            all_data[ds] = recs
            print(f"Loaded {len(recs)} records for {ds}")

    if not all_data:
        print("No results found. Run uniform_experiments.py first.")
        return

    print(f"\nGenerating figures in {FIGURE_DIR}")
    print("-" * 60)

    # Plot 1: CE vs m (T=20)
    plot_bounds_vs_m(all_data, T_fixed=20, fig_dir=FIGURE_DIR)

    # Plot 2: CE vs T (m=1000)
    plot_bounds_vs_T(all_data, m_fixed=1000, fig_dir=FIGURE_DIR)

    # Plot 3: CE vs T (m=5000)
    plot_bounds_vs_T(all_data, m_fixed=5000, fig_dir=FIGURE_DIR)

    print(f"\n✅ All figures saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
