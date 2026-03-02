#!/usr/bin/env python3
"""Plot pointwise stability results from ranked AGB experiments."""

import json
import os
import numpy as np
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 16, 'axes.titlesize': 20, 'axes.labelsize': 18,
    'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 13,
    'figure.titlesize': 22,
})

RESULTS_DIR = "/data/mwicker/AbstractGradientGeneralization/results"
OUTPUT_DIR = "/data/mwicker/AbstractGradientGeneralization/results/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Colors
C_RANK1 = '#e74c3c'      # red - worst case
C_RANK25 = '#ff9800'      # orange
C_RANK50 = '#4caf50'      # green
C_RANK75 = '#2196f3'      # blue
C_RANK100 = '#9c27b0'     # purple - best case
C_GAP = '#333333'          # true gap
C_UNIFORM = '#e74c3c'     # uniform bound
C_POINTWISE = '#2196f3'   # pointwise RMS bound

RANK_COLORS = [C_RANK1, C_RANK25, C_RANK50, C_RANK75, C_RANK100]
RANK_MARKERS = ['o', 's', 'D', '^', 'v']


def load_results(batch_size, tag=""):
    suffix = f"_{tag}" if tag else ""
    path = os.path.join(RESULTS_DIR, f"pointwise_mnist_b{batch_size}{suffix}.json")
    with open(path) as f:
        return json.load(f)


def compute_piecewise_rms(ranked_stabilities, ranks, n):
    K = len(ranks)
    sum_sq = 0.0
    for j in range(K):
        if j + 1 < K:
            count = ranks[j + 1] - ranks[j]
        else:
            count = n - ranks[j] + 1
        sum_sq += count * ranked_stabilities[j] ** 2
    return math.sqrt(sum_sq / n)


def plot_stability_vs_epoch(data, batch_size):
    """Plot 1: Per-rank stability (β_r) vs epoch."""
    epochs_data = data['epochs']
    ranks = data['config']['ranks']
    n_epochs = data['config']['n_epochs']
    epochs = list(range(1, n_epochs + 1))

    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot true CE gap
    gaps = [abs(epochs_data[str(e)]['ce_gap']) for e in epochs]
    ax.plot(epochs, gaps, 'k-o', ms=7, lw=2.5, label='|True CE Gap|', zorder=10)

    # Plot each rank
    for r_idx, r in enumerate(ranks):
        stabs = [epochs_data[str(e)]['per_rank'][r_idx]['agb_dd_ce'] for e in epochs]
        ax.plot(epochs, stabs, color=RANK_COLORS[r_idx], marker=RANK_MARKERS[r_idx],
                ms=7, lw=2, label=f'β (rank {r})', linestyle='--')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('CE Stability Bound')
    ax.set_title(f'MNIST Even-Odd — Per-Rank Stability (b={batch_size})', fontweight='bold')
    ax.legend(loc='upper left', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.5, n_epochs + 0.5)
    fig.tight_layout()

    fname = f"pointwise_stability_vs_epoch_b{batch_size}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_uniform_vs_pointwise(data, batch_size):
    """Plot 2: Uniform β_1 bound vs Piecewise RMS bound vs true gap over epochs."""
    epochs_data = data['epochs']
    ranks = data['config']['ranks']
    n_epochs = data['config']['n_epochs']
    m = data['config']['m']
    epochs = list(range(1, n_epochs + 1))

    # Hoeffding correction
    hoeffding_B = 0.5
    hoeffding_delta = 0.25
    n_test = 10000
    hoeffding_corr = hoeffding_B * math.sqrt(math.log(1.0 / hoeffding_delta) / (2.0 * n_test))

    fig, ax = plt.subplots(figsize=(10, 7))

    gaps = [abs(epochs_data[str(e)]['ce_gap']) for e in epochs]
    uniforms = []
    pointwise_rms = []

    for e in epochs:
        per_rank = epochs_data[str(e)]['per_rank']
        ranked_stabs = [c['agb_dd_ce'] for c in per_rank]
        uniforms.append(ranked_stabs[0])  # rank 1 = worst case
        pointwise_rms.append(compute_piecewise_rms(ranked_stabs, ranks, m))

    # With Hoeffding correction
    uniforms_h = [u + hoeffding_corr for u in uniforms]
    pointwise_h = [p + hoeffding_corr for p in pointwise_rms]

    ax.plot(epochs, gaps, 'k-o', ms=7, lw=2.5, label='|True CE Gap|', zorder=10)
    ax.plot(epochs, uniforms, color=C_UNIFORM, marker='s', ms=7, lw=2,
            linestyle='--', label='Uniform β₁')
    ax.plot(epochs, pointwise_rms, color=C_POINTWISE, marker='D', ms=7, lw=2,
            linestyle='--', label='Pointwise RMS')
    ax.fill_between(epochs, pointwise_rms, uniforms, alpha=0.15, color='#2196f3',
                    label='Improvement')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('CE Generalization Bound')
    ax.set_title(f'MNIST Even-Odd — Uniform vs Pointwise Bound (b={batch_size})',
                 fontweight='bold')
    ax.legend(loc='upper left', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.5, n_epochs + 0.5)
    fig.tight_layout()

    fname = f"pointwise_uniform_vs_rms_b{batch_size}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_rank_profile_final(data, batch_size):
    """Plot 3: Bar chart of stability at each rank at the final epoch."""
    final_epoch = str(data['config']['n_epochs'])
    per_rank = data['epochs'][final_epoch]['per_rank']
    ranks = [c['rank'] for c in per_rank]
    stabs = [c['agb_dd_ce'] for c in per_rank]
    m = data['config']['m']

    rms = compute_piecewise_rms(stabs, ranks, m)

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.bar(range(len(ranks)), stabs, color=RANK_COLORS, alpha=0.85,
                  edgecolor='black', linewidth=0.8)

    # Add RMS line
    ax.axhline(y=rms, color='navy', linestyle='-.', lw=2, label=f'Piecewise RMS = {rms:.6f}')

    ax.set_xticks(range(len(ranks)))
    ax.set_xticklabels([f'r={r}' for r in ranks])
    ax.set_xlabel('Rank')
    ax.set_ylabel('CE Stability β_r')
    ax.set_title(f'MNIST Even-Odd — Rank Profile at Epoch {final_epoch} (b={batch_size})',
                 fontweight='bold')
    ax.legend(loc='upper right', fontsize=13)
    ax.grid(True, alpha=0.2, axis='y')

    # Annotate bars
    for bar, stab in zip(bars, stabs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0002,
                f'{stab:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    fig.tight_layout()

    fname = f"pointwise_rank_profile_b{batch_size}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_width_vs_rank(data, batch_size):
    """Plot 4: Average parameter interval width per rank over epochs."""
    epochs_data = data['epochs']
    ranks = data['config']['ranks']
    n_epochs = data['config']['n_epochs']
    epochs = list(range(1, n_epochs + 1))

    fig, ax = plt.subplots(figsize=(10, 7))

    for r_idx, r in enumerate(ranks):
        widths = [epochs_data[str(e)]['per_rank'][r_idx]['avg_width'] for e in epochs]
        ax.plot(epochs, widths, color=RANK_COLORS[r_idx], marker=RANK_MARKERS[r_idx],
                ms=7, lw=2, label=f'Rank {r}')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Avg Parameter Interval Width')
    ax.set_title(f'MNIST Even-Odd — Interval Width by Rank (b={batch_size})',
                 fontweight='bold')
    ax.legend(loc='upper left', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(axis='y', style='scientific', scilimits=(-5,-5))
    ax.set_xlim(0.5, n_epochs + 0.5)
    fig.tight_layout()

    fname = f"pointwise_width_vs_epoch_b{batch_size}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


if __name__ == "__main__":
    for bs in [100]:
        path = os.path.join(RESULTS_DIR, f"pointwise_mnist_b{bs}.json")
        if not os.path.exists(path):
            print(f"⚠ No results for b={bs}, skipping")
            continue
        print(f"\n=== Batch size {bs} ===")
        data = load_results(bs)
        plot_stability_vs_epoch(data, bs)
        plot_uniform_vs_pointwise(data, bs)
        plot_rank_profile_final(data, bs)
        plot_width_vs_rank(data, bs)

    print(f"\nAll plots saved to {OUTPUT_DIR}")
