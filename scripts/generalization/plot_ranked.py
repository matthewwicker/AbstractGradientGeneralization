#!/usr/bin/env python3
"""Plot ranked data-dependent bounds for MNIST even-odd.

Supports multi-seed data: plots mean ± std across seeds.
"""

import json
import os
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 16, 'axes.titlesize': 20, 'axes.labelsize': 18,
    'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 10,
    'figure.titlesize': 22,
})

OUTPUT_DIR = "/data/mwicker/AbstractGradientGeneralization/results/figures"
RESULTS_DIR = "/data/mwicker/AbstractGradientGeneralization/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Rank colors (warm→cool for worst→best)
RANK_COLORS = ['#e74c3c', '#ff9800', '#4caf50', '#2196f3', '#9c27b0']
RANK_MARKERS = ['o', 's', 'D', '^', 'v']
RMS_COLOR = '#1a237e'  # dark navy for RMS


def aggregate_seeds(data, batch_size, epoch=None):
    """Group data by (batch_size, epoch) and compute mean/std across seeds."""
    seeds = sorted(set(r.get('seed', 42) for r in data))
    multi_seed = len(seeds) > 1

    rows = [r for r in data if r['batch_size'] == batch_size]
    if epoch is not None:
        rows = [r for r in rows if r['epoch'] == epoch]

    epochs = sorted(set(r['epoch'] for r in rows))
    result = {}
    for ep in epochs:
        ep_rows = [r for r in rows if r['epoch'] == ep]
        result[ep] = ep_rows
    return result, seeds, multi_seed


def mean_std(values):
    arr = np.array(values)
    return arr.mean(), arr.std() if len(arr) > 1 else 0.0


def plot_ce_vs_epoch(data, batch_size, prefix="ranked"):
    """CE bounds vs Epoch for a given batch size, with seed variance."""
    agg, seeds, multi_seed = aggregate_seeds(data, batch_size)
    if not agg:
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    epochs = sorted(agg.keys())

    # Get ranks from first row
    ranks = agg[epochs[0]][0]['ranks']

    # True CE gap
    gap_means = [mean_std([abs(r['true_ce_gap']) + 1e-8 for r in agg[e]]) for e in epochs]
    gap_m = [g[0] for g in gap_means]
    gap_s = [g[1] for g in gap_means]
    ax.plot(epochs, gap_m, 'k-o', ms=7, lw=2.5, label='|True CE Gap|', zorder=10)
    if multi_seed:
        ax.fill_between(epochs, np.array(gap_m)-np.array(gap_s),
                        np.array(gap_m)+np.array(gap_s), alpha=0.15, color='k')

    # Per-rank AGB lines
    for r_idx, rank in enumerate(ranks):
        vals = [mean_std([r['per_rank'][r_idx]['agb_dd_ce'] for r in agg[e]]) for e in epochs]
        m_vals = [v[0] for v in vals]
        s_vals = [v[1] for v in vals]
        ax.plot(epochs, m_vals, color=RANK_COLORS[r_idx], marker=RANK_MARKERS[r_idx],
                ms=6, lw=1.8, linestyle='--', label=f'AGB r={rank}')
        if multi_seed:
            ax.fill_between(epochs, np.array(m_vals)-np.array(s_vals),
                            np.array(m_vals)+np.array(s_vals), alpha=0.12,
                            color=RANK_COLORS[r_idx])

    # RMS line
    rms_vals = [mean_std([r['rms_ce'] for r in agg[e]]) for e in epochs]
    rms_m = [v[0] for v in rms_vals]
    rms_s = [v[1] for v in rms_vals]
    ax.plot(epochs, rms_m, color=RMS_COLOR, marker='*', ms=9, lw=2.5,
            linestyle='-', label='AGB RMS', zorder=9)
    if multi_seed:
        ax.fill_between(epochs, np.array(rms_m)-np.array(rms_s),
                        np.array(rms_m)+np.array(rms_s), alpha=0.15, color=RMS_COLOR)

    # KL and HRS baselines
    kl_vals = [mean_std([r['kl_nonconvex'] for r in agg[e]]) for e in epochs]
    hrs_vals = [mean_std([r['hrs'] for r in agg[e]]) for e in epochs]
    kl_m = [v[0] for v in kl_vals]
    hrs_m = [v[0] for v in hrs_vals]
    ax.plot(epochs, kl_m, 'c-D', ms=6, lw=2, label='KL Non-cvx')
    ax.plot(epochs, hrs_m, 'g-.^', ms=6, lw=1.5, label='HRS', alpha=0.7)

    ax.set_yscale('log')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('CE Gen. Gap / Bound')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(loc='best', fontsize=9, ncol=2)
    ax.set_xlim(0.5, len(epochs) + 0.5)

    seed_str = f" ({len(seeds)} seeds)" if multi_seed else ""
    fig.suptitle(f'MNIST Even-Odd — Ranked Bounds (b={batch_size}){seed_str}', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"{prefix}_ce_vs_epoch_b{batch_size}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_ce_vs_batchsize(data, epoch, prefix="ranked"):
    """CE bounds vs batch size at a given epoch, with seed variance."""
    batch_sizes = sorted(set(r['batch_size'] for r in data))
    seeds = sorted(set(r.get('seed', 42) for r in data))
    multi_seed = len(seeds) > 1

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    # Rank fraction labels
    rank_fracs = ['r=1', 'r=b/4', 'r=b/2', 'r=3b/4', 'r=b']

    # Collect per-rank data
    bs_valid = []
    gap_m, gap_s = [], []
    kl_m, hrs_m = [], []
    rms_m, rms_s = [], []
    rank_data_m = [[] for _ in range(5)]
    rank_data_s = [[] for _ in range(5)]

    for bs in batch_sizes:
        rows = [r for r in data if r['batch_size'] == bs and r['epoch'] == epoch]
        if not rows:
            continue
        bs_valid.append(bs)
        g = mean_std([abs(r['true_ce_gap']) + 1e-8 for r in rows])
        gap_m.append(g[0]); gap_s.append(g[1])
        k = mean_std([r['kl_nonconvex'] for r in rows])
        kl_m.append(k[0])
        h = mean_std([r['hrs'] for r in rows])
        hrs_m.append(h[0])
        rm = mean_std([r['rms_ce'] for r in rows])
        rms_m.append(rm[0]); rms_s.append(rm[1])
        for ri in range(len(rows[0]['per_rank'])):
            rv = mean_std([r['per_rank'][ri]['agb_dd_ce'] for r in rows])
            rank_data_m[ri].append(rv[0])
            rank_data_s[ri].append(rv[1])

    ax.plot(bs_valid, gap_m, 'k-o', ms=8, lw=2.5, label='|True CE Gap|', zorder=10)
    if multi_seed:
        ax.fill_between(bs_valid, np.array(gap_m)-np.array(gap_s),
                        np.array(gap_m)+np.array(gap_s), alpha=0.15, color='k')

    for ri in range(5):
        if rank_data_m[ri]:
            ax.plot(bs_valid, rank_data_m[ri], color=RANK_COLORS[ri],
                    marker=RANK_MARKERS[ri], ms=7, lw=1.8, linestyle='--',
                    label=f'AGB {rank_fracs[ri]}')
            if multi_seed:
                ax.fill_between(bs_valid, np.array(rank_data_m[ri])-np.array(rank_data_s[ri]),
                                np.array(rank_data_m[ri])+np.array(rank_data_s[ri]),
                                alpha=0.12, color=RANK_COLORS[ri])

    ax.plot(bs_valid, rms_m, color=RMS_COLOR, marker='*', ms=10, lw=2.5,
            linestyle='-', label='AGB RMS', zorder=9)
    if multi_seed:
        ax.fill_between(bs_valid, np.array(rms_m)-np.array(rms_s),
                        np.array(rms_m)+np.array(rms_s), alpha=0.15, color=RMS_COLOR)

    ax.plot(bs_valid, kl_m, 'c-D', ms=7, lw=2, label='KL Non-cvx')
    ax.plot(bs_valid, hrs_m, 'g-.^', ms=7, lw=1.5, label='HRS', alpha=0.7)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Batch size')
    ax.set_ylabel(f'CE Bound at Epoch {epoch}')
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xticks(bs_valid)
    ax.set_xticklabels([str(b) for b in bs_valid])
    ax.legend(loc='best', fontsize=9, ncol=2)

    seed_str = f" ({len(seeds)} seeds)" if multi_seed else ""
    fig.suptitle(f'MNIST Even-Odd — Bounds vs Batch Size (Epoch {epoch}){seed_str}', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"{prefix}_ce_vs_batchsize_epoch{epoch}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_bar_comparison(data, epoch, prefix="ranked"):
    """Bar chart comparing all bounds at final epoch, with error bars."""
    batch_sizes = sorted(set(r['batch_size'] for r in data))
    seeds = sorted(set(r.get('seed', 42) for r in data))
    multi_seed = len(seeds) > 1

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))

    bar_labels = ['|True Gap|', 'AGB r=1', 'AGB RMS', 'KL Non-cvx', 'HRS']
    colors = ['#333333', '#e74c3c', '#1a237e', '#00bcd4', '#4caf50']
    n_bars = len(bar_labels)
    x = np.arange(len(batch_sizes))
    width = 0.15

    for bi, (label, color) in enumerate(zip(bar_labels, colors)):
        vals_m, vals_s = [], []
        for bs in batch_sizes:
            rows = [r for r in data if r['batch_size'] == bs and r['epoch'] == epoch]
            if rows:
                if label == '|True Gap|':
                    v = mean_std([abs(r['true_ce_gap']) + 1e-8 for r in rows])
                elif label == 'AGB r=1':
                    v = mean_std([r['per_rank'][0]['agb_dd_ce'] for r in rows])
                elif label == 'AGB RMS':
                    v = mean_std([r['rms_ce'] for r in rows])
                elif label == 'KL Non-cvx':
                    v = mean_std([r['kl_nonconvex'] for r in rows])
                elif label == 'HRS':
                    v = mean_std([r['hrs'] for r in rows])
                vals_m.append(v[0]); vals_s.append(v[1])
            else:
                vals_m.append(1e-8); vals_s.append(0.0)
        offset = (bi - n_bars/2 + 0.5) * width
        yerr = vals_s if multi_seed else None
        ax.bar(x + offset, vals_m, width, label=label, color=color, alpha=0.85,
               yerr=yerr, capsize=3 if multi_seed else 0)

    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in batch_sizes])
    ax.set_xlabel('Batch Size')
    ax.set_ylabel('CE Value')
    ax.grid(True, alpha=0.2, which='both', axis='y')
    ax.legend(loc='upper right', fontsize=11)

    seed_str = f" ({len(seeds)} seeds)" if multi_seed else ""
    fig.suptitle(f'MNIST Even-Odd — All Bounds at Epoch {epoch}{seed_str}', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"{prefix}_bar_comparison.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_improvement_ratio(data, prefix="ranked"):
    """RMS/Uniform improvement ratio vs epoch, with seed variance."""
    batch_sizes = sorted(set(r['batch_size'] for r in data))
    seeds = sorted(set(r.get('seed', 42) for r in data))
    multi_seed = len(seeds) > 1
    bs_colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(batch_sizes)))

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    for bi, bs in enumerate(batch_sizes):
        rows = [r for r in data if r['batch_size'] == bs]
        if not rows:
            continue
        epochs = sorted(set(r['epoch'] for r in rows))
        ratios_ms = [mean_std([r['improvement_ratio'] for r in rows if r['epoch'] == e])
                     for e in epochs]
        ratio_m = [v[0] for v in ratios_ms]
        ratio_s = [v[1] for v in ratios_ms]
        ax.plot(epochs, ratio_m, color=bs_colors[bi], marker='o', ms=7, lw=2,
                label=f'b={bs}')
        if multi_seed:
            ax.fill_between(epochs, np.array(ratio_m)-np.array(ratio_s),
                            np.array(ratio_m)+np.array(ratio_s), alpha=0.15,
                            color=bs_colors[bi])

    ax.axhline(y=1.0, color='gray', linestyle=':', lw=1.5, alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('RMS / Uniform Ratio')
    ax.set_ylim(0.4, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=11)

    seed_str = f" ({len(seeds)} seeds)" if multi_seed else ""
    fig.suptitle(f'MNIST Even-Odd — Pointwise Improvement Ratio{seed_str}', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"{prefix}_improvement_ratio.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_ce_vs_batchsize_simple(data, epoch, prefix="ranked"):
    """Simplified CE vs batch size: only AGB r=1, KL, HRS, True Gap. For slides."""
    batch_sizes = sorted(set(r['batch_size'] for r in data))
    seeds = sorted(set(r.get('seed', 42) for r in data))
    multi_seed = len(seeds) > 1

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    bs_valid = []
    gap_m, gap_s = [], []
    agb_m, agb_s = [], []
    kl_m, kl_s = [], []
    hrs_m, hrs_s = [], []

    for bs in batch_sizes:
        rows = [r for r in data if r['batch_size'] == bs and r['epoch'] == epoch]
        if not rows:
            continue
        bs_valid.append(bs)
        g = mean_std([abs(r['true_ce_gap']) + 1e-8 for r in rows])
        gap_m.append(g[0]); gap_s.append(g[1])
        a = mean_std([r['per_rank'][0]['agb_dd_ce'] for r in rows])
        agb_m.append(a[0]); agb_s.append(a[1])
        k = mean_std([r['kl_nonconvex'] for r in rows])
        kl_m.append(k[0]); kl_s.append(k[1])
        h = mean_std([r['hrs'] for r in rows])
        hrs_m.append(h[0]); hrs_s.append(h[1])

    ax.plot(bs_valid, gap_m, 'k-o', ms=8, lw=2.5, label='|True CE Gap|', zorder=10)
    if multi_seed:
        ax.fill_between(bs_valid, np.array(gap_m)-np.array(gap_s),
                        np.array(gap_m)+np.array(gap_s), alpha=0.15, color='k')

    ax.plot(bs_valid, agb_m, 'r--s', ms=8, lw=2.5, label='AGB-DD (ours)', zorder=9)
    if multi_seed:
        ax.fill_between(bs_valid, np.array(agb_m)-np.array(agb_s),
                        np.array(agb_m)+np.array(agb_s), alpha=0.15, color='r')

    ax.plot(bs_valid, kl_m, 'c-D', ms=7, lw=2, label='KL Non-cvx')
    if multi_seed:
        ax.fill_between(bs_valid, np.array(kl_m)-np.array(kl_s),
                        np.array(kl_m)+np.array(kl_s), alpha=0.12, color='c')

    ax.plot(bs_valid, hrs_m, 'g-.^', ms=7, lw=1.5, label='HRS', alpha=0.7)
    if multi_seed:
        ax.fill_between(bs_valid, np.array(hrs_m)-np.array(hrs_s),
                        np.array(hrs_m)+np.array(hrs_s), alpha=0.12, color='g')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Batch size (m)')
    ax.set_ylabel(f'CE Bound at Epoch {epoch}')
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xticks(bs_valid)
    ax.set_xticklabels([str(b) for b in bs_valid])
    ax.legend(loc='best', fontsize=13)

    seed_str = f" ({len(seeds)} seeds)" if multi_seed else ""
    fig.suptitle(f'MNIST Even-Odd — Data-Dependent Bounds{seed_str}', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"{prefix}_ce_vs_batchsize_simple_epoch{epoch}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


if __name__ == "__main__":
    # Find all ranked results files
    patterns = [
        ("ranked_datadependent_mnist.json", "ranked"),
        ("ranked_datadependent_mnist_practical.json", "ranked_practical"),
        ("ranked_datadependent_mnist_practical_3layer.json", "ranked_practical_3layer"),
    ]

    for fname, prefix in patterns:
        path = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(path):
            print(f"⚠ {fname} not found, skipping")
            continue

        with open(path) as f:
            data = json.load(f)

        lr = data[0]['lr']
        seeds = sorted(set(r.get('seed', 42) for r in data))
        batch_sizes = sorted(set(r['batch_size'] for r in data))
        max_epoch = max(r['epoch'] for r in data)

        print(f"\n=== {fname} (LR={lr}, seeds={seeds}, epochs={max_epoch}, bs={batch_sizes}) ===")

        for bs in batch_sizes:
            plot_ce_vs_epoch(data, bs, prefix=prefix)

        plot_ce_vs_batchsize(data, epoch=max_epoch, prefix=prefix)
        plot_ce_vs_batchsize_simple(data, epoch=max_epoch, prefix=prefix)
        plot_bar_comparison(data, epoch=max_epoch, prefix=prefix)
        plot_improvement_ratio(data, prefix=prefix)

    print(f"\nAll plots saved to {OUTPUT_DIR}")
