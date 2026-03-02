#!/usr/bin/env python3
"""Plot data-dependent bounds for MNIST even-odd sweep.

Column convention: *_spectral = worst-case, *_kl = KL paper-style max tracking.
KL Convex excluded (model is non-convex).
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 16, 'axes.titlesize': 20, 'axes.labelsize': 18,
    'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 11,
    'figure.titlesize': 22,
})

OUTPUT_DIR = "/homes/mwicker/.gemini/antigravity/brain/d0ba506d-0880-4c52-92b7-10c71657ab7a"
RESULTS_PATH = "/data/mwicker/AbstractGradientGeneralization/results/data_dependent_sweep_mnist/sweep_combined.json"


def load_data():
    with open(RESULTS_PATH) as f:
        return json.load(f)


def plot_ce_vs_T_single(data, m_val, schedule, prefix="mnist"):
    """CE bounds vs Epoch for a given m and schedule (single panel)."""
    rows = sorted(
        [r for r in data if r['m'] == m_val and r['schedule'] == schedule],
        key=lambda r: r['step']
    )
    if not rows:
        return

    fig, ax = plt.subplots(1, 1, figsize=(9, 6.5))
    steps = [r['step'] for r in rows]
    gap_ce = [abs(r['gap_ce']) + 1e-8 for r in rows]
    agb_dd = [r['agb_dd_ce'] for r in rows]
    hrs_spec = [r['hrs_spectral'] for r in rows]
    hrs_kl = [r['hrs_kl'] for r in rows]
    kl_nspec = [r['kl_nonconvex_spectral'] for r in rows]
    kl_nkl = [r['kl_nonconvex_kl'] for r in rows]

    ax.plot(steps, gap_ce, 'k-o', ms=6, lw=2, label='|True CE Gap|')
    ax.plot(steps, agb_dd, 'r--s', ms=6, lw=2.5, label='AGB-DD (ours)')
    ax.plot(steps, kl_nkl, 'c-D', ms=6, lw=2, label='KL Non-cvx (KL-est)')
    ax.plot(steps, kl_nspec, 'c:D', ms=5, lw=1.5, label='KL Non-cvx (spec)', alpha=0.7)
    ax.plot(steps, hrs_spec, 'b:^', ms=5, lw=1.5, label='HRS (spec)', alpha=0.7)
    ax.plot(steps, hrs_kl, 'g-.D', ms=5, lw=1.5, label='HRS (KL-est)', alpha=0.7)

    ax.set_yscale('log')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('CE Gen. Gap / Bound')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(loc='best', fontsize=10)

    sched_label = "Convex (αₜ=c/√t)" if schedule == 'convex' else "Non-convex (αₜ=c/t)"
    fig.suptitle(f'MNIST Even-Odd (784→64→32→2) — m={m_val}, {sched_label}', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"{prefix}_ce_vs_T_{schedule}_m{m_val}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_ce_vs_m_single(data, schedule, step, prefix="mnist"):
    """CE bounds vs m at a given epoch (single panel)."""
    M_VALUES = sorted(set(r['m'] for r in data))
    fig, ax = plt.subplots(1, 1, figsize=(9, 6.5))

    gap_ce, agb_dd, hrs_spec, hrs_kl, kl_nspec, kl_nkl = [], [], [], [], [], []
    m_valid = []

    for m in M_VALUES:
        rows = [r for r in data if r['m'] == m and r['schedule'] == schedule and r['step'] == step]
        if rows:
            r = rows[0]
            m_valid.append(m)
            gap_ce.append(abs(r['gap_ce']) + 1e-8)
            agb_dd.append(r['agb_dd_ce'])
            hrs_spec.append(r['hrs_spectral'])
            hrs_kl.append(r['hrs_kl'])
            kl_nspec.append(r['kl_nonconvex_spectral'])
            kl_nkl.append(r['kl_nonconvex_kl'])

    ax.plot(m_valid, gap_ce, 'k-o', ms=8, lw=2, label='|True CE Gap|')
    ax.plot(m_valid, agb_dd, 'r--s', ms=8, lw=2.5, label='AGB-DD (ours)')
    ax.plot(m_valid, kl_nkl, 'c-D', ms=8, lw=2, label='KL Non-cvx (KL-est)')
    ax.plot(m_valid, kl_nspec, 'c:D', ms=6, lw=1.5, label='KL Non-cvx (spec)', alpha=0.7)
    ax.plot(m_valid, hrs_spec, 'b:^', ms=6, lw=1.5, label='HRS (spec)', alpha=0.7)
    ax.plot(m_valid, hrs_kl, 'g-.D', ms=6, lw=1.5, label='HRS (KL-est)', alpha=0.7)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('m (sample size)')
    ax.set_ylabel(f'CE Bound at T={step}')
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xticks(m_valid)
    ax.set_xticklabels([str(m) for m in m_valid])
    ax.legend(loc='best', fontsize=10)

    sched_label = "Convex (αₜ=c/√t)" if schedule == 'convex' else "Non-convex (αₜ=c/t)"
    fig.suptitle(f'MNIST Even-Odd — Bounds vs m — T={step}, {sched_label}', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"{prefix}_ce_vs_m_{schedule}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_bar_single(data, step, prefix="mnist"):
    """Bar chart comparing all bounds at final checkpoint."""
    M_VALUES = sorted(set(r['m'] for r in data))
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    bar_labels = ['|True Gap|', 'AGB-DD', 'KL NC (KL-est)', 'KL NC (spec)', 'HRS (KL-est)']
    colors = ['#333333', '#e74c3c', '#00bcd4', '#0097a7', '#4caf50']
    keys = ['gap_ce', 'agb_dd_ce', 'kl_nonconvex_kl', 'kl_nonconvex_spectral', 'hrs_kl']
    x = np.arange(len(M_VALUES))
    width = 0.13
    for bi, (key, label, color) in enumerate(zip(keys, bar_labels, colors)):
        vals = []
        for m in M_VALUES:
            rows = [r for r in data if r['m'] == m and r['schedule'] == 'nonconvex' and r['step'] == step]
            if rows:
                v = rows[0][key]
                vals.append(abs(v) + 1e-8 if key == 'gap_ce' else v)
            else:
                vals.append(1e-8)
        ax.bar(x + bi * width - 2.0 * width, vals, width, label=label, color=color, alpha=0.85)
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels([str(m) for m in M_VALUES])
    ax.set_xlabel('m (sample size)')
    ax.set_ylabel('CE Value')
    ax.set_title('MNIST Even-Odd (784→64→32→2)', fontweight='bold')
    ax.grid(True, alpha=0.2, which='both', axis='y')
    ax.legend(loc='upper right', fontsize=10)
    fig.suptitle(f'All bounds at T={step}, Non-convex Schedule', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"{prefix}_bar_comparison.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


if __name__ == "__main__":
    data = load_data()
    M_VALUES = sorted(set(r['m'] for r in data))
    MAX_STEP = max(r['step'] for r in data)

    print(f"=== MNIST Even-Odd Plots (T_max={MAX_STEP}, m∈{M_VALUES}) ===")

    for schedule in ['convex', 'nonconvex']:
        for m in M_VALUES:
            plot_ce_vs_T_single(data, m, schedule)
        plot_ce_vs_m_single(data, schedule, step=MAX_STEP)

    plot_bar_single(data, step=MAX_STEP)

    print("\nAll MNIST plots saved!")
