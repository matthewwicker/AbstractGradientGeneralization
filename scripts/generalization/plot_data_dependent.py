#!/usr/bin/env python3
"""Plot data-dependent bounds for linear, MLP, and optionally MNIST models.

Column name convention:
  - *_spectral: worst-case spectral norm bounds
  - *_kl: KL paper-style empirical estimates (max tracking)

For non-convex models (MLP), the KL Convex bound is excluded.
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
BASE_DIR = "/data/mwicker/AbstractGradientGeneralization/results"
DATASETS = ["half_moons", "blobs", "circles"]
DS_LABELS = {"half_moons": "Half-Moons", "blobs": "Blobs", "circles": "Circles"}


def load_data(model_type):
    suffix = f"_{model_type}" if model_type != "linear" else ""
    path = os.path.join(BASE_DIR, f"data_dependent_sweep{suffix}", "sweep_combined.json")
    with open(path) as f:
        return json.load(f)


def _plot_lines(ax, steps, gap_ce, agb_dd, kl_nkl, kl_nspec, kl_c, hrs_spec, hrs_kl, show_convex):
    """Plot all bound lines on an axis. Omits KL Convex if show_convex=False."""
    ax.plot(steps, gap_ce, 'k-o', ms=6, lw=2, label='|True CE Gap|')
    ax.plot(steps, agb_dd, 'r--s', ms=6, lw=2.5, label='AGB-DD (ours)')
    ax.plot(steps, kl_nkl, 'c-D', ms=6, lw=2, label='KL Non-cvx (KL-est)')
    ax.plot(steps, kl_nspec, 'c:D', ms=5, lw=1.5, label='KL Non-cvx (spec)', alpha=0.7)
    if show_convex:
        ax.plot(steps, kl_c, 'm-^', ms=6, lw=2, label='KL Convex')
    ax.plot(steps, hrs_spec, 'b:^', ms=5, lw=1.5, label='HRS (spec)', alpha=0.7)
    ax.plot(steps, hrs_kl, 'g-.D', ms=5, lw=1.5, label='HRS (KL-est)', alpha=0.7)


def plot_ce_vs_T(data, m_val, schedule, model_label, prefix, show_convex=True):
    fig, axes = plt.subplots(1, 3, figsize=(22, 6.5))
    for ax_idx, ds in enumerate(DATASETS):
        ax = axes[ax_idx]
        rows = sorted(
            [r for r in data if r['dataset'] == ds and r['m'] == m_val
             and r['schedule'] == schedule],
            key=lambda r: r['step']
        )
        if not rows:
            continue

        steps = [r['step'] for r in rows]
        _plot_lines(ax, steps,
                    [abs(r['gap_ce']) + 1e-8 for r in rows],
                    [r['agb_dd_ce'] for r in rows],
                    [r['kl_nonconvex_kl'] for r in rows],
                    [r['kl_nonconvex_spectral'] for r in rows],
                    [r['kl_convex'] for r in rows],
                    [r['hrs_spectral'] for r in rows],
                    [r['hrs_kl'] for r in rows],
                    show_convex)
        ax.set_yscale('log')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('CE Gen. Gap / Bound')
        ax.set_title(DS_LABELS[ds], fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')
        if ax_idx == 0:
            ax.legend(loc='best', fontsize=9, ncol=1)

    sched_label = "Convex (αₜ=c/√t)" if schedule == 'convex' else "Non-convex (αₜ=c/t)"
    fig.suptitle(f'{model_label} — Bounds vs Epoch — m={m_val}, {sched_label}', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"{prefix}_ce_vs_T_{schedule}_m{m_val}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_ce_vs_m(data, schedule, model_label, prefix, step=20, show_convex=True):
    M_VALUES = sorted(set(r['m'] for r in data))
    fig, axes = plt.subplots(1, 3, figsize=(22, 6.5))
    for ax_idx, ds in enumerate(DATASETS):
        ax = axes[ax_idx]
        gap_ce, agb_dd, hrs_spec, hrs_kl, kl_c, kl_nspec, kl_nkl = [], [], [], [], [], [], []
        m_valid = []

        for m in M_VALUES:
            rows = [r for r in data if r['dataset'] == ds and r['m'] == m
                    and r['schedule'] == schedule and r['step'] == step]
            if rows:
                r = rows[0]
                m_valid.append(m)
                gap_ce.append(abs(r['gap_ce']) + 1e-8)
                agb_dd.append(r['agb_dd_ce'])
                hrs_spec.append(r['hrs_spectral'])
                hrs_kl.append(r['hrs_kl'])
                kl_c.append(r['kl_convex'])
                kl_nspec.append(r['kl_nonconvex_spectral'])
                kl_nkl.append(r['kl_nonconvex_kl'])

        _plot_lines(ax, m_valid, gap_ce, agb_dd, kl_nkl, kl_nspec, kl_c, hrs_spec, hrs_kl, show_convex)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('m (sample size)')
        ax.set_ylabel(f'CE Bound at T={step}')
        ax.set_title(DS_LABELS[ds], fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')
        ax.set_xticks(m_valid)
        ax.set_xticklabels([str(m) for m in m_valid])
        if ax_idx == 0:
            ax.legend(loc='best', fontsize=9, ncol=1)

    sched_label = "Convex (αₜ=c/√t)" if schedule == 'convex' else "Non-convex (αₜ=c/t)"
    fig.suptitle(f'{model_label} — Bounds vs m — T={step}, {sched_label}', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"{prefix}_ce_vs_m_{schedule}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_comparison_bar(data, model_label, prefix, step=20, show_convex=True):
    M_VALUES = sorted(set(r['m'] for r in data))
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    bar_labels = ['|True Gap|', 'AGB-DD', 'KL NC (KL-est)', 'KL NC (spec)', 'HRS (KL-est)']
    colors = ['#333333', '#e74c3c', '#00bcd4', '#0097a7', '#4caf50']
    keys = ['gap_ce', 'agb_dd_ce', 'kl_nonconvex_kl', 'kl_nonconvex_spectral', 'hrs_kl']
    if show_convex:
        bar_labels.insert(4, 'KL Cvx')
        colors.insert(4, '#9c27b0')
        keys.insert(4, 'kl_convex')

    for ax_idx, ds in enumerate(DATASETS):
        ax = axes[ax_idx]
        x = np.arange(len(M_VALUES))
        n_bars = len(keys)
        width = 0.8 / n_bars
        for bi, (key, label, color) in enumerate(zip(keys, bar_labels, colors)):
            vals = []
            for m in M_VALUES:
                rows = [r for r in data if r['dataset'] == ds and r['m'] == m
                        and r['schedule'] == 'nonconvex' and r['step'] == step]
                if rows:
                    v = rows[0][key]
                    vals.append(abs(v) + 1e-8 if key == 'gap_ce' else v)
                else:
                    vals.append(1e-8)
            offset = (bi - n_bars/2 + 0.5) * width
            ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.85)
        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels([str(m) for m in M_VALUES])
        ax.set_xlabel('m (sample size)')
        ax.set_ylabel('CE Value')
        ax.set_title(DS_LABELS[ds], fontweight='bold')
        ax.grid(True, alpha=0.2, which='both', axis='y')
        if ax_idx == 0:
            ax.legend(loc='upper right', fontsize=9)
    fig.suptitle(f'{model_label} — All Bounds at T={step}, Non-convex Schedule', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"{prefix}_bar_comparison.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def generate_all_plots(model_type, model_label, prefix, show_convex=True):
    data = load_data(model_type)
    M_VALUES = sorted(set(r['m'] for r in data))
    max_step = max(r['step'] for r in data)
    for schedule in ['convex', 'nonconvex']:
        for m in M_VALUES:
            plot_ce_vs_T(data, m, schedule, model_label, prefix, show_convex)
        plot_ce_vs_m(data, schedule, model_label, prefix, step=max_step, show_convex=show_convex)
    plot_comparison_bar(data, model_label, prefix, step=max_step, show_convex=show_convex)


# ── Linear (convex — KL Convex IS valid) ──
print("=== Logistic Regression ===")
generate_all_plots("linear", "Logistic Regression", "lr", show_convex=True)

# ── MLP (non-convex — KL Convex NOT valid) ──
mlp_path = os.path.join(BASE_DIR, "data_dependent_sweep_mlp", "sweep_combined.json")
if os.path.exists(mlp_path):
    print("\n=== MLP (2→32→ReLU→2) ===")
    generate_all_plots("mlp", "MLP (2→32→ReLU→2)", "mlp", show_convex=False)

print("\nAll plots saved!")
