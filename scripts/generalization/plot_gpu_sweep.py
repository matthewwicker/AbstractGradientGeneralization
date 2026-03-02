#!/usr/bin/env python3
"""Plot CE bounds for both linear and MLP models — log-scale y-axis."""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 16,
    'axes.titlesize': 20,
    'axes.labelsize': 18,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 14,
    'figure.titlesize': 22,
})

OUTPUT_DIR = "/homes/mwicker/.gemini/antigravity/brain/d0ba506d-0880-4c52-92b7-10c71657ab7a"
DATASETS = ["half_moons", "blobs", "circles"]
DS_LABELS = {"half_moons": "Half-Moons", "blobs": "Blobs", "circles": "Circles"}

def load_data(model_type):
    results_dir = f"/data/mwicker/AbstractGradientGeneralization/results/stability_sweep_{model_type}"
    with open(os.path.join(results_dir, "sweep_combined.json")) as f:
        return json.load(f)

def plot_ce_vs_T(data, m_val, model_label, suffix):
    """CE bounds vs Training Steps for a given m, log-scale y-axis."""
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    for ax_idx, ds in enumerate(DATASETS):
        ax = axes[ax_idx]
        rows = sorted([r for r in data if r['dataset'] == ds and r['m'] == m_val and r['n_cells'] == 100],
                       key=lambda r: r['step'])
        if not rows:
            continue
        steps = [r['step'] for r in rows]
        # Use absolute value of gap for log scale (gap can be negative)
        gap_ce = [abs(r['gap_ce']) + 1e-6 for r in rows]
        agb_ce = [r['agt_expected_ce'] for r in rows]
        hrs_a = [r['hrs_analytical'] for r in rows]
        hrs_e = [r['hrs_empirical'] for r in rows]

        ax.plot(steps, gap_ce, 'k-o', markersize=5, linewidth=2, label='|True CE Gap|')
        ax.plot(steps, agb_ce, 'r--s', markersize=5, linewidth=2.5, label='AGB (ours)')
        ax.plot(steps, hrs_a, 'b:^', markersize=5, linewidth=2, label='HRS Analytical')
        ax.plot(steps, hrs_e, 'g-.D', markersize=5, linewidth=2, label='HRS Empirical')

        ax.set_yscale('log')
        ax.set_xlabel('Training Step (T)')
        ax.set_ylabel('CE Gen. Gap / Bound')
        ax.set_title(DS_LABELS[ds], fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')
        ax.set_xlim(0, 21)
        if ax_idx == 0:
            ax.legend(loc='best', fontsize=12)

    fig.suptitle(f'{model_label}: CE Bounds vs T (m={m_val}, 100×100 grid)', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"ce_bounds_vs_T_{suffix}_m{m_val}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")

def plot_ce_vs_m(data, model_label, suffix):
    """CE bounds vs sample size m, log-scale y-axis."""
    M_VALUES = sorted(set(r['m'] for r in data))
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    for ax_idx, ds in enumerate(DATASETS):
        ax = axes[ax_idx]
        true_ce, agb_ce, hrs_a, hrs_e = [], [], [], []
        for m in M_VALUES:
            row = [r for r in data if r['dataset'] == ds and r['m'] == m
                   and r['n_cells'] == 100 and r['step'] == 20]
            if row:
                r = row[0]
                true_ce.append(abs(r['gap_ce']) + 1e-6)
                agb_ce.append(r['agt_expected_ce'])
                hrs_a.append(r['hrs_analytical'])
                hrs_e.append(r['hrs_empirical'])

        ax.plot(M_VALUES, true_ce, 'k-o', markersize=8, linewidth=2, label='|True CE Gap|')
        ax.plot(M_VALUES, agb_ce, 'r--s', markersize=8, linewidth=2.5, label='AGB (ours)')
        ax.plot(M_VALUES, hrs_a, 'b:^', markersize=8, linewidth=2, label='HRS Analytical')
        ax.plot(M_VALUES, hrs_e, 'g-.D', markersize=8, linewidth=2, label='HRS Empirical')

        ax.set_xlabel('m (sample size)')
        ax.set_ylabel('CE Bound at T=20')
        ax.set_title(DS_LABELS[ds], fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks(M_VALUES)
        ax.set_xticklabels([str(m) for m in M_VALUES])
        if ax_idx == 0:
            ax.legend(loc='best', fontsize=12)

    fig.suptitle(f'{model_label}: CE Bounds vs Sample Size m (T=20, 100×100 grid)', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"ce_bounds_vs_m_{suffix}.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


# ── Linear model plots ──
linear_data = load_data("linear")
M_LINEAR = sorted(set(r['m'] for r in linear_data))
for m in M_LINEAR:
    plot_ce_vs_T(linear_data, m, "Linear (2→2)", "linear")
plot_ce_vs_m(linear_data, "Linear (2→2)", "linear")

# ── MLP model plots ──
mlp_data = load_data("mlp")
M_MLP = sorted(set(r['m'] for r in mlp_data))
for m in M_MLP:
    plot_ce_vs_T(mlp_data, m, "MLP (2→32→ReLU→2)", "mlp")
plot_ce_vs_m(mlp_data, "MLP (2→32→ReLU→2)", "mlp")

print("\nAll plots saved!")
