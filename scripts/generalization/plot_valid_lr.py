#!/usr/bin/env python3
"""Plot valid LR sweep results — bar charts, training curves, summary table."""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14,
    'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 10,
    'figure.titlesize': 18,
})

OUTPUT_DIR = "/homes/mwicker/.gemini/antigravity/brain/d0ba506d-0880-4c52-92b7-10c71657ab7a"
RESULTS_PATH = "/data/mwicker/AbstractGradientGeneralization/results/valid_lr_sweep/sweep_combined.json"


def load_data():
    with open(RESULTS_PATH) as f:
        return json.load(f)


def plot_bound_comparison_bars(data):
    """Bar chart: bounds by LR regime for each m, with validity markers."""
    M_VALUES = sorted(set(r['m'] for r in data))
    lr_names = ['current', 'hrs_kl_valid', 'kl_kl_valid', 'hrs_spec_valid']
    lr_labels = ['Current\n(c=0.01)', 'HRS-valid\n(c=2/β_kl)', 'KL-valid\n(c≤f(β_kl))', 'HRS-valid\n(c=2/β_spec)']

    fig, axes = plt.subplots(1, len(M_VALUES), figsize=(6 * len(M_VALUES), 7))
    if len(M_VALUES) == 1:
        axes = [axes]

    bound_keys = ['agb_dd_ce', 'hrs_kl', 'kl_nc_kl']
    bound_labels = ['AGB-DD (ours)', 'HRS (KL-est)', 'KL NC (KL-est)']
    bound_colors = ['#e74c3c', '#4caf50', '#00bcd4']
    # Validity keys for each bound
    validity_keys = [None, 'hrs_valid_kl', 'kl_valid_kl']

    for ax_i, m_val in enumerate(M_VALUES):
        ax = axes[ax_i]
        x = np.arange(len(lr_names))
        n_bars = len(bound_keys)
        width = 0.22

        for bi, (key, label, color) in enumerate(zip(bound_keys, bound_labels, bound_colors)):
            vals = []
            valid_flags = []
            for lr_name in lr_names:
                rows = [r for r in data if r['m'] == m_val and r['lr_name'] == lr_name]
                if rows:
                    r = rows[0]
                    vals.append(r[key])
                    if validity_keys[bi]:
                        valid_flags.append(r[validity_keys[bi]])
                    else:
                        valid_flags.append(True)  # AGB-DD always valid
                else:
                    vals.append(1e-8)
                    valid_flags.append(False)

            offset = (bi - n_bars / 2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.85)

            # Add ✗ for invalid, ✓ for valid
            for xi, (bar, valid) in enumerate(zip(bars, valid_flags)):
                marker = '✓' if valid else '✗'
                mcolor = '#2e7d32' if valid else '#c62828'
                y_pos = bar.get_height() * 1.15 if bar.get_height() > 0 else 0.001
                if y_pos > 0:
                    ax.text(bar.get_x() + bar.get_width()/2, y_pos, marker,
                           ha='center', va='bottom', fontsize=10, fontweight='bold',
                           color=mcolor)

        # Add true gap as horizontal line for context
        for lr_name in lr_names:
            rows = [r for r in data if r['m'] == m_val and r['lr_name'] == lr_name]
            if rows:
                gap = abs(rows[0]['gap_ce']) + 1e-8

        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels(lr_labels, fontsize=9)
        ax.set_ylabel('CE Bound')
        ax.set_title(f'm = {m_val}', fontweight='bold')
        ax.grid(True, alpha=0.2, which='both', axis='y')
        if ax_i == 0:
            ax.legend(loc='upper right', fontsize=9)

    fig.suptitle('MNIST Even-Odd — Bounds vs Learning Rate Regime\n(✓ = precondition satisfied, ✗ = violated)',
                 fontweight='bold', fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fname = "valid_lr_bars.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_training_curves(data):
    """Training loss trajectories for each LR regime (one panel per m)."""
    M_VALUES = sorted(set(r['m'] for r in data))
    lr_names = ['current', 'hrs_kl_valid', 'kl_kl_valid', 'hrs_spec_valid']
    lr_labels = {
        'current': 'c=0.01 (current)',
        'hrs_kl_valid': 'c=2/β_kl (HRS-valid)',
        'kl_kl_valid': 'c≤f(β_kl) (KL-valid)',
        'hrs_spec_valid': 'c=2/β_spec (HRS-spec)',
    }
    lr_colors = {'current': '#e74c3c', 'hrs_kl_valid': '#4caf50',
                 'kl_kl_valid': '#00bcd4', 'hrs_spec_valid': '#9e9e9e'}
    lr_styles = {'current': '-', 'hrs_kl_valid': '--',
                 'kl_kl_valid': '-.', 'hrs_spec_valid': ':'}

    fig, axes = plt.subplots(1, len(M_VALUES), figsize=(6 * len(M_VALUES), 5))
    if len(M_VALUES) == 1:
        axes = [axes]

    for ax_i, m_val in enumerate(M_VALUES):
        ax = axes[ax_i]
        for lr_name in lr_names:
            rows = [r for r in data if r['m'] == m_val and r['lr_name'] == lr_name]
            if rows:
                r = rows[0]
                traj = r['loss_trajectory']
                epochs = list(range(1, len(traj) + 1))
                lbl = lr_labels[lr_name] + f'\n(c={r["lr_value"]:.2e})'
                ax.plot(epochs, traj, lr_styles[lr_name], color=lr_colors[lr_name],
                        lw=2.5, label=lbl, ms=5)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Training Loss (CE)')
        ax.set_title(f'm = {m_val}', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=8)

    fig.suptitle('MNIST — Training Loss Trajectories by LR Regime', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = "valid_lr_training_curves.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_agb_vs_analytical(data):
    """Focus plot: AGB-DD vs HRS(KL) vs gap — across m, for current LR only."""
    rows_current = sorted(
        [r for r in data if r['lr_name'] == 'current'],
        key=lambda r: r['m']
    )
    if not rows_current:
        return

    m_vals = [r['m'] for r in rows_current]
    agb_dd = [r['agb_dd_ce'] for r in rows_current]
    hrs_kl = [r['hrs_kl'] for r in rows_current]
    hrs_spec = [r['hrs_spectral'] for r in rows_current]
    gap_ce = [abs(r['gap_ce']) + 1e-8 for r in rows_current]

    fig, ax = plt.subplots(1, 1, figsize=(8, 5.5))
    ax.plot(m_vals, gap_ce, 'k-o', ms=8, lw=2, label='|True CE Gap|')
    ax.plot(m_vals, agb_dd, 'r--s', ms=8, lw=2.5, label='AGB-DD (ours) — always valid ✓')
    ax.plot(m_vals, hrs_kl, 'g-^', ms=8, lw=2, label='HRS (KL-est) — valid ✓ (α≤2/β_kl)')
    ax.plot(m_vals, hrs_spec, 'b:D', ms=7, lw=1.5, label='HRS (spectral) — invalid ✗', alpha=0.7)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('m (sample size)')
    ax.set_ylabel('CE Gen. Gap / Bound')
    ax.set_title('MNIST — Valid Uniform Bounds at Current LR (c=0.01)', fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xticks(m_vals)
    ax.set_xticklabels([str(m) for m in m_vals])
    ax.legend(loc='best', fontsize=10)
    fig.tight_layout()
    fname = "valid_lr_agb_vs_hrs.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


def plot_soundness_tradeoff(data):
    """Shows the soundness–usefulness tradeoff: smaller LR → sound bounds but no learning."""
    M_VALUES = sorted(set(r['m'] for r in data))
    lr_names = ['current', 'hrs_kl_valid', 'kl_kl_valid', 'hrs_spec_valid']
    lr_colors = {'current': '#e74c3c', 'hrs_kl_valid': '#4caf50',
                 'kl_kl_valid': '#00bcd4', 'hrs_spec_valid': '#9e9e9e'}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    for m_val in M_VALUES:
        c_vals, test_errs, agb_vals = [], [], []
        for lr_name in lr_names:
            rows = [r for r in data if r['m'] == m_val and r['lr_name'] == lr_name]
            if rows:
                r = rows[0]
                c_vals.append(r['lr_value'])
                test_errs.append(r['test_err'])
                agb_vals.append(r['agb_dd_ce'])

        ax1.plot(c_vals, test_errs, 'o-', ms=8, lw=2, label=f'm={m_val}')
        ax2.plot(c_vals, agb_vals, 's-', ms=8, lw=2, label=f'm={m_val}')

    ax1.set_xscale('log')
    ax1.set_xlabel('Learning Rate c')
    ax1.set_ylabel('Test Error')
    ax1.set_title('Test Error vs LR', fontweight='bold')
    ax1.axhline(y=0.5, color='gray', ls='--', alpha=0.5, label='Random (50%)')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Learning Rate c')
    ax2.set_ylabel('AGB-DD Bound')
    ax2.set_title('AGB-DD Bound vs LR', fontweight='bold')
    ax2.grid(True, alpha=0.3, which='both')
    ax2.legend(fontsize=9)

    fig.suptitle('Soundness–Usefulness Tradeoff: Smaller LR → Sound but Vacuous', fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = "valid_lr_tradeoff.png"
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ {fname}")


if __name__ == "__main__":
    data = load_data()
    print(f"Loaded {len(data)} rows")

    plot_bound_comparison_bars(data)
    plot_training_curves(data)
    plot_agb_vs_analytical(data)
    plot_soundness_tradeoff(data)

    print("\nAll valid LR plots saved!")
