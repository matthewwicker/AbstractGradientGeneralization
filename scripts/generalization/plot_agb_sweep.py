"""
Publication-quality plots for the AGB sweep results.

Generates per-dataset figures comparing:
  - EW (elementwise) generalization bound
  - AGB epoch-level bound
  - AGB batch-level bound
  - True |gen_gap|

Figure types:
  1. Certified Test Error vs T  (one subplot per m)
  2. Certified Test Error vs m  (at T_max)
  3. Interval Width comparison  (epoch vs batch tightness)
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401

# ── style ────────────────────────────────────────────────────────────────
plt.style.use(["science", "no-latex", "grid"])
plt.rcParams.update({
    "text.usetex": False,
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 20,
    "legend.fontsize": 12,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
})

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")
FIGURE_DIR  = os.path.join(os.path.dirname(__file__), "..", "..", "figure", "agb")

DATASET_LABELS = {
    "half_moons":   "Half-Moons",
    "mnist":        "MNIST Even/Odd",
    "dermamnist":   "DermaMNIST",
    "cifar_catdog": "CIFAR Cat/Dog",
}

# Colour palette — consistent across all figures
C_EW       = "#1976D2"   # strong blue
C_EPOCH    = "#E65100"   # deep orange
C_BATCH    = "#7B1FA2"   # purple
C_GAP      = "#2E7D32"   # green
C_HOEFF    = "#9E9E9E"   # grey


def load_results(dataset_name):
    path = os.path.join(RESULTS_DIR, f"paper_sweep_agb_{dataset_name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def group_by_m(records):
    m_groups = {}
    for r in records:
        m_groups.setdefault(r["m"], []).append(r)
    for m in m_groups:
        m_groups[m].sort(key=lambda r: r["T"])
    return m_groups


# ═══════════════════════════════════════════════════════════════════════
# Figure 1: Certified Test Error vs Training Steps T
# ═══════════════════════════════════════════════════════════════════════

def plot_certified_error_vs_T(dataset_name, records, fig_dir):
    """
    For each m, plot certified test error (= val_error + bound) vs T
    for EW, AGB-Epoch, and AGB-Batch.
    Also show true |gen gap| and val error.
    """
    m_groups = group_by_m(records)
    m_values = sorted(m_groups.keys())
    n_m = len(m_values)

    fig, axes = plt.subplots(1, n_m, figsize=(4.5 * n_m, 4.2), squeeze=False)
    axes = axes[0]

    for idx, m_val in enumerate(m_values):
        ax = axes[idx]
        group = m_groups[m_val]

        T_vals = [r["T"] for r in group]
        ew_bounds   = [r["ew_bound"] for r in group]
        epoch_bounds = [r["agb_epoch_bound"] for r in group]
        batch_bounds = [r["batch_level_bound"] for r in group]
        gen_gaps    = [abs(r["gen_gap"]) for r in group]
        val_errs    = [1.0 - r["val_acc"] for r in group]

        ax.plot(T_vals, ew_bounds, "o-", color=C_EW,
                label="EW", zorder=5, markersize=5)
        ax.plot(T_vals, epoch_bounds, "s-", color=C_EPOCH,
                label="AGB-Epoch", zorder=5, markersize=5)
        ax.plot(T_vals, batch_bounds, "D--", color=C_BATCH,
                label="AGB-Batch", zorder=4, markersize=5, alpha=0.8)
        ax.plot(T_vals, gen_gaps, "^:", color=C_GAP, alpha=0.7,
                label="|Gen. Gap|", zorder=3, markersize=4)

        ax.set_xlabel("Training Epochs $T$")
        if idx == 0:
            ax.set_ylabel("Certified Test Error")
        ax.set_title(f"$m = {m_val}$")
        ax.set_ylim(bottom=0)

        if idx == 0:
            ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9,
                      ncol=1)

    fig.suptitle(f"{DATASET_LABELS[dataset_name]}: Certified Test Error vs Training",
                 fontsize=18, y=1.02)
    plt.tight_layout()

    for ext in ["pdf", "png"]:
        path = os.path.join(fig_dir, f"cert_error_vs_T_{dataset_name}.{ext}")
        fig.savefig(path, dpi=300 if ext == "pdf" else 150)
        print(f"  ✓ {path}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Figure 2: Certified Test Error vs Sample Size m
# ═══════════════════════════════════════════════════════════════════════

def plot_certified_error_vs_m(dataset_name, records, fig_dir):
    """
    At T_max, compare certified test error as a function of m.
    """
    T_groups = {}
    for r in records:
        T_groups.setdefault(r["T"], []).append(r)
    T_max = max(T_groups.keys())
    group = sorted(T_groups[T_max], key=lambda r: r["m"])

    m_vals       = [r["m"] for r in group]
    ew_bounds    = [r["ew_bound"] for r in group]
    epoch_bounds = [r["agb_epoch_bound"] for r in group]
    batch_bounds = [r["batch_level_bound"] for r in group]
    gen_gaps     = [abs(r["gen_gap"]) for r in group]

    fig, ax = plt.subplots(figsize=(6, 4.5))

    ax.plot(m_vals, ew_bounds, "o-", color=C_EW, label="EW", zorder=5)
    ax.plot(m_vals, epoch_bounds, "s-", color=C_EPOCH, label="AGB-Epoch", zorder=5)
    ax.plot(m_vals, batch_bounds, "D--", color=C_BATCH, label="AGB-Batch", zorder=4, alpha=0.8)
    ax.plot(m_vals, gen_gaps, "^:", color=C_GAP, alpha=0.7, label="|Gen. Gap|", zorder=3)

    ax.set_xlabel("Training Samples $m$")
    ax.set_ylabel("Certified Test Error")
    ax.set_title(f"{DATASET_LABELS[dataset_name]} ($T = {T_max}$)")
    ax.set_ylim(bottom=0)
    ax.set_xscale("log")
    ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9)

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        path = os.path.join(fig_dir, f"cert_error_vs_m_{dataset_name}.{ext}")
        fig.savefig(path, dpi=300 if ext == "pdf" else 150)
        print(f"  ✓ {path}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Figure 3: Interval Width — Epoch vs Batch Tightness
# ═══════════════════════════════════════════════════════════════════════

def plot_width_comparison(dataset_name, records, fig_dir):
    """
    For each m, plot the interval width of EW, AGB-Epoch, and AGB-Batch
    as a function of T. Shows how epoch-level compounding produces
    tighter parameter intervals than batch-level.
    """
    m_groups = group_by_m(records)
    m_values = sorted(m_groups.keys())
    n_m = len(m_values)

    fig, axes = plt.subplots(1, n_m, figsize=(4.5 * n_m, 4.2), squeeze=False)
    axes = axes[0]

    for idx, m_val in enumerate(m_values):
        ax = axes[idx]
        group = m_groups[m_val]

        T_vals = [r["T"] for r in group]
        ew_widths    = [r["ew_width"] for r in group]
        epoch_widths = [r["agb_epoch_width"] for r in group]
        batch_widths = [r["batch_level_width"] for r in group]

        ax.plot(T_vals, ew_widths, "o-", color=C_EW,
                label="EW", zorder=5, markersize=5)
        ax.plot(T_vals, epoch_widths, "s-", color=C_EPOCH,
                label="AGB-Epoch", zorder=5, markersize=5)
        ax.plot(T_vals, batch_widths, "D--", color=C_BATCH,
                label="AGB-Batch", zorder=4, markersize=5, alpha=0.8)

        ax.set_xlabel("Training Epochs $T$")
        if idx == 0:
            ax.set_ylabel("Interval Width (max)")
        ax.set_title(f"$m = {m_val}$")
        ax.set_ylim(bottom=0)
        ax.set_yscale("log")

        if idx == 0:
            ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9)

    fig.suptitle(f"{DATASET_LABELS[dataset_name]}: Parameter Interval Width vs Training",
                 fontsize=18, y=1.02)
    plt.tight_layout()

    for ext in ["pdf", "png"]:
        path = os.path.join(fig_dir, f"width_vs_T_{dataset_name}.{ext}")
        fig.savefig(path, dpi=300 if ext == "pdf" else 150)
        print(f"  ✓ {path}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Figure 4: Summary — Best Certified Error per method per m
# ═══════════════════════════════════════════════════════════════════════

def plot_summary_bar(all_results, fig_dir):
    """
    One summary bar chart showing best certified test error (over T)
    for each method × dataset × representative m.
    """
    datasets = [ds for ds in ["half_moons", "mnist", "dermamnist", "cifar_catdog"]
                if ds in all_results]
    if not datasets:
        return

    # Pick largest m for each dataset
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 4.5),
                              squeeze=False)
    axes = axes[0]

    for ds_idx, ds in enumerate(datasets):
        ax = axes[ds_idx]
        records = all_results[ds]
        m_groups = group_by_m(records)
        m_values = sorted(m_groups.keys())

        # For each m, min over T
        ew_best = []
        epoch_best = []
        batch_best = []
        m_labels = []

        for m_val in m_values:
            group = m_groups[m_val]
            ew_best.append(min(r["ew_bound"] for r in group))
            epoch_best.append(min(r["agb_epoch_bound"] for r in group))
            batch_best.append(min(r["batch_level_bound"] for r in group))
            m_labels.append(str(m_val))

        x = np.arange(len(m_values))
        w = 0.25

        ax.bar(x - w, ew_best, w, color=C_EW, label="EW", zorder=5)
        ax.bar(x,     epoch_best, w, color=C_EPOCH, label="AGB-Epoch", zorder=5)
        ax.bar(x + w, batch_best, w, color=C_BATCH, label="AGB-Batch", zorder=4, alpha=0.8)

        ax.set_xlabel("$m$")
        ax.set_xticks(x)
        ax.set_xticklabels(m_labels, fontsize=11)
        if ds_idx == 0:
            ax.set_ylabel("Best Certified Test Error")
        ax.set_title(DATASET_LABELS[ds], fontsize=16)
        ax.set_ylim(bottom=0)

        if ds_idx == 0:
            ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9,
                      fontsize=11)

    fig.suptitle("Best Certified Test Error (min over $T$)",
                 fontsize=18, y=1.02)
    plt.tight_layout()

    for ext in ["pdf", "png"]:
        path = os.path.join(fig_dir, f"summary_best_cert_error.{ext}")
        fig.savefig(path, dpi=300 if ext == "pdf" else 150)
        print(f"  ✓ {path}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)

    datasets = ["half_moons", "mnist", "dermamnist", "cifar_catdog"]
    all_results = {}

    for ds in datasets:
        records = load_results(ds)
        if records is None:
            print(f"⚠  No results for {ds}, skipping.")
            continue

        all_results[ds] = records

        print(f"\n{'='*60}")
        print(f"Plotting: {DATASET_LABELS[ds]}  ({len(records)} records)")
        print(f"{'='*60}")

        plot_certified_error_vs_T(ds, records, FIGURE_DIR)
        plot_certified_error_vs_m(ds, records, FIGURE_DIR)
        plot_width_comparison(ds, records, FIGURE_DIR)

    # Summary across all datasets
    print(f"\n{'='*60}")
    print("Summary plot")
    print(f"{'='*60}")
    plot_summary_bar(all_results, FIGURE_DIR)

    print(f"\n✅ All AGB sweep figures saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
