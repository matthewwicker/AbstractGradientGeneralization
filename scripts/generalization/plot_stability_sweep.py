"""
Publication-quality plots for the Uniform Stability Sweep results.

Generates 6 figure types:
  Main paper:
    1. Stability Heatmaps (hero figure) — composites existing heatmap PNGs
    2. Bounds vs Training Steps T
    3. Bounds vs Training Set Size m

  Appendix:
    4. Grid Resolution Ablation
    5. Cross-Dataset Comparison (bar chart)
    6. Tightness Ratio

Uses SciencePlots style matching existing paper figures.

Usage:
    python scripts/generalization/plot_stability_sweep.py
    python scripts/generalization/plot_stability_sweep.py --dataset half_moons
"""

import json
import os
import glob
import math
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401

# ── Style ─────────────────────────────────────────────────────────────
plt.style.use(["science", "no-latex", "grid"])
plt.rcParams.update({
    "text.usetex": False,
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 20,
    "legend.fontsize": 13,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
})

# ── Paths ─────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(SCRIPT_DIR, "..", "..")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results", "stability_sweep")
HEATMAP_DIR = os.path.join(RESULTS_DIR, "heatmaps")
FIGURE_DIR  = os.path.join(PROJECT_DIR, "figure", "stability")

DATASETS = ["half_moons", "blobs", "circles"]
DATASET_LABELS = {
    "half_moons": "Half-Moons",
    "blobs":      "Blobs",
    "circles":    "Circles",
}

# ── Colors ────────────────────────────────────────────────────────────
C_AGT_01   = "#2196F3"   # blue
C_AGT_CE   = "#1565C0"   # dark blue
C_HRS_ANA  = "#F44336"   # red
C_HRS_HP   = "#E91E63"   # pink
C_TRUE     = "#4CAF50"   # green
C_TRUE_CE  = "#388E3C"   # dark green


# ══════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════

def load_sweep(dataset_name):
    path = os.path.join(RESULTS_DIR, f"sweep_{dataset_name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def filter_records(records, m=None, n_cells=None, step=None):
    """Filter records by optional criteria."""
    out = records
    if m is not None:
        out = [r for r in out if r["m"] == m]
    if n_cells is not None:
        out = [r for r in out if r["n_cells"] == n_cells]
    if step is not None:
        out = [r for r in out if r["step"] == step]
    return sorted(out, key=lambda r: r["step"])


def get_available(records, key):
    """Get sorted unique values for a key."""
    return sorted(set(r[key] for r in records))


def savefig(fig, name, fig_dir):
    """Save figure in both PDF and PNG."""
    os.makedirs(fig_dir, exist_ok=True)
    pdf = os.path.join(fig_dir, f"{name}.pdf")
    png = os.path.join(fig_dir, f"{name}.png")
    fig.savefig(pdf, dpi=300)
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f"  ✓ {pdf}")
    print(f"  ✓ {png}")


# ══════════════════════════════════════════════════════════════════════
# Figure 1: Stability Heatmaps (Hero)
# ══════════════════════════════════════════════════════════════════════

def plot_heatmap_hero(all_data, fig_dir):
    """Composite existing heatmap PNGs into a 3×1 hero figure (one per dataset)."""
    # Find the best available config: prefer m=1000, n_cells=100, step=20
    # Fallback to whatever is available
    available_datasets = []
    heatmap_paths = []

    for ds in DATASETS:
        records = all_data.get(ds)
        if records is None:
            continue

        m_vals = get_available(records, "m")
        best_m = max(m_vals)  # highest m available
        nc_vals = get_available(records, "n_cells")
        best_nc = max(nc_vals)
        steps = get_available(records, "step")
        best_step = max(steps)

        fname = f"heatmap_{ds}_m{best_m}_cells{best_nc}_step{best_step}.png"
        fpath = os.path.join(HEATMAP_DIR, fname)
        if os.path.exists(fpath):
            available_datasets.append(ds)
            heatmap_paths.append(fpath)

    if not available_datasets:
        print("  ⚠  No heatmaps found, skipping hero figure")
        return

    n = len(available_datasets)
    fig, axes = plt.subplots(n, 1, figsize=(16, 7 * n))
    if n == 1:
        axes = [axes]

    for i, (ds, path) in enumerate(zip(available_datasets, heatmap_paths)):
        img = plt.imread(path)
        axes[i].imshow(img)
        axes[i].set_title(f"{DATASET_LABELS[ds]}", fontsize=22, fontweight="bold")
        axes[i].axis("off")

    fig.tight_layout()
    savefig(fig, "heatmaps_hero", fig_dir)


# ══════════════════════════════════════════════════════════════════════
# Figure 2: Bounds vs Training Steps T
# ══════════════════════════════════════════════════════════════════════

def plot_bounds_vs_T(all_data, fig_dir):
    """Bounds vs T for each dataset at the highest available m, n_cells=100."""
    available = [ds for ds in DATASETS if all_data.get(ds)]
    if not available:
        return

    n_ds = len(available)
    fig, axes = plt.subplots(1, n_ds, figsize=(6 * n_ds, 5), squeeze=False)
    axes = axes[0]

    for idx, ds in enumerate(available):
        ax = axes[idx]
        records = all_data[ds]

        # Pick best available (m, n_cells) combo — prefer highest m, then highest n_cells
        combos = sorted(set((r["m"], r["n_cells"]) for r in records),
                        key=lambda x: (x[0], x[1]), reverse=True)
        group = None
        for best_m, best_nc in combos:
            group = filter_records(records, m=best_m, n_cells=best_nc)
            if group:
                break
        if not group:
            continue

        T = [r["step"] for r in group]
        agt_01 = [r["agt_expected_01"] for r in group]
        agt_ce = [r["agt_expected_ce"] for r in group]
        hrs_ana = [r["hrs_analytical"] for r in group]
        hrs_hp = [r["hrs_high_prob"] for r in group]
        true_01 = [max(r["gap_01"], 0) for r in group]
        true_ce = [max(r["gap_ce"], 0) for r in group]

        ax.plot(T, agt_01, "o-", color=C_AGT_01, label="AGT (0-1)", zorder=5)
        ax.plot(T, agt_ce, "s-", color=C_AGT_CE, label="AGT (CE)", zorder=5)
        ax.plot(T, hrs_ana, "D-", color=C_HRS_ANA, label="HRS Analytical", zorder=4)
        ax.plot(T, hrs_hp, "^-", color=C_HRS_HP, label="HRS High-Prob", zorder=4)
        ax.plot(T, true_01, "v--", color=C_TRUE, alpha=0.7, label="|Gap| (0-1)", zorder=3)
        ax.plot(T, true_ce, "x--", color=C_TRUE_CE, alpha=0.7, label="|Gap| (CE)", zorder=3)

        ax.set_xlabel("Training Steps $T$")
        if idx == 0:
            ax.set_ylabel("Bound / Gap")
        ax.set_title(f"{DATASET_LABELS[ds]} ($m={best_m}$, ${best_nc}^2$)")
        ax.set_ylim(bottom=0)

        if idx == 0:
            ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9,
                      fontsize=11)

    fig.suptitle("Generalization Bounds vs Training Steps",
                 fontsize=22, y=1.02)
    fig.tight_layout()
    savefig(fig, "bounds_vs_T", fig_dir)


# ══════════════════════════════════════════════════════════════════════
# Figure 3: Bounds vs Training Set Size m
# ══════════════════════════════════════════════════════════════════════

def plot_bounds_vs_m(all_data, fig_dir):
    """Bounds vs m at final step, highest n_cells."""
    available = [ds for ds in DATASETS if all_data.get(ds)]
    if not available:
        return

    n_ds = len(available)
    fig, axes = plt.subplots(1, n_ds, figsize=(6 * n_ds, 5), squeeze=False)
    axes = axes[0]

    for idx, ds in enumerate(available):
        ax = axes[idx]
        records = all_data[ds]

        nc_vals = get_available(records, "n_cells")
        best_nc = max(nc_vals)
        m_vals = get_available(records, "m")
        max_step = max(get_available(records, "step"))

        # Get final-step values for each m
        ms, agt01s, agtces, hrsas, hrshps, true01s, trueces = [], [], [], [], [], [], []
        for m in m_vals:
            group = filter_records(records, m=m, n_cells=best_nc, step=max_step)
            if group:
                r = group[0]
                ms.append(m)
                agt01s.append(r["agt_expected_01"])
                agtces.append(r["agt_expected_ce"])
                hrsas.append(r["hrs_analytical"])
                hrshps.append(r["hrs_high_prob"])
                true01s.append(max(r["gap_01"], 0))
                trueces.append(max(r["gap_ce"], 0))

        if not ms:
            continue

        ax.plot(ms, agt01s, "o-", color=C_AGT_01, label="AGT (0-1)", zorder=5)
        ax.plot(ms, agtces, "s-", color=C_AGT_CE, label="AGT (CE)", zorder=5)
        ax.plot(ms, hrsas, "D-", color=C_HRS_ANA, label="HRS Analytical", zorder=4)
        ax.plot(ms, hrshps, "^-", color=C_HRS_HP, label="HRS High-Prob", zorder=4)
        ax.plot(ms, true01s, "v--", color=C_TRUE, alpha=0.7, label="|Gap| (0-1)", zorder=3)
        ax.plot(ms, trueces, "x--", color=C_TRUE_CE, alpha=0.7, label="|Gap| (CE)", zorder=3)

        ax.set_xlabel("Training Samples $m$")
        if idx == 0:
            ax.set_ylabel("Bound / Gap")
        ax.set_title(f"{DATASET_LABELS[ds]} ($T={max_step}$, ${best_nc}^2$)")
        ax.set_ylim(bottom=0)
        if len(ms) > 2:
            ax.set_xscale("log")

        if idx == 0:
            ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9,
                      fontsize=11)

    fig.suptitle("Generalization Bounds vs Training Set Size",
                 fontsize=22, y=1.02)
    fig.tight_layout()
    savefig(fig, "bounds_vs_m", fig_dir)


# ══════════════════════════════════════════════════════════════════════
# Figure 4: Grid Resolution Ablation
# ══════════════════════════════════════════════════════════════════════

def plot_grid_ablation(all_data, fig_dir):
    """AGT CE bound at different grid resolutions, with HRS as reference."""
    available = [ds for ds in DATASETS if all_data.get(ds)]
    if not available:
        return

    n_ds = len(available)
    fig, axes = plt.subplots(1, n_ds, figsize=(6 * n_ds, 5), squeeze=False)
    axes = axes[0]

    grid_colors = {50: "#64B5F6", 100: "#1565C0"}
    grid_styles = {50: "--", 100: "-"}

    for idx, ds in enumerate(available):
        ax = axes[idx]
        records = all_data[ds]
        m_vals = get_available(records, "m")
        best_m = max(m_vals)
        nc_vals = get_available(records, "n_cells")

        for nc in nc_vals:
            group = filter_records(records, m=best_m, n_cells=nc)
            if not group:
                continue
            T = [r["step"] for r in group]
            agt_ce = [r["agt_expected_ce"] for r in group]
            ax.plot(T, agt_ce, f"s{grid_styles[nc]}", color=grid_colors[nc],
                    label=f"AGT CE ({nc}²)", zorder=5)

        # HRS high-prob (grid-independent reference)
        group = filter_records(records, m=best_m, n_cells=nc_vals[0])
        if group:
            T = [r["step"] for r in group]
            hrs = [r["hrs_high_prob"] for r in group]
            ax.plot(T, hrs, "^-", color=C_HRS_HP,
                    label="HRS High-Prob", zorder=4)

        ax.set_xlabel("Training Steps $T$")
        if idx == 0:
            ax.set_ylabel("Bound Value")
        ax.set_title(f"{DATASET_LABELS[ds]} ($m={best_m}$)")
        ax.set_ylim(bottom=0)

        if idx == 0:
            ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9)

    fig.suptitle("Effect of Grid Resolution on AGT Certificate",
                 fontsize=22, y=1.02)
    fig.tight_layout()
    savefig(fig, "grid_ablation", fig_dir)


# ══════════════════════════════════════════════════════════════════════
# Figure 5: Cross-Dataset Comparison (Bar Chart)
# ══════════════════════════════════════════════════════════════════════

def plot_cross_dataset_bars(all_data, fig_dir):
    """Grouped bar chart comparing bounds across datasets at fixed config."""
    available = [ds for ds in DATASETS if all_data.get(ds)]
    if not available:
        return

    # Collect final-step values at best m, best n_cells
    labels = []
    true_gaps = []
    agt_01_vals = []
    agt_ce_vals = []
    hrs_hp_vals = []

    for ds in available:
        records = all_data[ds]
        best_m = max(get_available(records, "m"))
        best_nc = max(get_available(records, "n_cells"))
        max_step = max(get_available(records, "step"))
        group = filter_records(records, m=best_m, n_cells=best_nc, step=max_step)
        if not group:
            continue
        r = group[0]
        labels.append(f"{DATASET_LABELS[ds]}\n(m={best_m})")
        true_gaps.append(max(r["gap_01"], 0))
        agt_01_vals.append(r["agt_expected_01"])
        agt_ce_vals.append(r["agt_expected_ce"])
        hrs_hp_vals.append(r["hrs_high_prob"])

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 1.5*width, true_gaps, width, label="|Gap| (0-1)",
           color=C_TRUE, alpha=0.8, zorder=3)
    ax.bar(x - 0.5*width, agt_01_vals, width, label="AGT (0-1)",
           color=C_AGT_01, alpha=0.8, zorder=3)
    ax.bar(x + 0.5*width, agt_ce_vals, width, label="AGT (CE)",
           color=C_AGT_CE, alpha=0.8, zorder=3)
    ax.bar(x + 1.5*width, hrs_hp_vals, width, label="HRS High-Prob",
           color=C_HRS_HP, alpha=0.8, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Bound / Gap Value")
    ax.set_title("Cross-Dataset Comparison (Final Step)", fontsize=20)
    ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9)
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    savefig(fig, "cross_dataset_bars", fig_dir)


# ══════════════════════════════════════════════════════════════════════
# Figure 6: Tightness Ratio
# ══════════════════════════════════════════════════════════════════════

def plot_tightness_ratio(all_data, fig_dir):
    """Bound / true_gap ratio over training steps."""
    available = [ds for ds in DATASETS if all_data.get(ds)]
    if not available:
        return

    n_ds = len(available)
    fig, axes = plt.subplots(1, n_ds, figsize=(6 * n_ds, 5), squeeze=False)
    axes = axes[0]

    for idx, ds in enumerate(available):
        ax = axes[idx]
        records = all_data[ds]
        best_m = max(get_available(records, "m"))
        best_nc = max(get_available(records, "n_cells"))
        group = filter_records(records, m=best_m, n_cells=best_nc)

        if not group:
            continue

        # Only compute ratio where true gap > 0
        T_vals, agt_ce_ratios, hrs_hp_ratios = [], [], []
        for r in group:
            gap_ce = r["gap_ce"]
            if gap_ce > 1e-6:  # avoid division by near-zero
                T_vals.append(r["step"])
                agt_ce_ratios.append(r["agt_expected_ce"] / gap_ce)
                hrs_hp_ratios.append(r["hrs_high_prob"] / gap_ce)

        if not T_vals:
            ax.text(0.5, 0.5, "True gap ≈ 0\n(ratio undefined)",
                    ha="center", va="center", transform=ax.transAxes, fontsize=14)
            ax.set_title(f"{DATASET_LABELS[ds]}")
            continue

        ax.plot(T_vals, agt_ce_ratios, "s-", color=C_AGT_CE,
                label="AGT CE", zorder=5)
        ax.plot(T_vals, hrs_hp_ratios, "^-", color=C_HRS_HP,
                label="HRS High-Prob", zorder=4)
        ax.axhline(1.0, ls="--", color="#9E9E9E", lw=1.5,
                   label="Tight (ratio=1)", zorder=2)

        ax.set_xlabel("Training Steps $T$")
        if idx == 0:
            ax.set_ylabel("Bound / True Gap (CE)")
        ax.set_title(f"{DATASET_LABELS[ds]} ($m={best_m}$)")
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.5)

        if idx == 0:
            ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9)

    fig.suptitle("Tightness Ratio: Bound / True CE Gap",
                 fontsize=22, y=1.02)
    fig.tight_layout()
    savefig(fig, "tightness_ratio", fig_dir)


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Plot Stability Sweep Results")
    parser.add_argument("--dataset", type=str, default=None,
                        choices=DATASETS,
                        help="Plot only this dataset (default: all)")
    args = parser.parse_args()

    os.makedirs(FIGURE_DIR, exist_ok=True)

    datasets_to_plot = [args.dataset] if args.dataset else DATASETS

    # Load all data
    all_data = {}
    for ds in datasets_to_plot:
        data = load_sweep(ds)
        if data is None:
            print(f"  ⚠  No results for {ds}, skipping")
        else:
            all_data[ds] = data
            m_vals = get_available(data, "m")
            nc_vals = get_available(data, "n_cells")
            print(f"  {ds}: {len(data)} rows, m={m_vals}, grid={nc_vals}")

    if not all_data:
        print("  No data to plot!")
        return

    print(f"\n{'='*60}")
    print("Generating figures...")
    print(f"{'='*60}")

    # Main paper figures
    print("\n── Figure 1: Stability Heatmaps (Hero) ──")
    plot_heatmap_hero(all_data, FIGURE_DIR)

    print("\n── Figure 2: Bounds vs T ──")
    plot_bounds_vs_T(all_data, FIGURE_DIR)

    print("\n── Figure 3: Bounds vs m ──")
    plot_bounds_vs_m(all_data, FIGURE_DIR)

    # Appendix figures
    print("\n── Figure 4: Grid Resolution Ablation ──")
    plot_grid_ablation(all_data, FIGURE_DIR)

    print("\n── Figure 5: Cross-Dataset Bars ──")
    plot_cross_dataset_bars(all_data, FIGURE_DIR)

    print("\n── Figure 6: Tightness Ratio ──")
    plot_tightness_ratio(all_data, FIGURE_DIR)

    print(f"\n✅ All figures saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
