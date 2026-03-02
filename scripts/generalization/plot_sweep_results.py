"""
Publication-quality plots for the paper sweep results.

Generates per-dataset figures comparing:
  - EW AGT generalization bound  vs  HRS sound bound  vs  Hoeffding baseline
  - DDS (Data-Dependent Stability) bounds (Kuzborskij & Lampert 2018)
  - True generalization gap overlay

Uses SciencePlots with large text for all axes and legend labels.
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
    "legend.fontsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
})

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")
FIGURE_DIR  = os.path.join(os.path.dirname(__file__), "..", "..", "figure")

DATASET_LABELS = {
    "half_moons":   "Half-Moons",
    "mnist":        "MNIST Even/Odd",
    "dermamnist":   "DermaMNIST",
    "cifar_catdog": "CIFAR Cat/Dog",
}


def load_results(dataset_name):
    path = os.path.join(RESULTS_DIR, f"paper_sweep_{dataset_name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def plot_bounds_vs_T(dataset_name, records, fig_dir):
    """
    For each m value, plot EW bound, HRS sound bound, Hoeffding, and
    true |gen_gap| as a function of training steps T.
    One subplot per m value.
    """
    # Group by m
    m_groups = {}
    for r in records:
        m = r["m"]
        m_groups.setdefault(m, []).append(r)

    # Sort each group by T
    for m in m_groups:
        m_groups[m].sort(key=lambda r: r["T"])

    m_values = sorted(m_groups.keys())
    n_m = len(m_values)

    fig, axes = plt.subplots(1, n_m, figsize=(5.5 * n_m, 5), squeeze=False)
    axes = axes[0]

    hrs_any_valid = any(r.get("hrs_valid", False) for r in records)

    for idx, m in enumerate(m_values):
        ax = axes[idx]
        group = m_groups[m]

        T_vals      = [r["T"] for r in group]
        ew_bounds   = [r["ew_bound"] for r in group]
        hoeffding   = [r["hoeffding"] for r in group]
        gen_gaps    = [abs(r["gen_gap"]) for r in group]

        # EW AGT bound
        ax.plot(T_vals, ew_bounds, "o-", color="#2196F3",
                label="EW AGT Bound", zorder=5)

        # Hoeffding baseline (constant)
        ax.axhline(hoeffding[0], ls="--", color="#9E9E9E", lw=1.5,
                   label="Hoeffding", zorder=3)

        # HRS sound bound (only if valid for this dataset)
        if hrs_any_valid:
            hrs_vals = []
            hrs_T    = []
            for r in group:
                v = r.get("hrs_sound", "inf")
                if v != "inf" and v < 2.0:  # reasonable range
                    hrs_vals.append(v)
                    hrs_T.append(r["T"])
            if hrs_vals:
                ax.plot(hrs_T, hrs_vals, "s-", color="#F44336",
                        label="HRS Sound", zorder=4)

        # HRS empirical bound (using empirical beta)
        hrs_emp_vals = []
        hrs_emp_T    = []
        for r in group:
            v = r.get("hrs_emp_raw", "inf")
            if v != "inf" and isinstance(v, (int, float)) and v < 2.0:
                hrs_emp_vals.append(v)
                hrs_emp_T.append(r["T"])
        if hrs_emp_vals:
            ax.plot(hrs_emp_T, hrs_emp_vals, "D--", color="#FF5722",
                    label="HRS Empirical", zorder=4)

        # DDS convex empirical bound
        dds_cvx_vals, dds_cvx_T = [], []
        for r in group:
            v = r.get("dds_convex_emp")
            if v is not None and v < 1.5:
                dds_cvx_vals.append(v)
                dds_cvx_T.append(r["T"])
        if dds_cvx_vals:
            ax.plot(dds_cvx_T, dds_cvx_vals, "p-.", color="#9C27B0",
                    label="DDS Convex", zorder=4)

        # DDS non-convex empirical bound
        dds_nc_vals, dds_nc_T = [], []
        for r in group:
            v = r.get("dds_nonconvex_emp")
            if v is not None and v < 1.5:
                dds_nc_vals.append(v)
                dds_nc_T.append(r["T"])
        if dds_nc_vals:
            ax.plot(dds_nc_T, dds_nc_vals, "h-.", color="#009688",
                    label="DDS Non-Convex", zorder=4)

        # True generalization gap
        ax.plot(T_vals, gen_gaps, "^--", color="#4CAF50", alpha=0.7,
                label="|Gen. Gap|", zorder=4)

        ax.set_xlabel("Training Steps $T$")
        if idx == 0:
            ax.set_ylabel("Bound / Gap")
        ax.set_title(f"$m = {m}$")
        ax.set_ylim(bottom=0)

        # Legend only on first panel
        if idx == 0:
            ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9)

    fig.suptitle(f"{DATASET_LABELS[dataset_name]}  —  Generalization Bounds vs Training Steps",
                 fontsize=20, y=1.02)
    plt.tight_layout()
    pdf_path = os.path.join(fig_dir, f"bounds_vs_T_{dataset_name}.pdf")
    fig.savefig(pdf_path, dpi=300)
    png_path = os.path.join(fig_dir, f"bounds_vs_T_{dataset_name}.png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"  ✓ {pdf_path}")
    print(f"  ✓ {png_path}")


def plot_bounds_vs_m(dataset_name, records, fig_dir):
    """
    For a fixed T (the maximum T in the sweep), plot EW bound, HRS sound,
    Hoeffding as a function of m (sample size).
    """
    # Group by T, pick T_max
    T_groups = {}
    for r in records:
        T_groups.setdefault(r["T"], []).append(r)

    T_max = max(T_groups.keys())
    group = sorted(T_groups[T_max], key=lambda r: r["m"])

    m_vals    = [r["m"] for r in group]
    ew_bounds = [r["ew_bound"] for r in group]
    hoeffding = [r["hoeffding"] for r in group]
    gen_gaps  = [abs(r["gen_gap"]) for r in group]
    val_accs  = [r["val_acc"] for r in group]

    hrs_any_valid = any(r.get("hrs_valid", False) for r in records)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(m_vals, ew_bounds, "o-", color="#2196F3",
            label="EW AGT Bound", zorder=5)
    ax.axhline(hoeffding[0], ls="--", color="#9E9E9E", lw=1.5,
               label="Hoeffding", zorder=3)

    if hrs_any_valid:
        hrs_vals, hrs_m = [], []
        for r in group:
            v = r.get("hrs_sound", "inf")
            if v != "inf" and v < 2.0:
                hrs_vals.append(v)
                hrs_m.append(r["m"])
        if hrs_vals:
            ax.plot(hrs_m, hrs_vals, "s-", color="#F44336",
                    label="HRS Sound", zorder=4)

    # HRS empirical bound
    hrs_emp_vals, hrs_emp_m = [], []
    for r in group:
        v = r.get("hrs_emp_raw", "inf")
        if v != "inf" and isinstance(v, (int, float)) and v < 2.0:
            hrs_emp_vals.append(v)
            hrs_emp_m.append(r["m"])
    if hrs_emp_vals:
        ax.plot(hrs_emp_m, hrs_emp_vals, "D--", color="#FF5722",
                label="HRS Empirical", zorder=4)

    # DDS convex empirical bound
    dds_cvx_vals, dds_cvx_m = [], []
    for r in group:
        v = r.get("dds_convex_emp")
        if v is not None and v < 1.5:
            dds_cvx_vals.append(v)
            dds_cvx_m.append(r["m"])
    if dds_cvx_vals:
        ax.plot(dds_cvx_m, dds_cvx_vals, "p-.", color="#9C27B0",
                label="DDS Convex", zorder=4)

    # DDS non-convex empirical bound
    dds_nc_vals, dds_nc_m = [], []
    for r in group:
        v = r.get("dds_nonconvex_emp")
        if v is not None and v < 1.5:
            dds_nc_vals.append(v)
            dds_nc_m.append(r["m"])
    if dds_nc_vals:
        ax.plot(dds_nc_m, dds_nc_vals, "h-.", color="#009688",
                label="DDS Non-Convex", zorder=4)

    ax.plot(m_vals, gen_gaps, "^--", color="#4CAF50", alpha=0.7,
            label="|Gen. Gap|", zorder=4)

    ax.set_xlabel("Training Samples $m$")
    ax.set_ylabel("Bound / Gap")
    ax.set_title(f"{DATASET_LABELS[dataset_name]}  ($T = {T_max}$)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9)

    plt.tight_layout()
    pdf_path = os.path.join(fig_dir, f"bounds_vs_m_{dataset_name}.pdf")
    fig.savefig(pdf_path, dpi=300)
    png_path = os.path.join(fig_dir, f"bounds_vs_m_{dataset_name}.png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"  ✓ {pdf_path}")
    print(f"  ✓ {png_path}")


def plot_accuracy_vs_T(dataset_name, records, fig_dir):
    """
    Training and validation accuracy vs T for each m.
    """
    m_groups = {}
    for r in records:
        m_groups.setdefault(r["m"], []).append(r)
    for m in m_groups:
        m_groups[m].sort(key=lambda r: r["T"])

    m_values = sorted(m_groups.keys())
    n_m = len(m_values)

    fig, axes = plt.subplots(1, n_m, figsize=(5.5 * n_m, 5), squeeze=False)
    axes = axes[0]

    for idx, m in enumerate(m_values):
        ax = axes[idx]
        group = m_groups[m]
        T_vals     = [r["T"] for r in group]
        train_accs = [r["train_acc"] for r in group]
        val_accs   = [r["val_acc"] for r in group]

        ax.plot(T_vals, train_accs, "o-", color="#FF9800", label="Train Acc")
        ax.plot(T_vals, val_accs,   "s-", color="#673AB7", label="Val Acc")

        ax.set_xlabel("Training Steps $T$")
        if idx == 0:
            ax.set_ylabel("Accuracy")
        ax.set_title(f"$m = {m}$")
        ax.set_ylim(0.3, 1.05)
        if idx == 0:
            ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9)

    fig.suptitle(f"{DATASET_LABELS[dataset_name]}  —  Accuracy vs Training Steps",
                 fontsize=20, y=1.02)
    plt.tight_layout()

    pdf_path = os.path.join(fig_dir, f"accuracy_vs_T_{dataset_name}.pdf")
    fig.savefig(pdf_path, dpi=300)
    png_path = os.path.join(fig_dir, f"accuracy_vs_T_{dataset_name}.png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"  ✓ {pdf_path}")
    print(f"  ✓ {png_path}")


def plot_eps_decomposition(dataset_name, records, fig_dir):
    """
    Show the EW bound decomposition: hoeffding + ew_eps_avg components
    for each m, as stacked-ish lines vs T.
    """
    m_groups = {}
    for r in records:
        m_groups.setdefault(r["m"], []).append(r)
    for m in m_groups:
        m_groups[m].sort(key=lambda r: r["T"])

    m_values = sorted(m_groups.keys())
    n_m = len(m_values)

    fig, axes = plt.subplots(1, n_m, figsize=(5.5 * n_m, 5), squeeze=False)
    axes = axes[0]

    for idx, m in enumerate(m_values):
        ax = axes[idx]
        group = m_groups[m]
        T_vals     = [r["T"] for r in group]
        hoeffding  = [r["hoeffding"] for r in group]
        eps_avg    = [r["ew_eps_avg"] for r in group]
        ew_bounds  = [r["ew_bound"] for r in group]

        ax.fill_between(T_vals, 0, hoeffding, alpha=0.3, color="#9E9E9E",
                        label="Hoeffding")
        ax.fill_between(T_vals, hoeffding, ew_bounds, alpha=0.3,
                        color="#2196F3", label="EW $\\bar{\\varepsilon}$")
        ax.plot(T_vals, ew_bounds, "o-", color="#2196F3",
                label="EW Bound (total)", zorder=5)

        ax.set_xlabel("Training Steps $T$")
        if idx == 0:
            ax.set_ylabel("Bound Value")
        ax.set_title(f"$m = {m}$")
        ax.set_ylim(bottom=0)
        if idx == 0:
            ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9)

    fig.suptitle(f"{DATASET_LABELS[dataset_name]}  —  EW Bound Decomposition",
                 fontsize=20, y=1.02)
    plt.tight_layout()
    pdf_path = os.path.join(fig_dir, f"eps_decomp_{dataset_name}.pdf")
    fig.savefig(pdf_path, dpi=300)
    png_path = os.path.join(fig_dir, f"eps_decomp_{dataset_name}.png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"  ✓ {pdf_path}")
    print(f"  ✓ {png_path}")


def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)

    datasets = ["half_moons", "mnist", "dermamnist", "cifar_catdog"]

    for ds in datasets:
        records = load_results(ds)
        if records is None:
            print(f"⚠  No results for {ds}, skipping.")
            continue

        print(f"\n{'='*60}")
        print(f"Plotting: {DATASET_LABELS[ds]}  ({len(records)} records)")
        print(f"{'='*60}")

        plot_bounds_vs_T(ds, records, FIGURE_DIR)
        plot_bounds_vs_m(ds, records, FIGURE_DIR)
        plot_accuracy_vs_T(ds, records, FIGURE_DIR)
        plot_eps_decomposition(ds, records, FIGURE_DIR)

    print(f"\n✅ All figures saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
