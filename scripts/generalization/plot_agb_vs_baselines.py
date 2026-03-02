"""
Unified comparison plots: AGB methods vs stability baselines.

Sources:
  1. paper_sweep_*.json       — EW bound + HRS + DDS + Hoeffding baselines
  2. paper_sweep_agb_*.json   — AGB epoch/batch bounds
  3. batch_size_ablation_half_moons.json — batch-size degradation sweep

Figures per dataset:
  A. Certified test error vs T  (AGB-Epoch, AGB-Batch, HRS, DDS, |Gen Gap|)
  B. Certified test error vs m  (at T_max)

Batch-size ablation figures:
  C. Bound vs n_batches   (HRS vs AGB-Epoch vs AGB-Batch, per m and T)
"""

import json
import os
import math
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
FIGURE_DIR  = os.path.join(os.path.dirname(__file__), "..", "..", "figure", "comparison")

DATASET_LABELS = {
    "half_moons":   "Half-Moons",
    "mnist":        "MNIST Even/Odd",
    "dermamnist":   "DermaMNIST",
    "cifar_catdog": "CIFAR Cat/Dog",
}

# Colour palette
C_EPOCH    = "#E65100"   # deep orange — our main contribution
C_BATCH    = "#7B1FA2"   # purple
C_HRS      = "#D32F2F"   # red
C_DDS      = "#00897B"   # teal
C_HOEFF    = "#9E9E9E"   # grey
C_GAP      = "#2E7D32"   # green


# ═══════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════

def load_and_merge(dataset_name):
    """Merge baseline sweep with AGB sweep by (m, T)."""
    base_path = os.path.join(RESULTS_DIR, f"paper_sweep_{dataset_name}.json")
    agb_path  = os.path.join(RESULTS_DIR, f"paper_sweep_agb_{dataset_name}.json")

    if not os.path.exists(base_path) or not os.path.exists(agb_path):
        return None

    with open(base_path) as f:
        base_recs = json.load(f)
    with open(agb_path) as f:
        agb_recs = json.load(f)

    base_lookup = {(r["m"], r["T"]): r for r in base_recs}
    agb_lookup  = {(r["m"], r["T"]): r for r in agb_recs}

    merged = []
    for key in sorted(base_lookup.keys()):
        if key not in agb_lookup:
            continue
        rec = {**base_lookup[key], **agb_lookup[key]}
        merged.append(rec)

    return merged


def load_batch_ablation():
    path = os.path.join(RESULTS_DIR, "batch_size_ablation_half_moons.json")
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
# Figure A: Certified Test Error vs T  (all methods)
# ═══════════════════════════════════════════════════════════════════════

def plot_bounds_vs_T(dataset_name, records, fig_dir):
    m_groups = group_by_m(records)
    m_values = sorted(m_groups.keys())
    n_m = len(m_values)

    fig, axes = plt.subplots(1, n_m, figsize=(4.5 * n_m, 4.2), squeeze=False)
    axes = axes[0]

    for idx, m_val in enumerate(m_values):
        ax = axes[idx]
        group = m_groups[m_val]

        T_vals = [r["T"] for r in group]

        # AGB bounds
        epoch_bounds = [r["agb_epoch_bound"] for r in group]
        batch_bounds = [r["batch_level_bound"] for r in group]

        # Baselines
        gen_gaps = [abs(r["gen_gap"]) for r in group]
        hoeffding = [r["hoeffding"] for r in group]

        # Plot AGB
        ax.plot(T_vals, epoch_bounds, "o-", color=C_EPOCH,
                label="AGB (epoch)", zorder=6, markersize=5)
        ax.plot(T_vals, batch_bounds, "s--", color=C_BATCH,
                label="AGB (batch)", zorder=5, markersize=5, alpha=0.8)

        # HRS sound (if valid)
        hrs_T, hrs_v = [], []
        for r in group:
            v = r.get("hrs_sound", None)
            if v is not None and r.get("hrs_valid", False) and v < 1.5:
                hrs_T.append(r["T"])
                hrs_v.append(v)
        if hrs_v:
            ax.plot(hrs_T, hrs_v, "D-", color=C_HRS,
                    label="HRS", zorder=4, markersize=5, alpha=0.8)

        # DDS non-convex sound
        dds_T, dds_v = [], []
        for r in group:
            v = r.get("dds_nonconvex_sound", None)
            if v is not None and v < 1.5:
                dds_T.append(r["T"])
                dds_v.append(v)
        if dds_v:
            ax.plot(dds_T, dds_v, "p-.", color=C_DDS,
                    label="DDS", zorder=4, markersize=5, alpha=0.8)

        # Hoeffding
        ax.axhline(hoeffding[0], ls=":", color=C_HOEFF, lw=1.5,
                   label="Hoeffding", zorder=2)

        # Gen gap
        ax.plot(T_vals, gen_gaps, "^:", color=C_GAP, alpha=0.6,
                label="|Gen. Gap|", zorder=3, markersize=4)

        ax.set_xlabel("Training Epochs $T$")
        if idx == 0:
            ax.set_ylabel("Certified Test Error")
        ax.set_title(f"$m = {m_val}$")
        ax.set_ylim(bottom=0, top=min(1.0, max(batch_bounds + epoch_bounds) * 1.3))

        if idx == 0:
            ax.legend(loc="upper left", frameon=True, fancybox=True,
                      framealpha=0.9, ncol=1, fontsize=10)

    fig.suptitle(f"{DATASET_LABELS[dataset_name]}: Bounds vs Training Epochs",
                 fontsize=18, y=1.02)
    plt.tight_layout()
    for ext in ["pdf", "png"]:
        path = os.path.join(fig_dir, f"bounds_vs_T_{dataset_name}.{ext}")
        fig.savefig(path, dpi=300 if ext == "pdf" else 150)
    plt.close(fig)
    print(f"  ✓ bounds_vs_T_{dataset_name}")


# ═══════════════════════════════════════════════════════════════════════
# Figure B: Certified Test Error vs m   (at T_max)
# ═══════════════════════════════════════════════════════════════════════

def plot_bounds_vs_m(dataset_name, records, fig_dir):
    T_groups = {}
    for r in records:
        T_groups.setdefault(r["T"], []).append(r)
    T_max = max(T_groups.keys())
    group = sorted(T_groups[T_max], key=lambda r: r["m"])

    m_vals       = [r["m"] for r in group]
    epoch_bounds = [r["agb_epoch_bound"] for r in group]
    batch_bounds = [r["batch_level_bound"] for r in group]
    gen_gaps     = [abs(r["gen_gap"]) for r in group]
    hoeffding    = group[0]["hoeffding"]

    fig, ax = plt.subplots(figsize=(6, 4.5))

    ax.plot(m_vals, epoch_bounds, "o-", color=C_EPOCH, label="AGB (epoch)", zorder=6)
    ax.plot(m_vals, batch_bounds, "s--", color=C_BATCH, label="AGB (batch)", zorder=5, alpha=0.8)

    # HRS
    hrs_m, hrs_v = [], []
    for r in group:
        v = r.get("hrs_sound")
        if v is not None and r.get("hrs_valid", False) and v < 1.5:
            hrs_m.append(r["m"])
            hrs_v.append(v)
    if hrs_v:
        ax.plot(hrs_m, hrs_v, "D-", color=C_HRS, label="HRS", zorder=4, alpha=0.8)

    # DDS
    dds_m, dds_v = [], []
    for r in group:
        v = r.get("dds_nonconvex_sound")
        if v is not None and v < 1.5:
            dds_m.append(r["m"])
            dds_v.append(v)
    if dds_v:
        ax.plot(dds_m, dds_v, "p-.", color=C_DDS, label="DDS", zorder=4, alpha=0.8)

    ax.axhline(hoeffding, ls=":", color=C_HOEFF, lw=1.5, label="Hoeffding", zorder=2)
    ax.plot(m_vals, gen_gaps, "^:", color=C_GAP, alpha=0.6, label="|Gen. Gap|", zorder=3)

    ax.set_xlabel("Training Samples $m$")
    ax.set_ylabel("Certified Test Error")
    ax.set_title(f"{DATASET_LABELS[dataset_name]} ($T = {T_max}$)")
    ax.set_ylim(bottom=0)
    ax.set_xscale("log")
    ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.9, fontsize=11)

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        path = os.path.join(fig_dir, f"bounds_vs_m_{dataset_name}.{ext}")
        fig.savefig(path, dpi=300 if ext == "pdf" else 150)
    plt.close(fig)
    print(f"  ✓ bounds_vs_m_{dataset_name}")


# ═══════════════════════════════════════════════════════════════════════
# Figure C: Batch-size ablation (HRS vs AGB vs n_batches)
# ═══════════════════════════════════════════════════════════════════════

def plot_batch_size_ablation(records, fig_dir):
    """Plot bound vs n_batches for each (m, T) combination."""
    # Group by (m, T)
    mt_groups = {}
    for r in records:
        key = (r["m"], r["T"])
        mt_groups.setdefault(key, []).append(r)
    for key in mt_groups:
        mt_groups[key].sort(key=lambda r: r["n_batches"])

    # Pick representative T values to plot: T=10, T=50
    T_to_show = [10, 50]
    m_values = sorted(set(r["m"] for r in records))

    for T_val in T_to_show:
        cols = [m for m in m_values if (m, T_val) in mt_groups]
        if not cols:
            continue

        fig, axes = plt.subplots(1, len(cols), figsize=(4.5 * len(cols), 4.2),
                                  squeeze=False)
        axes = axes[0]

        for idx, m_val in enumerate(cols):
            ax = axes[idx]
            group = mt_groups[(m_val, T_val)]

            nb_vals = [r["n_batches"] for r in group]
            hrs     = [min(r["hrs_bound"], 2.0) for r in group]  # cap at 2
            epoch   = [r["agb_epoch_bound"] for r in group]
            batch   = [r["agb_batch_bound"] for r in group]

            ax.plot(nb_vals, hrs, "D-", color=C_HRS, label="HRS", zorder=5, markersize=5)
            ax.plot(nb_vals, epoch, "o-", color=C_EPOCH, label="AGB (epoch)",
                    zorder=6, markersize=5)
            ax.plot(nb_vals, batch, "s--", color=C_BATCH, label="AGB (batch)",
                    zorder=5, markersize=5, alpha=0.8)

            # Mark where HRS exceeds 1.0
            hrs_raw = [r["hrs_bound"] for r in group]
            for i, (nb, h) in enumerate(zip(nb_vals, hrs_raw)):
                if h > 1.0 and i == 0 or (i > 0 and hrs_raw[i-1] <= 1.0):
                    ax.axvline(nb, color=C_HRS, ls=":", alpha=0.4, lw=1)
                    ax.text(nb, 1.85, "vacuous", fontsize=8, color=C_HRS,
                            ha="center", va="top")

            ax.set_xlabel("Number of Batches")
            if idx == 0:
                ax.set_ylabel("Certified Test Error")
            ax.set_title(f"$m = {m_val}$")
            ax.set_xscale("log")
            ax.set_ylim(0, 2.05)
            ax.axhline(1.0, ls=":", color=C_HOEFF, lw=1, alpha=0.5)

            if idx == 0:
                ax.legend(loc="upper left", frameon=True, fancybox=True,
                          framealpha=0.9, fontsize=10)

        fig.suptitle(f"Half-Moons: Batch-Size Degradation ($T = {T_val}$)",
                     fontsize=18, y=1.02)
        plt.tight_layout()
        for ext in ["pdf", "png"]:
            path = os.path.join(fig_dir, f"batch_ablation_T{T_val}.{ext}")
            fig.savefig(path, dpi=300 if ext == "pdf" else 150)
        plt.close(fig)
        print(f"  ✓ batch_ablation_T{T_val}")

    # Also: for a fixed m, show all T values in one plot
    m_fixed = 100
    T_at_m = sorted(set(r["T"] for r in records if r["m"] == m_fixed))

    fig, axes = plt.subplots(1, len(T_at_m), figsize=(4.5 * len(T_at_m), 4.2),
                              squeeze=False)
    axes = axes[0]

    for idx, T_val in enumerate(T_at_m):
        ax = axes[idx]
        group = sorted([r for r in records if r["m"] == m_fixed and r["T"] == T_val],
                       key=lambda r: r["n_batches"])

        nb_vals = [r["n_batches"] for r in group]
        hrs     = [min(r["hrs_bound"], 2.0) for r in group]
        epoch   = [r["agb_epoch_bound"] for r in group]
        batch   = [r["agb_batch_bound"] for r in group]

        ax.plot(nb_vals, hrs, "D-", color=C_HRS, label="HRS", zorder=5, markersize=5)
        ax.plot(nb_vals, epoch, "o-", color=C_EPOCH, label="AGB (epoch)",
                zorder=6, markersize=5)
        ax.plot(nb_vals, batch, "s--", color=C_BATCH, label="AGB (batch)",
                zorder=5, markersize=5, alpha=0.8)

        ax.set_xlabel("Number of Batches")
        if idx == 0:
            ax.set_ylabel("Certified Test Error")
        ax.set_title(f"$T = {T_val}$")
        ax.set_xscale("log")
        ax.set_ylim(0, 2.05)
        ax.axhline(1.0, ls=":", color=C_HOEFF, lw=1, alpha=0.5)

        if idx == 0:
            ax.legend(loc="upper left", frameon=True, fancybox=True,
                      framealpha=0.9, fontsize=10)

    fig.suptitle(f"Half-Moons: Batch-Size Degradation ($m = {m_fixed}$)",
                 fontsize=18, y=1.02)
    plt.tight_layout()
    for ext in ["pdf", "png"]:
        path = os.path.join(fig_dir, f"batch_ablation_m{m_fixed}.{ext}")
        fig.savefig(path, dpi=300 if ext == "pdf" else 150)
    plt.close(fig)
    print(f"  ✓ batch_ablation_m{m_fixed}")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)

    datasets = ["half_moons", "mnist", "dermamnist", "cifar_catdog"]

    for ds in datasets:
        records = load_and_merge(ds)
        if records is None:
            print(f"⚠  No results for {ds}, skipping.")
            continue

        print(f"\n{'='*60}")
        print(f"{DATASET_LABELS[ds]}  ({len(records)} merged records)")
        print(f"{'='*60}")

        plot_bounds_vs_T(ds, records, FIGURE_DIR)
        plot_bounds_vs_m(ds, records, FIGURE_DIR)

    # Batch-size ablation
    ablation = load_batch_ablation()
    if ablation:
        print(f"\n{'='*60}")
        print(f"Batch-Size Ablation  ({len(ablation)} records)")
        print(f"{'='*60}")
        plot_batch_size_ablation(ablation, FIGURE_DIR)

    print(f"\n✅ All figures saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
