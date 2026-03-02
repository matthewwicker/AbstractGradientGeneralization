"""
Post-process existing sweep results for certified checkpoint selection.

Reads paper_sweep_*.json files (already computed) and evaluates:
  certified_test_error(t) = train_error(t) + bound(t)

Selects the checkpoint t* that minimizes this for each method, then reports
the actual test error and tightness of the guarantee.

Zero additional computation — pure post-processing of existing results.
"""

import json
import os
import sys

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")
DATASETS = ["half_moons", "mnist", "dermamnist", "cifar_catdog"]


def analyze_dataset(dataset_name):
    json_path = os.path.join(RESULTS_DIR, f"paper_sweep_{dataset_name}.json")
    with open(json_path) as f:
        records = json.load(f)

    # Group by m
    by_m = {}
    for r in records:
        by_m.setdefault(r["m"], []).append(r)

    results = []
    for m in sorted(by_m):
        rows = sorted(by_m[m], key=lambda r: r["T"])

        # Build per-T data
        T_vals = [r["T"] for r in rows]
        train_errs = {r["T"]: 1.0 - r["train_acc"] for r in rows}
        val_errs = {r["T"]: 1.0 - r["val_acc"] for r in rows}

        # Bounds (clamped to [0, 1] for meaningful comparison)
        ew_bounds = {r["T"]: min(r["ew_bound"], 1.0) for r in rows}

        # HRS: use hp_empirical (always available), clamp to 1
        hrs_bounds = {r["T"]: min(r.get("hrs_hp_empirical", 1.0), 1.0) for r in rows}

        # DDS non-convex empirical high-prob, clamp to 1
        dds_bounds = {r["T"]: min(r.get("dds_nonconvex_emp_hp", 1.0), 1.0) for r in rows}

        # Certified test error = train_error + bound
        ew_obj = {T: train_errs[T] + ew_bounds[T] for T in T_vals}
        hrs_obj = {T: train_errs[T] + hrs_bounds[T] for T in T_vals}
        dds_obj = {T: train_errs[T] + dds_bounds[T] for T in T_vals}

        # Select best checkpoint per method
        oracle_T = min(T_vals, key=lambda T: val_errs[T])
        ew_T = min(T_vals, key=lambda T: ew_obj[T])
        hrs_T = min(T_vals, key=lambda T: hrs_obj[T])
        dds_T = min(T_vals, key=lambda T: dds_obj[T])
        no_sel_T = max(T_vals)

        result = {
            "dataset": dataset_name,
            "m": m,
            "n_checkpoints": len(T_vals),
            "T_values": T_vals,
            # Per-checkpoint curves
            "train_errors": {str(T): round(train_errs[T], 6) for T in T_vals},
            "val_errors": {str(T): round(val_errs[T], 6) for T in T_vals},
            "ew_bounds": {str(T): round(ew_bounds[T], 6) for T in T_vals},
            "hrs_bounds": {str(T): round(hrs_bounds[T], 6) for T in T_vals},
            "dds_bounds": {str(T): round(dds_bounds[T], 6) for T in T_vals},
            "ew_cert_obj": {str(T): round(ew_obj[T], 6) for T in T_vals},
            "hrs_cert_obj": {str(T): round(hrs_obj[T], 6) for T in T_vals},
            "dds_cert_obj": {str(T): round(dds_obj[T], 6) for T in T_vals},
            # Selection results
            "oracle": {
                "T": oracle_T,
                "test_error": round(val_errs[oracle_T], 6),
            },
            "ew": {
                "T": ew_T,
                "test_error": round(val_errs[ew_T], 6),
                "certified_test_error": round(ew_obj[ew_T], 6),
                "cert_gap": round(ew_obj[ew_T] - val_errs[ew_T], 6),
            },
            "hrs": {
                "T": hrs_T,
                "test_error": round(val_errs[hrs_T], 6),
                "certified_test_error": round(hrs_obj[hrs_T], 6),
                "cert_gap": round(hrs_obj[hrs_T] - val_errs[hrs_T], 6),
            },
            "dds": {
                "T": dds_T,
                "test_error": round(val_errs[dds_T], 6),
                "certified_test_error": round(dds_obj[dds_T], 6),
                "cert_gap": round(dds_obj[dds_T] - val_errs[dds_T], 6),
            },
            "no_select": {
                "T": no_sel_T,
                "test_error": round(val_errs[no_sel_T], 6),
            },
        }
        results.append(result)

    return results


def print_results(all_results):
    print(f"\n{'='*110}")
    print("CERTIFIED CHECKPOINT SELECTION — Post-Processing Results")
    print(f"{'='*110}")
    print(f"{'Dataset':<14} {'m':>5} │ {'Orc T':>5} {'Orc Err':>8} │ "
          f"{'EW T':>4} {'EW Err':>7} {'EW Cert':>8} {'Gap':>7} │ "
          f"{'HRS T':>5} {'HRS Err':>8} {'HRS Crt':>8} {'Gap':>7} │ "
          f"{'DDS T':>5} {'DDS Err':>8}")
    print("─" * 110)

    for ds_results in all_results:
        for r in ds_results:
            o = r['oracle']
            e = r['ew']
            h = r['hrs']
            d = r['dds']
            print(f"{r['dataset']:<14} {r['m']:>5} │ "
                  f"T={o['T']:>2} {o['test_error']:.4f}  │ "
                  f"T={e['T']:>2} {e['test_error']:.4f} {e['certified_test_error']:.4f} {e['cert_gap']:+.4f} │ "
                  f"T={h['T']:>2}  {h['test_error']:.4f}  {h['certified_test_error']:.4f} {h['cert_gap']:+.4f} │ "
                  f"T={d['T']:>2}  {d['test_error']:.4f}")
        print()


def main():
    all_results = []
    for ds in DATASETS:
        results = analyze_dataset(ds)
        all_results.append(results)

        # Save per-dataset
        outfile = os.path.join(RESULTS_DIR, f"checkpoint_selection_{ds}.json")
        with open(outfile, 'w') as f:
            json.dump(results, f, indent=2)

    print_results(all_results)

    # Also save combined
    combined = {ds: results for ds, results in zip(DATASETS, all_results)}
    outfile = os.path.join(RESULTS_DIR, "checkpoint_selection_all.json")
    with open(outfile, 'w') as f:
        json.dump(combined, f, indent=2)
    print(f"✓ Saved combined results to {outfile}")


if __name__ == "__main__":
    main()
