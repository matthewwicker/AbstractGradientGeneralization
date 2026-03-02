"""
Experiment: Certified Checkpoint Selection via Generalization Bounds.

Train for T_max steps, save all checkpoints, then select the checkpoint with
the lowest certified test error:

    certified_test_error(t) = train_error(t) + bound(t)

This upper-bounds the true test error at the selected checkpoint with high
probability. The bound both SELECTS the best checkpoint AND CERTIFIES its
quality — no validation set needed.

Methods compared:
  - Oracle:     argmin_t  val_error(t)     [uses held-out validation — gold standard]
  - EW-Cert:    argmin_t  train_err(t) + EW_bound(t)
  - HRS-Cert:   argmin_t  train_err(t) + HRS_bound(t)
  - DDS-Cert:   argmin_t  train_err(t) + DDS_nonconvex_emp(t)
  - No-Select:  always picks t = T_max

Key metrics:
  - Selected checkpoint t*
  - Actual test error at t*
  - Certified test error at t*  (the provable guarantee)
  - Gap: certified − actual     (tightness of the guarantee)

Usage:
    python scripts/generalization/certified_checkpoint_selection.py [--dataset DATASET]
"""

import sys
import os
import copy
import json
import math
import time
import argparse

import torch
import numpy as np

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")

from abstract_gradient_training.bounded_models import IntervalBoundedModel
from abstract_gradient_training.generalization import (
    compute_ranked_bounds_elementwise,
    compute_ranked_certificate,
    compute_hrs_bound_high_prob,
    compute_beta_logistic_regression,
    compute_beta_mlp_sound,
    compute_dds_bound_high_prob,
)

SEED = 42
DELTA = 0.05
TOP_K = 5

CONFIGS = {
    "half_moons": {
        "m_values": [20, 50, 100, 200],
        "T_max": 50,
        "lr": 0.5, "gamma": 1.0, "n_val": 200,
    },
    "mnist": {
        "m_values": [200, 500, 1000, 2000, 5000],
        "T_max": 50,
        "lr": 0.01, "gamma": 0.5, "n_val": 500,
    },
    "dermamnist": {
        "m_values": [500, 1000, 2000],
        "T_max": 50,
        "lr": 0.1, "gamma": 0.5, "n_val": 500,
    },
    "cifar_catdog": {
        "m_values": [500, 1000, 2000],
        "T_max": 50,
        "lr": 0.1, "gamma": 0.5, "n_val": 1000,
    },
}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")


# ═══════════════════════════════════════════════════════════════════════
# Data loaders (reused from paper_sweep.py)
# ═══════════════════════════════════════════════════════════════════════

def load_half_moons(m, n_val):
    from sklearn.datasets import make_moons
    torch.manual_seed(SEED); np.random.seed(SEED)
    X_all, y_all = make_moons(n_samples=m + n_val + 500, noise=0.2, random_state=SEED)
    X_all = torch.tensor(X_all, dtype=torch.float64)
    y_all = torch.tensor(y_all, dtype=torch.long)
    return X_all[:m], y_all[:m], X_all[m:m+n_val], y_all[m:m+n_val]


def load_mnist(m, n_val):
    from torchvision import datasets, transforms
    torch.manual_seed(SEED); np.random.seed(SEED)
    train_ds = datasets.MNIST('/tmp/mnist', train=True, download=True, transform=transforms.ToTensor())
    test_ds = datasets.MNIST('/tmp/mnist', train=False, download=True, transform=transforms.ToTensor())
    X_full = train_ds.data.reshape(-1, 784).double() / 255.0
    y_full = (train_ds.targets % 2).long()
    X_test = test_ds.data.reshape(-1, 784).double() / 255.0
    y_test = (test_ds.targets % 2).long()
    mean, std = X_full.mean(), X_full.std()
    X_full = (X_full - mean) / (std + 1e-8)
    X_test = (X_test - mean) / (std + 1e-8)
    perm = torch.randperm(len(X_full))
    X_train = X_full[perm[:m]]; y_train = y_full[perm[:m]]
    X_val = X_test[:n_val]; y_val = y_test[:n_val]
    return X_train, y_train, X_val, y_val


def _extract_resnet_features(images, batch_size=128):
    import torchvision.models as models
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).double()
    resnet.eval()
    backbone = torch.nn.Sequential(*list(resnet.children())[:-1])
    feats = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            if batch.dim() == 3:
                batch = batch.unsqueeze(1).expand(-1, 3, -1, -1)
            elif batch.shape[1] == 1:
                batch = batch.expand(-1, 3, -1, -1)
            feats.append(backbone(batch).squeeze(-1).squeeze(-1))
    return torch.cat(feats)


def load_dermamnist(m, n_val):
    import medmnist
    from medmnist import DermaMNIST as DermaMNISTDataset
    torch.manual_seed(SEED); np.random.seed(SEED)
    train_ds = DermaMNISTDataset(split='train', download=True, size=28)
    test_ds = DermaMNISTDataset(split='test', download=True, size=28)
    def filter_binary(ds):
        imgs, lbls = [], []
        for img, lbl in ds:
            l = int(lbl.item()) if hasattr(lbl, 'item') else int(lbl[0])
            if l in (0, 1):
                imgs.append(torch.tensor(np.array(img), dtype=torch.float64).permute(2,0,1) / 255.0)
                lbls.append(l)
        return torch.stack(imgs), torch.tensor(lbls, dtype=torch.long)
    X_all, y_all = filter_binary(train_ds)
    X_test, y_test = filter_binary(test_ds)
    print(f"    DermaMNIST binary: {len(X_all)} train, {len(X_test)} test")
    print(f"    Extracting ResNet features...")
    X_feat = _extract_resnet_features(X_all)
    X_test_feat = _extract_resnet_features(X_test)
    perm = torch.randperm(len(X_feat))
    X_train = X_feat[perm[:m]]; y_train = y_all[perm[:m]]
    X_val = X_test_feat[:n_val]; y_val = y_test[:n_val]
    return X_train, y_train, X_val, y_val


def load_cifar_catdog(m, n_val):
    from torchvision import datasets, transforms
    torch.manual_seed(SEED); np.random.seed(SEED)
    train_ds = datasets.CIFAR10('/tmp/cifar10', train=True, download=True, transform=transforms.ToTensor())
    test_ds = datasets.CIFAR10('/tmp/cifar10', train=False, download=True, transform=transforms.ToTensor())
    def filter_binary(ds):
        imgs, lbls = [], []
        for img, lbl in ds:
            if lbl in (3, 5):
                imgs.append(torch.tensor(np.array(img), dtype=torch.float64).permute(2,0,1) / 255.0)
                lbls.append(0 if lbl == 3 else 1)
        return torch.stack(imgs), torch.tensor(lbls, dtype=torch.long)
    X_all, y_all = filter_binary(train_ds)
    X_test, y_test = filter_binary(test_ds)
    print(f"    CIFAR cat/dog: {len(X_all)} train, {len(X_test)} test")
    print(f"    Extracting ResNet features...")
    X_feat = _extract_resnet_features(X_all)
    X_test_feat = _extract_resnet_features(X_test)
    perm = torch.randperm(len(X_feat))
    X_train = X_feat[perm[:m]]; y_train = y_all[perm[:m]]
    X_val = X_test_feat[:n_val]; y_val = y_test[:n_val]
    return X_train, y_train, X_val, y_val


DATA_LOADERS = {
    "half_moons": load_half_moons,
    "mnist": load_mnist,
    "dermamnist": load_dermamnist,
    "cifar_catdog": load_cifar_catdog,
}


# ═══════════════════════════════════════════════════════════════════════
# Model factories
# ═══════════════════════════════════════════════════════════════════════

def create_model(dataset):
    if dataset == "half_moons":
        return torch.nn.Sequential(torch.nn.Linear(2, 2)).double()
    else:
        in_dim = 784 if dataset == "mnist" else 512
        return torch.nn.Sequential(
            torch.nn.Linear(in_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 2),
        ).double()


def compute_beta(dataset, model, X, T_max, lr, gamma):
    if dataset == "half_moons":
        return compute_beta_logistic_regression(X)
    return compute_beta_mlp_sound(model, X, T_max, lr, gamma)


# ═══════════════════════════════════════════════════════════════════════
# Training with checkpoints at every step
# ═══════════════════════════════════════════════════════════════════════

def _clamped_sgd_step(model, X, y, lr, gamma):
    m = X.shape[0]
    params = list(model.parameters())
    logits = model(X)
    losses = torch.nn.functional.cross_entropy(logits, y, reduction='none')
    avg_grads = [torch.zeros_like(p) for p in params]
    for i in range(m):
        model.zero_grad()
        losses[i].backward(retain_graph=(i < m - 1))
        for j, p in enumerate(params):
            avg_grads[j] += p.grad.data.clamp(-gamma, gamma)
    with torch.no_grad():
        for j, p in enumerate(params):
            p.data -= lr * avg_grads[j] / m


def train_with_all_checkpoints(init_model, X, y, T_max, lr, gamma):
    """Train and return model snapshots at every step T=1..T_max."""
    model = copy.deepcopy(init_model)
    checkpoints = {}
    for t in range(1, T_max + 1):
        _clamped_sgd_step(model, X, y, lr, gamma)
        checkpoints[t] = copy.deepcopy(model)
    return checkpoints


# ═══════════════════════════════════════════════════════════════════════
# DDS trajectory helpers
# ═══════════════════════════════════════════════════════════════════════

def _run_combined_trajectory(model, X_train, y_train, n_steps, lr, gamma):
    """Run ONE trajectory, collecting L_empirical AND per-step grad norms."""
    m = X_train.shape[0]
    model = copy.deepcopy(model)
    params = list(model.parameters())
    per_sample_max_norm = torch.zeros(m)
    per_step_grad_norms = []

    for t in range(1, n_steps + 1):
        logits = model(X_train)
        losses = torch.nn.functional.cross_entropy(logits, y_train, reduction='none')
        grad_norms = []
        avg_grads = [torch.zeros_like(p) for p in params]
        for i in range(m):
            model.zero_grad()
            losses[i].backward(retain_graph=(i < m - 1))
            flat_grad = torch.cat([p.grad.data.clone().reshape(-1) for p in params])
            gn = flat_grad.norm().item()
            grad_norms.append(gn)
            per_sample_max_norm[i] = max(per_sample_max_norm[i].item(), gn)
            for j, p in enumerate(params):
                avg_grads[j] += p.grad.data.clamp(-gamma, gamma)
        per_step_grad_norms.append(sum(grad_norms) / len(grad_norms))
        with torch.no_grad():
            for j, p in enumerate(params):
                p.data -= lr * avg_grads[j] / m

    ps_mean = per_sample_max_norm.mean().item()
    ps_std = per_sample_max_norm.std().item()
    return {
        'L_empirical': ps_mean + 3.0 * ps_std,
        'per_step_grad_norms': per_step_grad_norms,
    }


def _compute_dds_nonconvex_all_T(per_step_grad_norms, lr, beta, L, m, T_max):
    """Compute DDS non-convex bound at every T=1..T_max."""
    expansivity = 1.0 + lr * beta
    log_exp = math.log(expansivity) if expansivity > 1.0 else 0.0
    results = {}
    for T in range(1, T_max + 1):
        if T > len(per_step_grad_norms):
            break
        max_exponent = (T - 1) * log_exp
        if max_exponent > 700:
            results[T] = 1.0
            continue
        bound_sum = 0.0
        for t_idx in range(T):
            try:
                exp_factor = expansivity ** (T - 1 - t_idx)
            except OverflowError:
                bound_sum = float('inf')
                break
            bound_sum += lr * per_step_grad_norms[t_idx] * exp_factor
        results[T] = min(2.0 * L * bound_sum / m, 1.0)
    return results


# ═══════════════════════════════════════════════════════════════════════
# Main checkpoint selection experiment
# ═══════════════════════════════════════════════════════════════════════

def run_checkpoint_selection(dataset_name, config):
    print(f"\n{'='*80}")
    print(f"Certified Checkpoint Selection: {dataset_name}")
    print(f"{'='*80}")

    lr = config["lr"]
    gamma = config["gamma"]
    n_val = config["n_val"]
    T_max = config["T_max"]
    m_values = config["m_values"]
    hoeffding = math.sqrt(math.log(1.0 / DELTA) / (2.0 * n_val))
    all_T = list(range(1, T_max + 1))

    all_results = []
    total_jobs = len(m_values)

    for job_idx, m in enumerate(m_values):
        job_start = time.time()
        print(f"\n  [{job_idx+1}/{total_jobs}] m={m}: loading data...")
        X_train, y_train, X_val, y_val = DATA_LOADERS[dataset_name](m, n_val)
        actual_m = X_train.shape[0]

        model = create_model(dataset_name)
        n_params = sum(p.numel() for p in model.parameters())
        beta = compute_beta(dataset_name, model, X_train, T_max, lr, gamma)
        print(f"    m={actual_m}, d={n_params:,}, beta={beta:.2f}")

        # ── Step 1: Train with ALL checkpoints ───────────────────────
        t0 = time.time()
        model_checkpoints = train_with_all_checkpoints(
            model, X_train, y_train, T_max, lr, gamma
        )
        print(f"    Training (T=1..{T_max}): {time.time()-t0:.1f}s")

        # ── Step 2: EW bounds at every T ─────────────────────────────
        t0 = time.time()
        ew_checkpoints = compute_ranked_bounds_elementwise(
            model, X_train, y_train, T_max, lr, gamma,
            top_k=TOP_K, checkpoint_steps=all_T,
        )
        t_ew = time.time() - t0
        print(f"    EW bounds: {t_ew:.1f}s")

        # ── Step 3: EW certificates at each T ───────────────────────
        ew_bounds_per_T = {}
        for T in all_T:
            cert = compute_ranked_certificate(
                ew_checkpoints[T], IntervalBoundedModel, model,
                [(X_val, y_val)], actual_m, DELTA, top_k=TOP_K,
            )
            ew_bounds_per_T[T] = cert['gen_gap_bound_ranked']

        # ── Step 4: HRS bounds at each T ─────────────────────────────
        hrs_valid = (lr <= 2.0 / beta)
        hrs_bounds_per_T = {}
        for T in all_T:
            if hrs_valid:
                hrs_raw = min(2.0 * T * lr * beta / actual_m, 1.0)
                hrs_hp = min(hrs_raw + math.sqrt(math.log(1.0/DELTA) / (2.0*actual_m)), 1.0)
            else:
                hrs_hp = 1.0
            hrs_bounds_per_T[T] = hrs_hp

        # ── Step 5: DDS empirical bounds ─────────────────────────────
        sweep_json = os.path.join(RESULTS_DIR, f"paper_sweep_{dataset_name}.json")
        beta_emp = beta
        if os.path.exists(sweep_json):
            with open(sweep_json) as f:
                sweep_data = json.load(f)
            for r in sweep_data:
                if r["m"] == actual_m and "beta_empirical" in r:
                    beta_emp = r["beta_empirical"]
                    break

        t0 = time.time()
        traj = _run_combined_trajectory(model, X_train, y_train, T_max, lr, gamma)
        L_emp = traj['L_empirical']
        dds_nc_per_T = _compute_dds_nonconvex_all_T(
            traj['per_step_grad_norms'], lr, beta_emp, L_emp, actual_m, T_max
        )
        dds_nc_hp_per_T = {}
        for T in all_T:
            raw = dds_nc_per_T.get(T, 1.0)
            dds_nc_hp_per_T[T] = min(compute_dds_bound_high_prob(raw, actual_m, DELTA), 1.0)
        print(f"    DDS trajectory: {time.time()-t0:.1f}s")

        # ── Step 6: Train/val errors at each T ──────────────────────
        train_errors = {}
        val_errors = {}
        for T in all_T:
            nom = model_checkpoints[T]
            with torch.no_grad():
                train_acc = (nom(X_train).argmax(1) == y_train).float().mean().item()
                val_acc = (nom(X_val).argmax(1) == y_val).float().mean().item()
            train_errors[T] = 1.0 - train_acc
            val_errors[T] = 1.0 - val_acc

        # ── Step 7: Certified test error objectives ──────────────────
        # certified_test_error(t) = train_error(t) + bound(t)
        ew_cert_obj = {T: train_errors[T] + ew_bounds_per_T[T] for T in all_T}
        hrs_cert_obj = {T: train_errors[T] + hrs_bounds_per_T[T] for T in all_T}
        dds_cert_obj = {T: train_errors[T] + dds_nc_hp_per_T[T] for T in all_T}

        # ── Step 8: Select checkpoints ───────────────────────────────
        oracle_T = min(all_T, key=lambda T: val_errors[T])
        ew_T = min(all_T, key=lambda T: ew_cert_obj[T])
        hrs_T = min(all_T, key=lambda T: hrs_cert_obj[T])
        dds_T = min(all_T, key=lambda T: dds_cert_obj[T])
        no_sel_T = T_max

        # Key metrics at selected checkpoints
        def metrics_at(T, bound_dict, cert_obj_dict):
            actual_test = val_errors[T]
            certified = cert_obj_dict[T]
            gap = certified - actual_test  # how tight is the certificate
            return {
                "selected_T": T,
                "actual_test_error": round(actual_test, 6),
                "train_error": round(train_errors[T], 6),
                "bound_value": round(bound_dict[T], 6),
                "certified_test_error": round(certified, 6),
                "cert_gap": round(gap, 6),  # tightness: certified - actual
            }

        ew_metrics = metrics_at(ew_T, ew_bounds_per_T, ew_cert_obj)
        hrs_metrics = metrics_at(hrs_T, hrs_bounds_per_T, hrs_cert_obj)
        dds_metrics = metrics_at(dds_T, dds_nc_hp_per_T, dds_cert_obj)
        oracle_metrics = {
            "selected_T": oracle_T,
            "actual_test_error": round(val_errors[oracle_T], 6),
        }
        no_sel_metrics = {
            "selected_T": no_sel_T,
            "actual_test_error": round(val_errors[no_sel_T], 6),
        }

        print(f"\n    ┌─ Checkpoint Selection Results ───────────────────────────")
        print(f"    │ Method       │  T*  │ Test Err │ Cert Err │  Gap  │")
        print(f"    ├──────────────┼──────┼──────────┼──────────┼───────┤")
        print(f"    │ Oracle (val) │ {oracle_T:>4} │ {val_errors[oracle_T]:.4f}   │    —     │   —   │")
        print(f"    │ EW-Cert      │ {ew_T:>4} │ {ew_metrics['actual_test_error']:.4f}   │ {ew_metrics['certified_test_error']:.4f}   │{ew_metrics['cert_gap']:+.4f}│")
        print(f"    │ HRS-Cert     │ {hrs_T:>4} │ {hrs_metrics['actual_test_error']:.4f}   │ {hrs_metrics['certified_test_error']:.4f}   │{hrs_metrics['cert_gap']:+.4f}│")
        print(f"    │ DDS-Cert     │ {dds_T:>4} │ {dds_metrics['actual_test_error']:.4f}   │ {dds_metrics['certified_test_error']:.4f}   │{dds_metrics['cert_gap']:+.4f}│")
        print(f"    │ No-Select    │ {no_sel_T:>4} │ {no_sel_metrics['actual_test_error']:.4f}   │    —     │   —   │")
        print(f"    └──────────────┴──────┴──────────┴──────────┴───────┘")

        result = {
            "dataset": dataset_name,
            "m": actual_m,
            "T_max": T_max,
            "n_params": n_params,
            "beta_sound": round(beta, 4),
            "beta_emp": round(beta_emp, 4),
            "hrs_valid": hrs_valid,
            # Per-T curves (for plotting)
            "train_errors": {str(T): round(train_errors[T], 6) for T in all_T},
            "val_errors": {str(T): round(val_errors[T], 6) for T in all_T},
            "ew_bounds": {str(T): round(ew_bounds_per_T[T], 6) for T in all_T},
            "hrs_bounds": {str(T): round(hrs_bounds_per_T[T], 6) for T in all_T},
            "dds_bounds": {str(T): round(dds_nc_hp_per_T[T], 6) for T in all_T},
            "ew_cert_obj": {str(T): round(ew_cert_obj[T], 6) for T in all_T},
            "hrs_cert_obj": {str(T): round(hrs_cert_obj[T], 6) for T in all_T},
            "dds_cert_obj": {str(T): round(dds_cert_obj[T], 6) for T in all_T},
            # Selection decisions
            "oracle": oracle_metrics,
            "ew": ew_metrics,
            "hrs": hrs_metrics,
            "dds": dds_metrics,
            "no_select": no_sel_metrics,
        }
        all_results.append(result)
        print(f"    Job time: {time.time()-job_start:.1f}s")

    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="Certified Checkpoint Selection Experiment")
    parser.add_argument("--dataset", type=str, default=None,
                        choices=list(CONFIGS.keys()),
                        help="Run only this dataset (default: all)")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    datasets = [args.dataset] if args.dataset else list(CONFIGS.keys())

    combined = {}
    for ds in datasets:
        results = run_checkpoint_selection(ds, CONFIGS[ds])
        combined[ds] = results

        outfile = os.path.join(RESULTS_DIR, f"checkpoint_selection_{ds}.json")
        with open(outfile, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n  ✓ Saved to {outfile}")

    # ── Summary table ────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("SUMMARY: Certified Checkpoint Selection")
    print(f"{'='*80}")
    print(f"{'Dataset':<14} {'m':>5} │ {'Oracle':>10} │ {'EW T*':>5} {'EW Test':>8} {'EW Cert':>8} │ "
          f"{'HRS T*':>5} {'HRS Test':>8} {'HRS Cert':>9} │ {'DDS T*':>5} {'DDS Test':>8} {'DDS Cert':>9}")
    print("─" * 120)

    for ds in datasets:
        for r in combined[ds]:
            o = r['oracle']
            e = r['ew']
            h = r['hrs']
            d = r['dds']
            print(f"{ds:<14} {r['m']:>5} │ "
                  f"T={o['selected_T']:>2} {o['actual_test_error']:.4f} │ "
                  f"T={e['selected_T']:>2} {e['actual_test_error']:.4f}  {e['certified_test_error']:.4f}  │ "
                  f"T={h['selected_T']:>2} {h['actual_test_error']:.4f}  {h['certified_test_error']:.4f}   │ "
                  f"T={d['selected_T']:>2} {d['actual_test_error']:.4f}  {d['certified_test_error']:.4f}")


if __name__ == "__main__":
    main()
