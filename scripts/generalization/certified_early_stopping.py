"""
Experiment: Certified Early Stopping via Generalization Bounds.

For each dataset and m value, trains for T_max steps and computes the certified
objective  train_error(T) + bound(T)  at every step T = 1..T_max.

Stopping criteria compared:
  - Oracle:     argmin_T  val_error(T)
  - EW-Cert:    argmin_T  train_error(T) + EW_bound(T)
  - HRS-Cert:   argmin_T  train_error(T) + HRS_bound(T)
  - DDS-Cert:   argmin_T  train_error(T) + DDS_nonconvex_emp(T)
  - No-Stop:    T = T_max

Usage:
    python scripts/generalization/certified_early_stopping.py [--dataset DATASET]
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
    print(f"    DermaMNIST: {len(X_all)} samples (pre-filter)")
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
    print(f"    CIFAR cat/dog: {len(X_all)} samples")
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
# DDS combined trajectory (reused from paper_sweep_dds.py)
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
# DDS convex at every T
# ═══════════════════════════════════════════════════════════════════════

def _compute_dds_convex_all_T(L, lr, T_max, m):
    """DDS convex bound at every T=1..T_max."""
    results = {}
    for T in range(1, T_max + 1):
        results[T] = min(2.0 * L * L * T * lr / m, 1.0)
    return results


# ═══════════════════════════════════════════════════════════════════════
# Main stopping experiment
# ═══════════════════════════════════════════════════════════════════════

def run_stopping_experiment(dataset_name, config):
    print(f"\n{'='*80}")
    print(f"Certified Early Stopping: {dataset_name}")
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

        # ── Step 1: Train with checkpoints at every T ────────────────
        t0 = time.time()
        model_checkpoints = train_with_all_checkpoints(
            model, X_train, y_train, T_max, lr, gamma
        )
        print(f"    Nominal training: {time.time()-t0:.1f}s")

        # ── Step 2: EW bounds at every T ─────────────────────────────
        t0 = time.time()
        ew_checkpoints = compute_ranked_bounds_elementwise(
            model, X_train, y_train, T_max, lr, gamma,
            top_k=TOP_K, checkpoint_steps=all_T,
        )
        t_ew = time.time() - t0
        print(f"    EW bounds (T=1..{T_max}): {t_ew:.1f}s")

        # ── Step 3: Evaluate EW certificates at each T ───────────────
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

        # ── Step 5: DDS empirical bounds at each T ───────────────────
        # Load empirical beta from existing sweep results
        sweep_json = os.path.join(RESULTS_DIR, f"paper_sweep_{dataset_name}.json")
        beta_emp = beta  # fallback to sound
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

        # ── Step 6: Compute train/val errors at each T ───────────────
        train_errors = {}
        val_errors = {}
        for T in all_T:
            nom = model_checkpoints[T]
            with torch.no_grad():
                train_acc = (nom(X_train).argmax(1) == y_train).float().mean().item()
                val_acc = (nom(X_val).argmax(1) == y_val).float().mean().item()
            train_errors[T] = 1.0 - train_acc
            val_errors[T] = 1.0 - val_acc

        # ── Step 7: Compute certified objectives ─────────────────────
        ew_obj = {T: train_errors[T] + ew_bounds_per_T[T] for T in all_T}
        hrs_obj = {T: train_errors[T] + hrs_bounds_per_T[T] for T in all_T}
        dds_obj = {T: train_errors[T] + dds_nc_hp_per_T[T] for T in all_T}

        # ── Step 8: Select stopping steps ────────────────────────────
        oracle_T = min(all_T, key=lambda T: val_errors[T])
        ew_stop_T = min(all_T, key=lambda T: ew_obj[T])
        hrs_stop_T = min(all_T, key=lambda T: hrs_obj[T])
        dds_stop_T = min(all_T, key=lambda T: dds_obj[T])
        no_stop_T = T_max

        oracle_val = val_errors[oracle_T]
        ew_val = val_errors[ew_stop_T]
        hrs_val = val_errors[hrs_stop_T]
        dds_val = val_errors[dds_stop_T]
        no_stop_val = val_errors[no_stop_T]

        ew_regret = ew_val - oracle_val
        hrs_regret = hrs_val - oracle_val
        dds_regret = dds_val - oracle_val
        no_stop_regret = no_stop_val - oracle_val

        print(f"    Stopping decisions:")
        print(f"      Oracle:   T*={oracle_T:>3}, val_err={oracle_val:.4f}")
        print(f"      EW-Cert:  T*={ew_stop_T:>3}, val_err={ew_val:.4f}, regret={ew_regret:+.4f}")
        print(f"      HRS-Cert: T*={hrs_stop_T:>3}, val_err={hrs_val:.4f}, regret={hrs_regret:+.4f}")
        print(f"      DDS-Cert: T*={dds_stop_T:>3}, val_err={dds_val:.4f}, regret={dds_regret:+.4f}")
        print(f"      No-Stop:  T*={no_stop_T:>3}, val_err={no_stop_val:.4f}, regret={no_stop_regret:+.4f}")

        result = {
            "dataset": dataset_name,
            "m": actual_m,
            "T_max": T_max,
            "n_params": n_params,
            "beta_sound": round(beta, 4),
            "beta_emp": round(beta_emp, 4),
            "hrs_valid": hrs_valid,
            "L_empirical": round(L_emp, 4),
            # Per-T data
            "train_errors": {str(T): round(train_errors[T], 6) for T in all_T},
            "val_errors": {str(T): round(val_errors[T], 6) for T in all_T},
            "ew_bounds": {str(T): round(ew_bounds_per_T[T], 6) for T in all_T},
            "hrs_bounds": {str(T): round(hrs_bounds_per_T[T], 6) for T in all_T},
            "dds_bounds": {str(T): round(dds_nc_hp_per_T[T], 6) for T in all_T},
            "ew_objectives": {str(T): round(ew_obj[T], 6) for T in all_T},
            "hrs_objectives": {str(T): round(hrs_obj[T], 6) for T in all_T},
            "dds_objectives": {str(T): round(dds_obj[T], 6) for T in all_T},
            # Stopping decisions
            "oracle_T": oracle_T,
            "oracle_val_error": round(oracle_val, 6),
            "ew_stop_T": ew_stop_T,
            "ew_val_error": round(ew_val, 6),
            "ew_regret": round(ew_regret, 6),
            "hrs_stop_T": hrs_stop_T,
            "hrs_val_error": round(hrs_val, 6),
            "hrs_regret": round(hrs_regret, 6),
            "dds_stop_T": dds_stop_T,
            "dds_val_error": round(dds_val, 6),
            "dds_regret": round(dds_regret, 6),
            "no_stop_T": no_stop_T,
            "no_stop_val_error": round(no_stop_val, 6),
            "no_stop_regret": round(no_stop_regret, 6),
        }
        all_results.append(result)

        elapsed = time.time() - job_start
        print(f"    Job time: {elapsed:.1f}s")

    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="Certified Early Stopping Experiment")
    parser.add_argument("--dataset", type=str, default=None,
                        choices=list(CONFIGS.keys()),
                        help="Run only this dataset (default: all)")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    datasets = [args.dataset] if args.dataset else list(CONFIGS.keys())

    combined = {}
    for ds in datasets:
        results = run_stopping_experiment(ds, CONFIGS[ds])
        combined[ds] = results

        # Save per-dataset
        outfile = os.path.join(RESULTS_DIR, f"certified_stopping_{ds}.json")
        with open(outfile, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n  ✓ Saved to {outfile}")

    # Combined summary table
    print(f"\n{'='*80}")
    print("SUMMARY: Certified Early Stopping Results")
    print(f"{'='*80}")
    print(f"{'Dataset':<15} {'m':>5} {'Oracle':>8} {'EW(T*)':>8} {'EW_reg':>8} "
          f"{'HRS(T*)':>8} {'HRS_reg':>8} {'DDS(T*)':>8} {'DDS_reg':>8} {'NoStop':>8}")
    print("-" * 105)

    for ds in datasets:
        for r in combined[ds]:
            print(f"{ds:<15} {r['m']:>5} "
                  f"{r['oracle_T']:>3}({r['oracle_val_error']:.3f}) "
                  f"{r['ew_stop_T']:>3}({r['ew_val_error']:.3f}) {r['ew_regret']:>+7.4f} "
                  f"{r['hrs_stop_T']:>3}({r['hrs_val_error']:.3f}) {r['hrs_regret']:>+7.4f} "
                  f"{r['dds_stop_T']:>3}({r['dds_val_error']:.3f}) {r['dds_regret']:>+7.4f} "
                  f"({r['no_stop_val_error']:.3f})")


if __name__ == "__main__":
    main()
