"""
Augment existing paper sweep JSONs with DDS (Data-Dependent Stability) bounds.

Kuzborskij & Lampert (ICML 2018) provide data-dependent generalization bounds
for SGD that improve on HRS by tracking actual gradient norms and local
smoothness along the training trajectory.

Computes for each (dataset, m, T):
  - DDS convex bound (Theorem 5): 2TαL²/m (sound and empirical L)
  - DDS non-convex bound (Theorem 4): trajectory-tracking with expansivity (sound and empirical)
  - L (Lipschitz): sound (spectral-norm) + empirical (max+3σ)
  - ρ (Hessian-Lipschitz): sound (spectral-norm)
  - High-probability versions via McDiarmid

Usage:
    python scripts/generalization/paper_sweep_dds.py [--dataset DATASET]
"""

import sys
import os
import copy
import json
import math
import time
import logging
import argparse

import torch
import numpy as np

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")

from abstract_gradient_training.generalization import (
    compute_beta_logistic_regression,
    compute_beta_mlp_sound,
    compute_beta_empirical,
    compute_L_logistic_regression,
    compute_L_mlp_sound,
    compute_L_empirical,
    compute_rho_logistic_regression,
    compute_rho_mlp_sound,
    compute_dds_bound_convex,
    compute_dds_bound_nonconvex,
    compute_dds_bound_high_prob,
)

SEED = 42
DELTA = 0.05

# Same configs as paper_sweep.py
SWEEP_CONFIGS = {
    "half_moons": {
        "m_values": [20, 50, 100, 200],
        "T_values": [1, 2, 3, 5, 10, 20, 30, 40, 50],
        "lr": 0.5, "gamma": 1.0, "n_val": 200,
    },
    "mnist": {
        "m_values": [200, 500, 1000, 2000, 5000],
        "T_values": [1, 2, 3, 5, 10, 20, 30, 40, 50],
        "lr": 0.01, "gamma": 0.5, "n_val": 500,
    },
    "dermamnist": {
        "m_values": [500, 1000, 2000],
        "T_values": [1, 2, 3, 5, 10, 20, 30, 40, 50],
        "lr": 0.1, "gamma": 0.5, "n_val": 500,
    },
    "cifar_catdog": {
        "m_values": [500, 1000, 2000],
        "T_values": [1, 2, 3, 5, 10, 20, 30, 40, 50],
        "lr": 0.1, "gamma": 0.5, "n_val": 1000,
    },
}


# ═══════════════════════════════════════════════════════════════════════
# Data loaders (copied from paper_sweep.py for standalone use)
# ═══════════════════════════════════════════════════════════════════════

def load_half_moons(m, n_val):
    from sklearn.datasets import make_moons
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    X_all, y_all = make_moons(n_samples=m + n_val + 500, noise=0.2, random_state=SEED)
    X_all = torch.tensor(X_all, dtype=torch.float64)
    y_all = torch.tensor(y_all, dtype=torch.long)
    return X_all[:m], y_all[:m]


def load_mnist(m, n_val):
    from torchvision import datasets, transforms
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train_ds = datasets.MNIST('/tmp/mnist', train=True, download=True, transform=transforms.ToTensor())
    X_full = train_ds.data.reshape(-1, 784).double() / 255.0
    y_full = (train_ds.targets % 2).long()
    mean, std = X_full.mean(), X_full.std()
    X_full = (X_full - mean) / (std + 1e-8)
    perm = torch.randperm(len(X_full))
    return X_full[perm[:m]], y_full[perm[:m]]


def _extract_resnet_features(images, batch_size=128):
    from torchvision import models
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet.eval()
    backbone = torch.nn.Sequential(*list(resnet.children())[:-1], torch.nn.Flatten())
    features = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            features.append(backbone(images[i:i+batch_size]))
    return torch.cat(features)


def load_dermamnist(m, n_val):
    from torchvision import transforms
    from medmnist import DermaMNIST
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    resnet_tf = transforms.Compose([
        transforms.Resize(224), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    train_ds = DermaMNIST(split='train', download=True, size=64, transform=resnet_tf)

    def filter_binary(ds):
        imgs, labs = [], []
        for i in range(len(ds)):
            img, label = ds[i]
            label = label.item()
            if label in (4, 5):
                imgs.append(img)
                labs.append(0 if label == 4 else 1)
        return torch.stack(imgs), torch.tensor(labs, dtype=torch.long)

    X_tr_imgs, y_tr = filter_binary(train_ds)
    print(f"    DermaMNIST: {len(X_tr_imgs)} samples (pre-filter)")
    print(f"    Extracting ResNet features...")
    X_tr_feat = _extract_resnet_features(X_tr_imgs)
    perm = torch.randperm(len(X_tr_feat))
    X_tr_feat, y_tr = X_tr_feat[perm], y_tr[perm]
    n = min(m, len(X_tr_feat))
    return X_tr_feat[:n].double(), y_tr[:n]


def load_cifar_catdog(m, n_val):
    from torchvision import datasets, transforms
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    resnet_tf = transforms.Compose([
        transforms.Resize(224), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    train_ds = datasets.CIFAR10('/tmp/cifar10', train=True, download=True, transform=resnet_tf)

    def filter_binary(ds):
        imgs, labs = [], []
        for i in range(len(ds)):
            img, label = ds[i]
            if label == 3:
                imgs.append(img); labs.append(0)
            elif label == 5:
                imgs.append(img); labs.append(1)
        return torch.stack(imgs), torch.tensor(labs, dtype=torch.long)

    X_tr_imgs, y_tr = filter_binary(train_ds)
    print(f"    CIFAR cat/dog: {len(X_tr_imgs)} samples")
    print(f"    Extracting ResNet features...")
    X_tr_feat = _extract_resnet_features(X_tr_imgs)
    perm = torch.randperm(len(X_tr_feat))
    X_tr_feat, y_tr = X_tr_feat[perm], y_tr[perm]
    n = min(m, len(X_tr_feat))
    return X_tr_feat[:n].double(), y_tr[:n]


DATA_LOADERS = {
    "half_moons": load_half_moons,
    "mnist": load_mnist,
    "dermamnist": load_dermamnist,
    "cifar_catdog": load_cifar_catdog,
}


def create_model(dataset):
    torch.manual_seed(SEED)
    if dataset == "half_moons":
        return torch.nn.Sequential(torch.nn.Linear(2, 2)).double()
    elif dataset == "mnist":
        return torch.nn.Sequential(
            torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 2),
        ).double()
    else:
        return torch.nn.Sequential(
            torch.nn.Linear(512, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2),
        ).double()


# ═══════════════════════════════════════════════════════════════════════
# Sound constant computation
# ═══════════════════════════════════════════════════════════════════════

def compute_constants_sound(dataset, model, X_train, T_max, lr, gamma):
    """Compute sound L, β, ρ for the dataset/model."""
    if dataset == "half_moons":
        L = compute_L_logistic_regression(X_train)
        beta = compute_beta_logistic_regression(X_train)
        rho = compute_rho_logistic_regression(X_train)
    else:
        L = compute_L_mlp_sound(model, X_train, T_max, lr, gamma)
        beta = compute_beta_mlp_sound(model, X_train, T_max, lr, gamma)
        rho = compute_rho_mlp_sound(model, X_train, T_max, lr, gamma)
    return L, beta, rho


# ═══════════════════════════════════════════════════════════════════════
# Main augmentation
# ═══════════════════════════════════════════════════════════════════════

def augment_dataset(dataset_name, config, results_dir):
    """Compute DDS bounds for each (dataset, m) and augment the JSON.

    Uses a SINGLE trajectory run per (dataset, m) to compute both L_empirical
    and per-step gradient norms, then post-hoc computes non-convex bounds
    for both sound and empirical constants.
    """
    print(f"\n{'='*80}")
    print(f"Dataset: {dataset_name} — DDS Bound Augmentation")
    print(f"{'='*80}")

    lr = config["lr"]
    gamma = config["gamma"]
    n_val = config["n_val"]
    T_values = config["T_values"]
    m_values = config["m_values"]
    T_max = max(T_values)

    # Load existing results
    json_path = os.path.join(results_dir, f"paper_sweep_{dataset_name}.json")
    with open(json_path, 'r') as f:
        existing_results = json.load(f)

    # Index existing results by (m, T)
    result_index = {}
    for row in existing_results:
        key = (row["m"], row["T"])
        result_index[key] = row

    sweep_start = time.time()
    total_jobs = len(m_values)

    for job_idx, m in enumerate(m_values):
        job_start = time.time()
        print(f"\n  [{job_idx+1}/{total_jobs}] m={m}: loading data...")
        X_train, y_train = DATA_LOADERS[dataset_name](m, n_val)
        actual_m = X_train.shape[0]
        model = create_model(dataset_name)
        n_params = sum(p.numel() for p in model.parameters())

        print(f"    m={actual_m}, d={n_params:,}")

        # ── Sound constants (analytical, instant) ────────────────────
        t0 = time.time()
        L_sound, beta_sound, rho_sound = compute_constants_sound(
            dataset_name, model, X_train, T_max, lr, gamma,
        )
        t_sound = time.time() - t0
        print(f"    Sound constants: L={L_sound:.4f}, β={beta_sound:.4f}, "
              f"ρ={rho_sound:.4f} [{t_sound:.1f}s]")

        # ── Empirical β (reuse if already in JSON, else compute) ─────
        first_row = result_index.get((actual_m, T_values[0]), {})
        if 'beta_empirical' in first_row and first_row['beta_empirical'] not in (None, 'inf'):
            beta_emp = float(first_row['beta_empirical'])
            print(f"    Empirical β: {beta_emp:.4f} (reused from JSON)")
        else:
            t0 = time.time()
            beta_emp_result = compute_beta_empirical(
                model, X_train, y_train, T_max, lr, gamma,
            )
            beta_emp = beta_emp_result['beta_empirical']
            t_bemp = time.time() - t0
            print(f"    Empirical β: {beta_emp:.4f} [{t_bemp:.1f}s]")

        # ── SINGLE trajectory: collect L_empirical AND per-step grad norms ──
        t0 = time.time()
        traj = _run_combined_trajectory(model, X_train, y_train, T_max, lr, gamma)
        t_traj = time.time() - t0

        L_emp = traj['L_empirical']
        per_step_grad_norms = traj['per_step_grad_norms']

        print(f"    Combined trajectory [{t_traj:.1f}s]:")
        print(f"      L_emp={L_emp:.4f} (mean={traj['L_per_sample_mean']:.4f}, "
              f"std={traj['L_per_sample_std']:.4f})")
        print(f"      Grad norms: step1={per_step_grad_norms[0]:.4f}, "
              f"stepT={per_step_grad_norms[-1]:.4f}")

        # ── Post-hoc: compute DDS non-convex bounds from trajectory ──
        dds_nc_sound_cps = _compute_nonconvex_from_trajectory(
            per_step_grad_norms, lr, beta_sound, L_sound, actual_m, T_values,
        )
        dds_nc_emp_cps = _compute_nonconvex_from_trajectory(
            per_step_grad_norms, lr, beta_emp, L_emp, actual_m, T_values,
        )

        print(f"    DDS non-convex (sound) at T_max: {dds_nc_sound_cps.get(T_max, 1.0):.6f}")
        print(f"    DDS non-convex (emp)   at T_max: {dds_nc_emp_cps.get(T_max, 1.0):.6f}")

        # ── Populate JSON rows ───────────────────────────────────────
        for T in T_values:
            key = (actual_m, T)
            if key not in result_index:
                print(f"    WARNING: ({actual_m}, {T}) not in JSON, skipping")
                continue

            row = result_index[key]

            # Sound constants
            row["L_sound"] = round(L_sound, 6)
            row["beta_sound"] = round(beta_sound, 6)
            row["rho_sound"] = round(rho_sound, 6)

            # Empirical constants
            row["L_empirical"] = round(L_emp, 6)

            # DDS convex bounds
            dds_cvx_sound = compute_dds_bound_convex(L_sound, lr, T, actual_m)
            dds_cvx_emp = compute_dds_bound_convex(L_emp, lr, T, actual_m)
            row["dds_convex_sound"] = round(dds_cvx_sound, 6)
            row["dds_convex_emp"] = round(dds_cvx_emp, 6)

            # DDS non-convex bounds (from checkpoints)
            dds_nc_s = dds_nc_sound_cps.get(T, 1.0)
            dds_nc_e = dds_nc_emp_cps.get(T, 1.0)
            row["dds_nonconvex_sound"] = round(dds_nc_s, 6)
            row["dds_nonconvex_emp"] = round(dds_nc_e, 6)

            # High-probability versions
            row["dds_convex_sound_hp"] = round(
                compute_dds_bound_high_prob(dds_cvx_sound, actual_m, DELTA), 6)
            row["dds_convex_emp_hp"] = round(
                compute_dds_bound_high_prob(dds_cvx_emp, actual_m, DELTA), 6)
            row["dds_nonconvex_sound_hp"] = round(
                compute_dds_bound_high_prob(dds_nc_s, actual_m, DELTA), 6)
            row["dds_nonconvex_emp_hp"] = round(
                compute_dds_bound_high_prob(dds_nc_e, actual_m, DELTA), 6)

            # Mean gradient norms at this T (for diagnostics)
            if T <= len(per_step_grad_norms):
                row["dds_mean_grad_norm_at_T"] = round(per_step_grad_norms[T-1], 8)

            print(f"    T={T:>3}: DDS_cvx_s={dds_cvx_sound:.4f}  "
                  f"DDS_nc_s={dds_nc_s:.4f}  DDS_nc_e={dds_nc_e:.4f}  "
                  f"vs EW={row.get('ew_bound', '?')}")

        # Save after each m
        with open(json_path, 'w') as f:
            json.dump(existing_results, f, indent=2)

        job_elapsed = time.time() - job_start
        sweep_elapsed = time.time() - sweep_start
        jobs_done = job_idx + 1
        avg_per_job = sweep_elapsed / jobs_done
        eta = avg_per_job * (total_jobs - jobs_done)
        print(f"    Job time: {job_elapsed:.1f}s | "
              f"Progress: {jobs_done}/{total_jobs} | "
              f"ETA: {eta:.0f}s")

    print(f"\n  ✓ Saved augmented results to {json_path}")
    return existing_results


def _run_combined_trajectory(model, X_train, y_train, n_steps, lr, gamma):
    """Run ONE trajectory, collecting both L_empirical AND per-step grad norms."""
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
        'L_per_sample_mean': ps_mean,
        'L_per_sample_std': ps_std,
        'L_global_max': per_sample_max_norm.max().item(),
        'per_step_grad_norms': per_step_grad_norms,
    }


def _compute_nonconvex_from_trajectory(per_step_grad_norms, lr, beta, L, m, T_values):
    """Post-hoc compute DDS non-convex bound from pre-collected trajectory data."""
    expansivity = 1.0 + lr * beta
    log_exp = math.log(expansivity) if expansivity > 1.0 else 0.0

    checkpoints = {}
    for T in T_values:
        if T > len(per_step_grad_norms):
            continue
        max_exponent = (T - 1) * log_exp
        if max_exponent > 700:
            checkpoints[T] = 1.0
            continue

        bound_sum = 0.0
        for t_idx in range(T):
            try:
                exp_factor = expansivity ** (T - 1 - t_idx)
            except OverflowError:
                bound_sum = float('inf')
                break
            bound_sum += lr * per_step_grad_norms[t_idx] * exp_factor

        checkpoints[T] = min(2.0 * L * bound_sum / m, 1.0)

    return checkpoints


def main():
    parser = argparse.ArgumentParser(
        description="Augment paper sweep JSONs with DDS bounds")
    parser.add_argument("--dataset", type=str, default=None,
                        choices=list(SWEEP_CONFIGS.keys()),
                        help="Run only this dataset (default: all)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    agt_logger = logging.getLogger("abstract_gradient_training")
    agt_logger.setLevel(logging.ERROR)

    results_dir = "/data/mwicker/AbstractGradientGeneralization/results"

    datasets_to_run = [args.dataset] if args.dataset else list(SWEEP_CONFIGS.keys())
    global_start = time.time()

    for ds_name in datasets_to_run:
        config = SWEEP_CONFIGS[ds_name]
        augment_dataset(ds_name, config, results_dir)

    elapsed = time.time() - global_start
    print(f"\n{'='*80}")
    print(f"DDS augmentation complete! Total time: {elapsed:.0f}s")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
