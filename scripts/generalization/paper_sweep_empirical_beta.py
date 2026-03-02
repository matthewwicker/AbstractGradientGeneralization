"""
Augment existing paper sweep JSONs with empirical beta and empirical HRS bounds.

Approach: For each (dataset, m), run the full T_max trajectory while tracking
per-sample gradient Lipschitz constants. Compute:
    beta_emp = mean(per_sample_max_β) + 3 * std(per_sample_max_β)
Then use this single beta to compute HRS bounds for all T values.

Usage:
    python scripts/generalization/paper_sweep_empirical_beta.py [--dataset DATASET]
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
    compute_beta_empirical,
    compute_hrs_bound,
    compute_hrs_bound_high_prob,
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
# Main augmentation
# ═══════════════════════════════════════════════════════════════════════

def augment_dataset(dataset_name, config, results_dir):
    """Compute empirical beta for each (dataset, m) and augment the JSON."""
    print(f"\n{'='*80}")
    print(f"Dataset: {dataset_name} — Empirical Beta Augmentation")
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
        print(f"    Computing empirical beta (full trajectory, T_max={T_max})...")

        t0 = time.time()
        beta_result = compute_beta_empirical(
            model, X_train, y_train, T_max, lr, gamma,
        )
        t_beta = time.time() - t0

        beta_emp = beta_result['beta_empirical']
        ps_mean = beta_result['per_sample_mean']
        ps_std = beta_result['per_sample_std']
        global_max = beta_result['global_max']

        print(f"    β_emp = {beta_emp:.4f} (mean={ps_mean:.4f}, std={ps_std:.4f}, "
              f"global_max={global_max:.4f}) [{t_beta:.1f}s]")

        # Compute HRS bounds for each T using the single empirical beta
        hrs_emp_valid = (lr <= 2.0 / beta_emp) if beta_emp > 0 else True

        for T in T_values:
            key = (actual_m, T)
            if key not in result_index:
                print(f"    WARNING: ({actual_m}, {T}) not in JSON, skipping")
                continue

            row = result_index[key]

            # HRS with empirical beta
            if beta_emp > 0:
                hrs_emp_raw = compute_hrs_bound(beta_emp, lr, T, actual_m)
                hrs_emp_hp = compute_hrs_bound_high_prob(beta_emp, lr, T, actual_m, DELTA)
            else:
                hrs_emp_raw = 0.0
                hrs_emp_hp = math.sqrt(math.log(1.0 / DELTA) / (2.0 * actual_m))

            # Add new fields
            row["beta_empirical"] = round(beta_emp, 6)
            row["beta_emp_mean"] = round(ps_mean, 6)
            row["beta_emp_std"] = round(ps_std, 6)
            row["beta_emp_global_max"] = round(global_max, 6)
            row["hrs_emp_valid"] = hrs_emp_valid
            if hrs_emp_valid:
                row["hrs_emp_raw"] = round(hrs_emp_raw, 6)
                row["hrs_emp_hp"] = round(hrs_emp_hp, 6)
            else:
                row["hrs_emp_raw"] = "inf"
                row["hrs_emp_hp"] = "inf"

            flag = "" if hrs_emp_valid else " (INVALID)"
            print(f"    T={T:>3}: HRS_emp={hrs_emp_raw:.4f}{flag}  "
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


def main():
    parser = argparse.ArgumentParser()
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
    print(f"Empirical beta augmentation complete! Total time: {elapsed:.0f}s")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
