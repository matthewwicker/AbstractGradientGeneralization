"""
Paper Experiment Sweep: EW AGT certificates vs HRS bounds.

Unified runner across 4 datasets:
  1. Half-moons (logistic regression, 6 params)
  2. MNIST even/odd (784→128→2 MLP, 101K params)
  3. DermaMNIST melanoma vs nevi (ResNet→512→64→2, 33K trainable)
  4. CIFAR-10 cat vs dog (ResNet→512→64→2, 33K trainable)

Key optimization: single long run per (dataset, m) with checkpoints at
each T value. Saves results as JSON for separate plotting.

Usage:
    python scripts/generalization/paper_sweep.py [--dataset DATASET]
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

from abstract_gradient_training.bounded_models import IntervalBoundedModel
from abstract_gradient_training.generalization import (
    compute_ranked_bounds_elementwise,
    compute_ranked_certificate,
    compute_hrs_bound,
    compute_hrs_bound_high_prob,
    compute_beta_logistic_regression,
    compute_beta_mlp_sound,
)

SEED = 42
DELTA = 0.05
TOP_K = 5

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
# Data loaders
# ═══════════════════════════════════════════════════════════════════════

def load_half_moons(m, n_val):
    from sklearn.datasets import make_moons
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    X_all, y_all = make_moons(n_samples=m + n_val + 500, noise=0.2, random_state=SEED)
    X_all = torch.tensor(X_all, dtype=torch.float64)
    y_all = torch.tensor(y_all, dtype=torch.long)
    X_train, y_train = X_all[:m], y_all[:m]
    X_val, y_val = X_all[m:m+n_val], y_all[m:m+n_val]
    return X_train, y_train, X_val, y_val


def load_mnist(m, n_val):
    from torchvision import datasets, transforms
    torch.manual_seed(SEED)
    np.random.seed(SEED)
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
    X_train = X_full[perm[:m]]
    y_train = y_full[perm[:m]]
    # validation from test set
    perm_t = torch.randperm(len(X_test))[:n_val]
    X_val = X_test[perm_t]
    y_val = y_test[perm_t]
    return X_train, y_train, X_val, y_val


def _extract_resnet_features(images, batch_size=128):
    """Extract ResNet-18 features from image tensor."""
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
    test_ds = DermaMNIST(split='test', download=True, size=64, transform=resnet_tf)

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
    X_te_imgs, y_te = filter_binary(test_ds)
    print(f"    DermaMNIST: train={len(X_tr_imgs)}, test={len(X_te_imgs)}")
    print(f"    Extracting ResNet features...")
    X_tr_feat = _extract_resnet_features(X_tr_imgs)
    X_te_feat = _extract_resnet_features(X_te_imgs)
    perm = torch.randperm(len(X_tr_feat))
    X_tr_feat, y_tr = X_tr_feat[perm], y_tr[perm]
    n = min(m, len(X_tr_feat))
    X_train = X_tr_feat[:n].double()
    y_train = y_tr[:n]
    X_val_parts = [X_tr_feat[n:].double(), X_te_feat.double()]
    y_val_parts = [y_tr[n:], y_te]
    X_val = torch.cat(X_val_parts)
    y_val = torch.cat(y_val_parts)
    if len(X_val) > n_val:
        pv = torch.randperm(len(X_val))[:n_val]
        X_val, y_val = X_val[pv], y_val[pv]
    return X_train, y_train, X_val, y_val


def load_cifar_catdog(m, n_val):
    from torchvision import datasets, transforms
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    resnet_tf = transforms.Compose([
        transforms.Resize(224), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    train_ds = datasets.CIFAR10('/tmp/cifar10', train=True, download=True, transform=resnet_tf)
    test_ds = datasets.CIFAR10('/tmp/cifar10', train=False, download=True, transform=resnet_tf)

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
    X_te_imgs, y_te = filter_binary(test_ds)
    print(f"    CIFAR cat/dog: train={len(X_tr_imgs)}, test={len(X_te_imgs)}")
    print(f"    Extracting ResNet features...")
    X_tr_feat = _extract_resnet_features(X_tr_imgs)
    X_te_feat = _extract_resnet_features(X_te_imgs)
    perm = torch.randperm(len(X_tr_feat))
    X_tr_feat, y_tr = X_tr_feat[perm], y_tr[perm]
    n = min(m, len(X_tr_feat))
    X_train = X_tr_feat[:n].double()
    y_train = y_tr[:n]
    X_val = torch.cat([X_tr_feat[n:].double(), X_te_feat.double()])
    y_val = torch.cat([y_tr[n:], y_te])
    if len(X_val) > n_val:
        pv = torch.randperm(len(X_val))[:n_val]
        X_val, y_val = X_val[pv], y_val[pv]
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
    torch.manual_seed(SEED)
    if dataset == "half_moons":
        return torch.nn.Sequential(torch.nn.Linear(2, 2)).double()
    elif dataset == "mnist":
        return torch.nn.Sequential(
            torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 2),
        ).double()
    else:  # dermamnist, cifar_catdog (on ResNet features)
        return torch.nn.Sequential(
            torch.nn.Linear(512, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2),
        ).double()


def compute_beta(dataset, model, X_train, T_max, lr, gamma):
    """Compute sound beta for the dataset/model."""
    if dataset == "half_moons":
        return compute_beta_logistic_regression(X_train)
    else:
        return compute_beta_mlp_sound(model, X_train, T_max, lr, gamma)


# ═══════════════════════════════════════════════════════════════════════
# Clamped training with checkpoints
# ═══════════════════════════════════════════════════════════════════════

def _clamped_sgd_step(model, X, y, lr, gamma):
    n = X.shape[0]
    params = list(model.parameters())
    logits = model(X)
    losses = torch.nn.functional.cross_entropy(logits, y, reduction='none')
    avg_grads = [torch.zeros_like(p) for p in params]
    for i in range(n):
        model.zero_grad()
        losses[i].backward(retain_graph=(i < n - 1))
        for j, p in enumerate(params):
            avg_grads[j] += p.grad.data.clamp(-gamma, gamma)
    with torch.no_grad():
        for j, p in enumerate(params):
            p.data -= lr * avg_grads[j] / n


def train_with_checkpoints(init_model, X_train, y_train, T_max, lr, gamma, checkpoint_steps):
    """Train and return model snapshots at each checkpoint step."""
    model = copy.deepcopy(init_model)
    checkpoints = {}
    cp_set = set(checkpoint_steps)
    for t in range(1, T_max + 1):
        _clamped_sgd_step(model, X_train, y_train, lr, gamma)
        if t in cp_set:
            checkpoints[t] = copy.deepcopy(model)
    return checkpoints


# ═══════════════════════════════════════════════════════════════════════
# Main sweep
# ═══════════════════════════════════════════════════════════════════════

def run_sweep_for_dataset(dataset_name, config, results_dir):
    print(f"\n{'='*80}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*80}")

    lr = config["lr"]
    gamma = config["gamma"]
    n_val = config["n_val"]
    T_values = config["T_values"]
    m_values = config["m_values"]
    T_max = max(T_values)
    hoeffding = math.sqrt(math.log(1.0 / DELTA) / (2.0 * n_val))

    all_results = []
    total_jobs = len(m_values)
    sweep_start = time.time()

    for job_idx, m in enumerate(m_values):
        job_start = time.time()
        print(f"\n  [{job_idx+1}/{total_jobs}] m={m}: loading data...")
        X_train, y_train, X_val, y_val = DATA_LOADERS[dataset_name](m, n_val)
        actual_m = X_train.shape[0]
        actual_nval = X_val.shape[0]
        model = create_model(dataset_name)
        n_params = sum(p.numel() for p in model.parameters())

        # Sound beta (computed at T_max — upper bounds beta for all T <= T_max)
        beta = compute_beta(dataset_name, model, X_train, T_max, lr, gamma)

        print(f"    m={actual_m}, n_val={actual_nval}, d={n_params:,}, beta={beta:.2f}")

        # Train nominal model with checkpoints
        t0 = time.time()
        model_checkpoints = train_with_checkpoints(model, X_train, y_train, T_max, lr, gamma, T_values)
        t_train = time.time() - t0
        print(f"    Nominal training (T_max={T_max}): {t_train:.1f}s")

        # EW bounds with checkpoints (single long run!)
        t0 = time.time()
        ew_checkpoints = compute_ranked_bounds_elementwise(
            model, X_train, y_train, T_max, lr, gamma,
            top_k=TOP_K, checkpoint_steps=T_values,
        )
        t_bounds = time.time() - t0
        print(f"    EW bounds (all T, single run): {t_bounds:.1f}s")

        # Evaluate certificates at each checkpoint
        m_results = []
        for T in T_values:
            nom = model_checkpoints[T]
            ew_bounds = ew_checkpoints[T]

            with torch.no_grad():
                train_acc = (nom(X_train).argmax(1) == y_train).float().mean().item()
                val_acc = (nom(X_val).argmax(1) == y_val).float().mean().item()
            gen_gap = (1 - val_acc) - (1 - train_acc)

            cert = compute_ranked_certificate(
                ew_bounds, IntervalBoundedModel, model,
                [(X_val, y_val)], actual_m, DELTA, top_k=TOP_K,
            )

            # HRS bounds (empirical: formula always, sound: only when valid)
            hrs_empirical = min(2.0 * T * lr * beta / actual_m, 1.0)
            hrs_valid = (lr <= 2.0 / beta)
            hrs_sound = hrs_empirical if hrs_valid else float('inf')
            hrs_hp_empirical = min(hrs_empirical + math.sqrt(math.log(1.0/DELTA) / (2.0*actual_m)), 1.0)
            hrs_hp_sound = hrs_hp_empirical if hrs_valid else float('inf')

            # Interval width
            param_l, _, param_u = ew_bounds[0]
            widths = [(pu - pl).abs().mean().item() for pl, pu in zip(param_l, param_u)]
            avg_width = sum(widths) / len(widths)

            row = {
                "dataset": dataset_name,
                "m": actual_m, "T": T, "n_val": actual_nval,
                "n_params": n_params,
                "train_acc": round(train_acc, 4),
                "val_acc": round(val_acc, 4),
                "gen_gap": round(gen_gap, 4),
                "ew_eps1": round(cert['epsilon_1_mean'], 6),
                "ew_eps_avg": round(cert['epsilon_avg_mean'], 6),
                "ew_bound": round(cert['gen_gap_bound_ranked'], 6),
                "hrs_empirical": round(hrs_empirical, 6),
                "hrs_hp_empirical": round(hrs_hp_empirical, 6),
                "hrs_sound": hrs_sound if hrs_sound != float('inf') else "inf",
                "hrs_hp_sound": hrs_hp_sound if hrs_hp_sound != float('inf') else "inf",
                "hrs_valid": hrs_valid,
                "beta": round(beta, 2),
                "hoeffding": round(hoeffding, 6),
                "interval_width_rank1": round(avg_width, 10),
                "lr": lr, "gamma": gamma, "top_k": TOP_K,
            }
            m_results.append(row)

            flag = "" if hrs_valid else " (HRS INVALID)"
            print(f"    T={T:>3}: acc={train_acc:.3f}/{val_acc:.3f} "
                  f"gap={gen_gap:+.3f} EW={cert['gen_gap_bound_ranked']:.4f} "
                  f"HRS_emp={hrs_empirical:.4f}{flag}")

        all_results.extend(m_results)

        # Serialize after each (dataset, m) run
        outfile = os.path.join(results_dir, f"paper_sweep_{dataset_name}.json")
        with open(outfile, 'w') as f:
            json.dump(all_results, f, indent=2)

        job_elapsed = time.time() - job_start
        sweep_elapsed = time.time() - sweep_start
        jobs_done = job_idx + 1
        avg_per_job = sweep_elapsed / jobs_done
        eta = avg_per_job * (total_jobs - jobs_done)
        print(f"    Job time: {job_elapsed:.1f}s | "
              f"Progress: {jobs_done}/{total_jobs} | "
              f"ETA for {dataset_name}: {eta:.0f}s")
        print(f"    Saved {len(all_results)} rows to {outfile}")

    return all_results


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
    os.makedirs(results_dir, exist_ok=True)

    datasets_to_run = [args.dataset] if args.dataset else list(SWEEP_CONFIGS.keys())
    all_results = []
    global_start = time.time()

    for ds_idx, ds_name in enumerate(datasets_to_run):
        config = SWEEP_CONFIGS[ds_name]
        results = run_sweep_for_dataset(ds_name, config, results_dir)
        all_results.extend(results)

        # Save combined results after each dataset
        if len(datasets_to_run) > 1:
            outfile = os.path.join(results_dir, "paper_sweep_results.json")
            with open(outfile, 'w') as f:
                json.dump(all_results, f, indent=2)

        elapsed = time.time() - global_start
        ds_done = ds_idx + 1
        ds_remaining = len(datasets_to_run) - ds_done
        print(f"\n  Dataset {ds_name} complete. "
              f"Total elapsed: {elapsed:.0f}s. "
              f"Datasets remaining: {ds_remaining}")

    print(f"\n{'='*80}")
    print(f"Sweep complete! {len(all_results)} total rows in {time.time()-global_start:.0f}s")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
