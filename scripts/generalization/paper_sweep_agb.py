"""
Paper Experiment Sweep: Epoch-Level AGB vs Batch-Level AGB.

Fair comparison: both methods use the SAME mini-batch configuration.
  - Batch-level: compounds adversarial offset at every batch step (E*B total)
  - Epoch-level: compounds adversarial offset once per epoch (E total)

Also includes EW full-batch bounds as the baseline/upper bound on tightness.

Usage:
    python scripts/generalization/paper_sweep_agb.py --dataset DATASET [--n_batches N]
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
    compute_agb_epoch_bounds,
    compute_hrs_bound,
    compute_hrs_bound_high_prob,
    compute_beta_logistic_regression,
    compute_beta_mlp_sound,
    _compute_per_sample_clamped_grads_stacked,
)

SEED = 42
DELTA = 0.05
TOP_K = 5
DEVICE = torch.device('cpu')  # set in main()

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
# Data loaders (same as paper_sweep.py)
# ═══════════════════════════════════════════════════════════════════════

def load_half_moons(m, n_val):
    from sklearn.datasets import make_moons
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    X_all, y_all = make_moons(n_samples=m + n_val + 500, noise=0.2, random_state=SEED)
    X_all = torch.tensor(X_all, dtype=torch.float32)
    y_all = torch.tensor(y_all, dtype=torch.long)
    return X_all[:m], y_all[:m], X_all[m:m+n_val], y_all[m:m+n_val]


def load_mnist(m, n_val):
    from torchvision import datasets, transforms
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train_ds = datasets.MNIST('/tmp/mnist', train=True, download=True, transform=transforms.ToTensor())
    test_ds = datasets.MNIST('/tmp/mnist', train=False, download=True, transform=transforms.ToTensor())
    X_full = train_ds.data.reshape(-1, 784).float() / 255.0
    y_full = (train_ds.targets % 2).long()
    X_test = test_ds.data.reshape(-1, 784).float() / 255.0
    y_test = (test_ds.targets % 2).long()
    mean, std = X_full.mean(), X_full.std()
    X_full = (X_full - mean) / (std + 1e-8)
    X_test = (X_test - mean) / (std + 1e-8)
    perm = torch.randperm(len(X_full))
    perm_t = torch.randperm(len(X_test))[:n_val]
    return X_full[perm[:m]], y_full[perm[:m]], X_test[perm_t], y_test[perm_t]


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
    torch.manual_seed(SEED); np.random.seed(SEED)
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
                imgs.append(img); labs.append(0 if label == 4 else 1)
        return torch.stack(imgs), torch.tensor(labs, dtype=torch.long)

    X_tr, y_tr = filter_binary(train_ds)
    X_te, y_te = filter_binary(test_ds)
    print(f"    DermaMNIST: train={len(X_tr)}, test={len(X_te)}")
    print(f"    Extracting ResNet features...")
    X_tr = _extract_resnet_features(X_tr); X_te = _extract_resnet_features(X_te)
    perm = torch.randperm(len(X_tr))
    X_tr, y_tr = X_tr[perm], y_tr[perm]
    n = min(m, len(X_tr))
    X_val = torch.cat([X_tr[n:].float(), X_te.float()])
    y_val = torch.cat([y_tr[n:], y_te])
    if len(X_val) > n_val:
        pv = torch.randperm(len(X_val))[:n_val]
        X_val, y_val = X_val[pv], y_val[pv]
    return X_tr[:n].float(), y_tr[:n], X_val, y_val


def load_cifar_catdog(m, n_val):
    from torchvision import datasets, transforms
    torch.manual_seed(SEED); np.random.seed(SEED)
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
            if label == 3: imgs.append(img); labs.append(0)
            elif label == 5: imgs.append(img); labs.append(1)
        return torch.stack(imgs), torch.tensor(labs, dtype=torch.long)

    X_tr, y_tr = filter_binary(train_ds)
    X_te, y_te = filter_binary(test_ds)
    print(f"    CIFAR cat/dog: train={len(X_tr)}, test={len(X_te)}")
    print(f"    Extracting ResNet features...")
    X_tr = _extract_resnet_features(X_tr); X_te = _extract_resnet_features(X_te)
    perm = torch.randperm(len(X_tr))
    X_tr, y_tr = X_tr[perm], y_tr[perm]
    n = min(m, len(X_tr))
    X_val = torch.cat([X_tr[n:].float(), X_te.float()])
    y_val = torch.cat([y_tr[n:], y_te])
    if len(X_val) > n_val:
        pv = torch.randperm(len(X_val))[:n_val]
        X_val, y_val = X_val[pv], y_val[pv]
    return X_tr[:n].float(), y_tr[:n], X_val, y_val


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
        return torch.nn.Sequential(torch.nn.Linear(2, 2)).float()
    elif dataset == "mnist":
        return torch.nn.Sequential(
            torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 2),
        ).float()
    else:
        return torch.nn.Sequential(
            torch.nn.Linear(512, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2),
        ).float()


def compute_beta(dataset, model, X_train, T_max, lr, gamma):
    if dataset == "half_moons":
        return compute_beta_logistic_regression(X_train)
    else:
        return compute_beta_mlp_sound(model, X_train, T_max, lr, gamma)


# ═══════════════════════════════════════════════════════════════════════
# Batch-level mini-batch bounds (baseline for fair comparison)
# ═══════════════════════════════════════════════════════════════════════

def compute_batch_level_bounds(
    init_model, X_train, y_train, n_epochs, learning_rate, clip_gamma,
    n_batches=1, checkpoint_epochs=None,
):
    """
    Batch-level AGB: compounds adversarial offset at every mini-batch step.
    Uses vmap for GPU-accelerated per-sample gradient computation.
    """
    m = X_train.shape[0]
    model = copy.deepcopy(init_model)
    params = list(model.parameters())
    batch_size = m // n_batches

    offset_l = [torch.zeros_like(p) for p in params]
    offset_u = [torch.zeros_like(p) for p in params]

    checkpoint_set = set(checkpoint_epochs) if checkpoint_epochs is not None else set()
    checkpoints = {}

    for epoch in range(n_epochs):
        for b in range(n_batches):
            start = b * batch_size
            end = min(start + batch_size, m)
            X_b, y_b = X_train[start:end], y_train[start:end]
            b_size = end - start

            grad_stacks = _compute_per_sample_clamped_grads_stacked(model, X_b, y_b, clip_gamma)
            total_g = [gs.sum(dim=0) for gs in grad_stacks]
            nom_d = [g / b_size for g in total_g]

            for j in range(len(params)):
                sorted_gs, _ = grad_stacks[j].sort(dim=0, descending=True)
                cs = total_g[j] - sorted_gs[0]
                d_u = (cs + clip_gamma) / b_size
                d_l = (cs - clip_gamma) / b_size
                # Compound at EVERY batch step
                offset_l[j] = (offset_l[j] - learning_rate * (d_u - nom_d[j])).detach()
                offset_u[j] = (offset_u[j] - learning_rate * (d_l - nom_d[j])).detach()

            # Save nom_d for parameter update, then free GPU memory
            nom_d_detached = [d.detach().clone() for d in nom_d]
            del grad_stacks, total_g, nom_d
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with torch.no_grad():
                for j, p in enumerate(params):
                    p.data -= learning_rate * nom_d_detached[j]
            del nom_d_detached

        epoch_idx = epoch + 1
        if epoch_idx in checkpoint_set:
            current_params = [p.data.clone() for p in params]
            checkpoints[epoch_idx] = (
                [current_params[j] + offset_l[j].clone() for j in range(len(params))],
                [p.clone() for p in current_params],
                [current_params[j] + offset_u[j].clone() for j in range(len(params))],
            )

    if checkpoint_epochs is not None:
        return checkpoints

    param_n = [p.data.clone() for p in params]
    return (
        [param_n[j] + offset_l[j] for j in range(len(params))],
        param_n,
        [param_n[j] + offset_u[j] for j in range(len(params))],
    )


# ═══════════════════════════════════════════════════════════════════════
# Nominal training with checkpoints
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

def run_sweep_for_dataset(dataset_name, config, results_dir, n_batches):
    print(f"\n{'='*80}")
    print(f"Dataset: {dataset_name} (n_batches={n_batches})")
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

        beta = compute_beta(dataset_name, model, X_train, T_max, lr, gamma)

        # Move to GPU
        model = model.to(DEVICE)
        X_train, y_train = X_train.to(DEVICE), y_train.to(DEVICE)
        X_val, y_val = X_val.to(DEVICE), y_val.to(DEVICE)

        # Choose n_batches: ensure it divides m evenly
        eff_nb = min(n_batches, actual_m)
        while actual_m % eff_nb != 0 and eff_nb > 1:
            eff_nb -= 1
        bs = actual_m // eff_nb

        print(f"    m={actual_m}, n_val={actual_nval}, d={n_params:,}, "
              f"beta={beta:.2f}, n_batches={eff_nb}, batch_size={bs}")

        # ── 1. EW full-batch bounds (existing baseline) ──
        t0 = time.time()
        ew_checkpoints = compute_ranked_bounds_elementwise(
            copy.deepcopy(model), X_train, y_train, T_max, lr, gamma,
            top_k=TOP_K, checkpoint_steps=T_values,
        )
        # Move to CPU immediately to free GPU memory
        for T_key in ew_checkpoints:
            ew_checkpoints[T_key] = [
                ([p.cpu() for p in pl], [p.cpu() for p in pn], [p.cpu() for p in pu])
                for pl, pn, pu in ew_checkpoints[T_key]
            ]
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t_ew = time.time() - t0
        print(f"    [1/3] EW full-batch bounds: {t_ew:.1f}s")

        # ── 2. AGB epoch-level bounds (mini-batch, epoch compounding) ──
        t0 = time.time()
        agb_epoch_cps = compute_agb_epoch_bounds(
            copy.deepcopy(model), X_train, y_train, T_max, lr, gamma,
            n_batches=eff_nb, checkpoint_epochs=T_values,
        )
        for T_key in agb_epoch_cps:
            pl, pn, pu = agb_epoch_cps[T_key]
            agb_epoch_cps[T_key] = ([p.cpu() for p in pl], [p.cpu() for p in pn], [p.cpu() for p in pu])
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t_agb = time.time() - t0
        print(f"    [2/3] AGB epoch-level bounds: {t_agb:.1f}s")

        # ── 3. Batch-level bounds (mini-batch, batch compounding) ──
        t0 = time.time()
        batch_cps = compute_batch_level_bounds(
            copy.deepcopy(model), X_train, y_train, T_max, lr, gamma,
            n_batches=eff_nb, checkpoint_epochs=T_values,
        )
        for T_key in batch_cps:
            pl, pn, pu = batch_cps[T_key]
            batch_cps[T_key] = ([p.cpu() for p in pl], [p.cpu() for p in pn], [p.cpu() for p in pu])
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t_batch = time.time() - t0
        print(f"    [3/3] Batch-level bounds: {t_batch:.1f}s")

        # ── Train nominal model ──
        t0 = time.time()
        model_checkpoints = train_with_checkpoints(model, X_train, y_train, T_max, lr, gamma, T_values)
        t_train = time.time() - t0
        print(f"    Nominal training: {t_train:.1f}s")

        # ── Evaluate at each checkpoint ──
        m_results = []
        model_cpu = copy.deepcopy(model).cpu()
        X_val_cpu, y_val_cpu = X_val.cpu(), y_val.cpu()

        for T in T_values:
            nom = model_checkpoints[T]
            ew_bounds_list = ew_checkpoints[T]   # already on CPU
            agb_bounds = agb_epoch_cps[T]         # already on CPU
            batch_bounds = batch_cps[T]           # already on CPU

            with torch.no_grad():
                train_acc = (nom(X_train).argmax(1) == y_train).float().mean().item()
                val_acc = (nom(X_val).argmax(1) == y_val).float().mean().item()
            gen_gap = (1 - val_acc) - (1 - train_acc)

            # Certificates for each method (all bounds already on CPU)
            ew_cert = compute_ranked_certificate(
                ew_bounds_list, IntervalBoundedModel, model_cpu,
                [(X_val_cpu, y_val_cpu)], actual_m, DELTA, top_k=TOP_K,
            )
            agb_cert = compute_ranked_certificate(
                [agb_bounds], IntervalBoundedModel, model_cpu,
                [(X_val_cpu, y_val_cpu)], actual_m, DELTA, top_k=1,
            )
            batch_cert = compute_ranked_certificate(
                [batch_bounds], IntervalBoundedModel, model_cpu,
                [(X_val_cpu, y_val_cpu)], actual_m, DELTA, top_k=1,
            )

            # Interval widths
            def avg_width(bounds):
                pl, _, pu = bounds
                widths = [(u - l).abs().mean().item() for l, u in zip(pl, pu)]
                return sum(widths) / len(widths)

            ew_w = avg_width(ew_bounds_list[0])
            agb_w = avg_width(agb_bounds)
            batch_w = avg_width(batch_bounds)

            # Ratios
            epoch_vs_batch_ratio = batch_w / agb_w if agb_w > 0 else float('inf')

            # HRS
            hrs_raw = min(2.0 * T * lr * beta / actual_m, 1.0)
            hrs_valid = (lr <= 2.0 / beta)

            row = {
                "dataset": dataset_name,
                "m": actual_m, "T": T, "n_val": actual_nval,
                "n_params": n_params, "n_batches": eff_nb, "batch_size": bs,
                "train_acc": round(train_acc, 4),
                "val_acc": round(val_acc, 4),
                "gen_gap": round(gen_gap, 4),
                # EW full-batch (baseline)
                "ew_bound": round(ew_cert['gen_gap_bound_ranked'], 6),
                "ew_width": round(ew_w, 10),
                # AGB epoch-level (mini-batch)
                "agb_epoch_bound": round(agb_cert['gen_gap_bound_ranked'], 6),
                "agb_epoch_width": round(agb_w, 10),
                # Batch-level (mini-batch, naive)
                "batch_level_bound": round(batch_cert['gen_gap_bound_ranked'], 6),
                "batch_level_width": round(batch_w, 10),
                # Comparison
                "epoch_vs_batch_width_ratio": round(epoch_vs_batch_ratio, 4),
                # HRS
                "hrs_raw": round(hrs_raw, 6),
                "hrs_valid": hrs_valid,
                "beta": round(beta, 2),
                "lr": lr, "gamma": gamma,
            }
            m_results.append(row)

            print(f"    T={T:>3}: "
                  f"EW={ew_cert['gen_gap_bound_ranked']:.4f} "
                  f"Epoch={agb_cert['gen_gap_bound_ranked']:.4f} "
                  f"Batch={batch_cert['gen_gap_bound_ranked']:.4f} "
                  f"(epoch/batch width ratio: {epoch_vs_batch_ratio:.2f}x)")

        all_results.extend(m_results)

        outfile = os.path.join(results_dir, f"paper_sweep_agb_{dataset_name}.json")
        with open(outfile, 'w') as f:
            json.dump(all_results, f, indent=2)

        job_elapsed = time.time() - job_start
        sweep_elapsed = time.time() - sweep_start
        jobs_done = job_idx + 1
        avg_per_job = sweep_elapsed / jobs_done
        eta = avg_per_job * (total_jobs - jobs_done)
        print(f"    Job: {job_elapsed:.1f}s | {jobs_done}/{total_jobs} | "
              f"ETA: {eta:.0f}s")

        # Free GPU memory between jobs
        import gc
        del ew_checkpoints, agb_epoch_cps, batch_cps, model_checkpoints
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_results


def main():
    global DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=None,
                        choices=list(SWEEP_CONFIGS.keys()),
                        help="Run only this dataset (default: all)")
    parser.add_argument("--n_batches", type=int, default=10,
                        help="Number of batches per epoch (default: 10)")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU device index (default: 0)")
    args = parser.parse_args()

    DEVICE = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {DEVICE}")

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("abstract_gradient_training").setLevel(logging.ERROR)

    results_dir = "/data/mwicker/AbstractGradientGeneralization/results"
    os.makedirs(results_dir, exist_ok=True)

    datasets_to_run = [args.dataset] if args.dataset else list(SWEEP_CONFIGS.keys())
    global_start = time.time()

    for ds_name in datasets_to_run:
        run_sweep_for_dataset(ds_name, SWEEP_CONFIGS[ds_name], results_dir, args.n_batches)
        print(f"\n  {ds_name} done in {time.time()-global_start:.0f}s")

    print(f"\n{'='*80}")
    print(f"Complete in {time.time()-global_start:.0f}s")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
