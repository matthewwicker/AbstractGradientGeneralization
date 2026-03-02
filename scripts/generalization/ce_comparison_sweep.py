#!/usr/bin/env python3
"""
Combined sweep: AGB vs HRS vs DDS with CE loss on y-axis.

Computes AGB bounds, evaluates worst-case CE stability using interval logits,
and includes HRS/DDS baselines. All methods bound the cross-entropy gen gap.
"""

import os
import sys
import json
import time
import copy
import gc
import math
import numpy as np
import torch
import torch.nn.functional as F
import argparse

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")
sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization/scripts/generalization")

from abstract_gradient_training.bounded_models import IntervalBoundedModel
from abstract_gradient_training.generalization import (
    compute_agb_epoch_bounds,
    compute_hrs_bound,
    compute_beta_logistic_regression,
    compute_beta_mlp_sound,
)
from paper_sweep_agb import compute_batch_level_bounds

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
# CE-based stability evaluation
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_ce_stability(bounded_model, X, y):
    """
    Compute worst-case CE stability using interval logits.

    For each validation point z = (x, y):
      worst_CE = -log(exp(logit_l[y]) / (exp(logit_l[y]) + sum_{c≠y} exp(logit_u[c])))
      nominal_CE = CE(logit_n, y)
      stability = worst_CE - nominal_CE

    Returns mean and per-point stability.
    """
    X = X.to(bounded_model.device).type(bounded_model.dtype)
    y = y.to(bounded_model.device).long()

    logit_n = bounded_model.forward(X)
    logit_l, logit_u = bounded_model.bound_forward(X, X)

    n = X.shape[0]
    n_classes = logit_n.shape[1]

    # Nominal CE
    ce_nominal = F.cross_entropy(logit_n, y, reduction='none')  # [n]

    # Worst-case CE: use logit_l[y] for true class, logit_u[c] for others
    # This maximizes CE = -log P(y) by minimizing P(y)
    worst_logits = logit_u.clone()  # start with upper bounds for all
    worst_logits[torch.arange(n), y] = logit_l[torch.arange(n), y]  # lower bound for true class
    ce_worst = F.cross_entropy(worst_logits, y, reduction='none')  # [n]

    # Stability = worst CE - nominal CE (how much could CE increase)
    stability = (ce_worst - ce_nominal).clamp(min=0)  # [n]

    return stability.mean().item(), stability


@torch.no_grad()
def compute_ce_gen_gap(model, X_train, y_train, X_val, y_val):
    """True CE generalization gap: train_CE - val_CE."""
    ce_train = F.cross_entropy(model(X_train), y_train).item()
    ce_val = F.cross_entropy(model(X_val), y_val).item()
    return ce_val - ce_train, ce_train, ce_val


# ═══════════════════════════════════════════════════════════════════════
# Data loaders (same as paper_sweep_agb.py)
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
    train_ds = datasets.MNIST('/tmp/mnist', train=True, download=True,
                               transform=transforms.ToTensor())
    test_ds = datasets.MNIST('/tmp/mnist', train=False, download=True,
                              transform=transforms.ToTensor())
    X_full = train_ds.data.reshape(-1, 784).float() / 255.0
    y_full = (train_ds.targets % 2).long()
    X_test = test_ds.data.reshape(-1, 784).float() / 255.0
    y_test = (test_ds.targets % 2).long()
    mean, std = X_full.mean(), X_full.std()
    X_full = (X_full - mean) / (std + 1e-8)
    X_test = (X_test - mean) / (std + 1e-8)
    perm = torch.randperm(len(X_full))
    X_full, y_full = X_full[perm], y_full[perm]
    return X_full[:m], y_full[:m], X_test[:n_val], y_test[:n_val]


def _extract_resnet_features(images, batch_size=128):
    from torchvision.models import resnet18, ResNet18_Weights
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.eval()
    model.fc = torch.nn.Identity()
    feats = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            feats.append(model(images[i:i+batch_size]))
    return torch.cat(feats, dim=0)


def load_dermamnist(m, n_val):
    import medmnist
    from medmnist import DermaMNIST
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train_ds = DermaMNIST(split='train', download=True, root='/tmp/medmnist', size=28)
    test_ds = DermaMNIST(split='test', download=True, root='/tmp/medmnist', size=28)

    def filter_binary(ds):
        imgs, labs = [], []
        for img, lab in ds:
            l = int(lab[0]) if hasattr(lab, '__len__') else int(lab)
            if l in (0, 1):
                from torchvision import transforms
                t = transforms.Compose([transforms.Resize(224), transforms.ToTensor(),
                                         transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
                imgs.append(t(img)); labs.append(l)
        return torch.stack(imgs), torch.tensor(labs, dtype=torch.long)

    X_tr, y_tr = filter_binary(train_ds)
    X_te, y_te = filter_binary(test_ds)
    print(f"    DermaMNIST: train={len(X_tr)}, test={len(X_te)}")
    print(f"    Extracting ResNet features...")
    X_tr, X_te = _extract_resnet_features(X_tr), _extract_resnet_features(X_te)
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
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t = transforms.Compose([transforms.Resize(224), transforms.ToTensor(),
                             transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    train_ds = datasets.CIFAR10('/tmp/cifar10', train=True, download=True, transform=t)
    test_ds = datasets.CIFAR10('/tmp/cifar10', train=False, download=True, transform=t)

    def filter_binary(ds):
        imgs, labs = [], []
        for img, lab in ds:
            if lab in (3, 5):
                imgs.append(img); labs.append(0 if lab == 3 else 1)
        return torch.stack(imgs), torch.tensor(labs, dtype=torch.long)

    X_tr, y_tr = filter_binary(train_ds)
    X_te, y_te = filter_binary(test_ds)
    print(f"    CIFAR cat/dog: train={len(X_tr)}, test={len(X_te)}")
    print(f"    Extracting ResNet features...")
    X_tr, X_te = _extract_resnet_features(X_tr), _extract_resnet_features(X_te)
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
# Training
# ═══════════════════════════════════════════════════════════════════════

def _clamped_sgd_step(model, X, y, lr, gamma):
    n = X.shape[0]
    params = list(model.parameters())
    logits = model(X)
    losses = F.cross_entropy(logits, y, reduction='none')
    avg_grads = [torch.zeros_like(p) for p in params]
    for i in range(n):
        model.zero_grad()
        losses[i].backward(retain_graph=(i < n - 1))
        for j, p in enumerate(params):
            avg_grads[j] += p.grad.detach().clamp(-gamma, gamma) / n
    with torch.no_grad():
        for j, p in enumerate(params):
            p.data -= lr * avg_grads[j]


def train_with_checkpoints(init_model, X, y, T_max, lr, gamma, checkpoints):
    model = copy.deepcopy(init_model)
    cp_models = {}
    for t in range(1, T_max + 1):
        _clamped_sgd_step(model, X, y, lr, gamma)
        if t in checkpoints:
            cp_models[t] = copy.deepcopy(model)
    return cp_models


def avg_width(bounds):
    pl, _, pu = bounds
    widths = [(u - l).abs().mean().item() for l, u in zip(pl, pu)]
    return sum(widths) / len(widths)


# ═══════════════════════════════════════════════════════════════════════
# CE-based certificate from interval bounds
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_ce_certificate(bounds, init_model, X_val, y_val, n_train, delta=0.05):
    """
    Evaluate the CE-based generalization gap bound from interval parameter bounds.

    1. Build IntervalBoundedModel from bounds
    2. Compute worst-case CE stability per validation point
    3. Average + Hoeffding → gen gap bound
    """
    param_l, param_n, param_u = bounds

    bm = IntervalBoundedModel(copy.deepcopy(init_model))
    for pl, pn, pu, bml, bmn, bmu in zip(
        param_l, param_n, param_u,
        bm.param_l, bm.param_n, bm.param_u,
    ):
        bml.copy_(pl)
        bmn.copy_(pn)
        bmu.copy_(pu)

    eps_mean, _ = compute_ce_stability(bm, X_val, y_val)
    hoeffding = math.sqrt(math.log(2.0 / delta) / (2 * len(y_val)))

    return {
        "ce_stability_mean": eps_mean,
        "hoeffding": hoeffding,
        "ce_gen_gap_bound": eps_mean + hoeffding,
    }


# ═══════════════════════════════════════════════════════════════════════
# Main sweep
# ═══════════════════════════════════════════════════════════════════════

def run_sweep_for_dataset(dataset_name, config, results_dir, n_batches, device):
    m_values = config["m_values"]
    T_values = config["T_values"]
    lr = config["lr"]
    gamma = config["gamma"]
    n_val = config["n_val"]
    T_max = max(T_values)

    all_results = []

    for i_m, m in enumerate(m_values):
        print(f"\n  [{i_m+1}/{len(m_values)}] m={m}: loading data...")
        X_train, y_train, X_val, y_val = DATA_LOADERS[dataset_name](m, n_val)
        actual_m = X_train.shape[0]

        model = create_model(dataset_name).to(device)
        X_train, y_train = X_train.to(device), y_train.to(device)
        X_val, y_val = X_val.to(device), y_val.to(device)
        model_cpu = copy.deepcopy(model).cpu()

        beta = compute_beta(dataset_name, model, X_train, T_max, lr, gamma)
        L = float(X_train.norm(dim=1).max())
        n_params = sum(p.numel() for p in model.parameters())

        # Choose n_batches: ensure it divides m evenly
        eff_nb = min(n_batches, actual_m)
        while actual_m % eff_nb != 0 and eff_nb > 1:
            eff_nb -= 1
        bs = actual_m // eff_nb

        print(f"    m={actual_m}, n_val={len(y_val)}, d={n_params:,}, "
              f"beta={beta:.2f}, L={L:.2f}, n_batches={eff_nb}, batch_size={bs}")

        # ── Compute bounds ──
        t0 = time.time()
        epoch_cps = compute_agb_epoch_bounds(
            copy.deepcopy(model), X_train, y_train, T_max, lr, gamma,
            n_batches=eff_nb, checkpoint_epochs=T_values,
        )
        for T_key in epoch_cps:
            pl, pn, pu = epoch_cps[T_key]
            epoch_cps[T_key] = ([p.cpu() for p in pl], [p.cpu() for p in pn], [p.cpu() for p in pu])
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        t_epoch = time.time() - t0
        print(f"    AGB epoch bounds: {t_epoch:.1f}s")

        t0 = time.time()
        batch_cps = compute_batch_level_bounds(
            copy.deepcopy(model), X_train, y_train, T_max, lr, gamma,
            n_batches=eff_nb, checkpoint_epochs=T_values,
        )
        for T_key in batch_cps:
            pl, pn, pu = batch_cps[T_key]
            batch_cps[T_key] = ([p.cpu() for p in pl], [p.cpu() for p in pn], [p.cpu() for p in pu])
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        t_batch = time.time() - t0
        print(f"    AGB batch bounds: {t_batch:.1f}s")

        # ── Train nominal ──
        model_checkpoints = train_with_checkpoints(model, X_train, y_train, T_max, lr, gamma, T_values)

        # ── Evaluate at each checkpoint ──
        X_val_cpu, y_val_cpu = X_val.cpu(), y_val.cpu()

        for T in T_values:
            nom = model_checkpoints[T]
            ep_bounds = epoch_cps[T]
            ba_bounds = batch_cps[T]

            # Accuracies
            with torch.no_grad():
                train_acc = (nom(X_train).argmax(1) == y_train).float().mean().item()
                val_acc = (nom(X_val).argmax(1) == y_val).float().mean().item()
            gen_gap_01 = train_acc - val_acc

            # CE gen gap (true)
            ce_gap, ce_train, ce_val = compute_ce_gen_gap(
                nom, X_train, y_train, X_val, y_val
            )

            # CE-based AGB certificates
            ep_cert = evaluate_ce_certificate(ep_bounds, model_cpu, X_val_cpu, y_val_cpu, actual_m, DELTA)
            ba_cert = evaluate_ce_certificate(ba_bounds, model_cpu, X_val_cpu, y_val_cpu, actual_m, DELTA)

            # HRS bound (CE-based)
            n_steps_epoch = T  # for full-batch equivalent
            hrs_raw = compute_hrs_bound(L, beta, lr, T, actual_m)
            hrs_valid = (lr <= 2.0 / beta)

            # Hoeffding for CE (McDiarmid with bounded loss)
            hoeffding = math.sqrt(math.log(2.0 / DELTA) / (2 * len(y_val_cpu)))

            # Widths
            ep_w = avg_width(ep_bounds)
            ba_w = avg_width(ba_bounds)

            row = {
                "dataset": dataset_name,
                "m": actual_m, "T": T, "n_val": len(y_val_cpu),
                "n_params": n_params, "n_batches": eff_nb, "batch_size": bs,
                "train_acc": round(train_acc, 4),
                "val_acc": round(val_acc, 4),
                "gen_gap_01": round(gen_gap_01, 4),
                "ce_train": round(ce_train, 6),
                "ce_val": round(ce_val, 6),
                "ce_gen_gap": round(ce_gap, 6),
                # AGB epoch (CE-based)
                "agb_epoch_ce_bound": round(ep_cert["ce_gen_gap_bound"], 6),
                "agb_epoch_ce_stability": round(ep_cert["ce_stability_mean"], 6),
                "agb_epoch_width": round(ep_w, 10),
                # AGB batch (CE-based)
                "agb_batch_ce_bound": round(ba_cert["ce_gen_gap_bound"], 6),
                "agb_batch_ce_stability": round(ba_cert["ce_stability_mean"], 6),
                "agb_batch_width": round(ba_w, 10),
                # HRS
                "hrs_bound": round(hrs_raw, 6),
                "hrs_valid": hrs_valid,
                # Meta
                "beta": round(beta, 4),
                "L": round(L, 4),
                "hoeffding": round(hoeffding, 6),
                "lr": lr, "gamma": gamma,
            }
            all_results.append(row)

            print(f"    T={T:3d}: AGB-Epoch={ep_cert['ce_gen_gap_bound']:.4f}  "
                  f"AGB-Batch={ba_cert['ce_gen_gap_bound']:.4f}  "
                  f"HRS={hrs_raw:.4f}{'*' if not hrs_valid else ''}  "
                  f"CE-gap={ce_gap:.4f}")

        del epoch_cps, batch_cps, model_checkpoints
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    outfile = os.path.join(results_dir, f"ce_comparison_{dataset_name}.json")
    with open(outfile, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  ✓ Saved {len(all_results)} records to {outfile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--n_batches", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=None)
    args = parser.parse_args()

    if args.gpu is not None:
        device = torch.device(f"cuda:{args.gpu}")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    results_dir = "/data/mwicker/AbstractGradientGeneralization/results"
    os.makedirs(results_dir, exist_ok=True)

    datasets_to_run = [args.dataset] if args.dataset else list(SWEEP_CONFIGS.keys())

    for ds_name in datasets_to_run:
        print(f"\n{'='*80}")
        print(f"Dataset: {ds_name} (n_batches={args.n_batches})")
        print(f"{'='*80}")
        run_sweep_for_dataset(ds_name, SWEEP_CONFIGS[ds_name], results_dir, args.n_batches, device)

    print(f"\n✅ Complete!")


if __name__ == "__main__":
    main()
