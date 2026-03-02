#!/usr/bin/env python3
"""
Batch-size ablation for half_moons: how HRS and AGB bounds scale with n_batches.

For fixed m and T, varies n_batches in {1, 2, 5, 10, 20, 50, 100}.
HRS: n_steps = T * n_batches, so bound = 2 * T * n_batches * lr * L² / m  (linear in n_batches)
AGB-Batch: compounds at every batch step, denominator = m / n_batches (weakens with more batches)
AGB-Epoch: compounds once per epoch regardless of n_batches
"""

import os
import sys
import json
import time
import copy
import gc
import numpy as np
import torch
import math

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")
sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization/scripts/generalization")

from abstract_gradient_training.bounded_models import IntervalBoundedModel
from abstract_gradient_training.generalization import (
    compute_agb_epoch_bounds,
    compute_ranked_certificate,
    compute_hrs_bound,
    compute_beta_logistic_regression,
)
from paper_sweep_agb import compute_batch_level_bounds

SEED = 42
DELTA = 0.05
DEVICE = "cpu"  # half_moons is tiny, CPU is fine

# ── Config ───────────────────────────────────────────────────────────────
M_VALUES = [50, 100, 200]
T_VALUES = [5, 10, 20, 50]
NBATCH_VALUES = [1, 2, 5, 10, 20, 50, 100]
LR = 0.5
GAMMA = 1.0
N_VAL = 200


def load_half_moons(m, n_val):
    from sklearn.datasets import make_moons
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    X_all, y_all = make_moons(n_samples=m + n_val + 500, noise=0.2, random_state=SEED)
    X_all = torch.tensor(X_all, dtype=torch.float32)
    y_all = torch.tensor(y_all, dtype=torch.long)
    return X_all[:m], y_all[:m], X_all[m:m+n_val], y_all[m:m+n_val]


def create_model():
    torch.manual_seed(SEED)
    return torch.nn.Sequential(torch.nn.Linear(2, 2)).float()


def train_with_clamped_sgd(init_model, X, y, T, lr, gamma):
    """Train with full-batch clamped SGD and return final model."""
    model = copy.deepcopy(init_model)
    m = X.shape[0]
    for _ in range(T):
        model.zero_grad()
        logits = model(X)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p.grad.clamp_(-gamma, gamma)
                p.data -= lr * p.grad / m
    return model


def evaluate(model, X, y):
    with torch.no_grad():
        preds = model(X).argmax(dim=1)
        return (preds == y).float().mean().item()


def avg_width(bounds):
    pl, _, pu = bounds
    widths = [(u - l).abs().mean().item() for l, u in zip(pl, pu)]
    return sum(widths) / len(widths)


def main():
    results_dir = "/data/mwicker/AbstractGradientGeneralization/results"
    os.makedirs(results_dir, exist_ok=True)

    all_results = []

    for m in M_VALUES:
        X_train, y_train, X_val, y_val = load_half_moons(m, N_VAL)
        model = create_model()
        model_cpu = copy.deepcopy(model)
        beta = compute_beta_logistic_regression(X_train)
        L = float(X_train.norm(dim=1).max())  # Lipschitz constant

        for T in T_VALUES:
            # Train nominal model
            trained = train_with_clamped_sgd(model, X_train, y_train, T, LR, GAMMA)
            train_acc = evaluate(trained, X_train, y_train)
            val_acc = evaluate(trained, X_val, y_val)
            gen_gap = train_acc - val_acc

            for nb in NBATCH_VALUES:
                # Skip if m not divisible by nb
                if m % nb != 0:
                    continue

                bs = m // nb
                print(f"  m={m}, T={T}, n_batches={nb}, batch_size={bs}", end="  ")

                # --- HRS bound ---
                n_steps = T * nb
                hrs_valid = (LR <= 2.0 / beta)
                hrs_raw = compute_hrs_bound(L, beta, LR, n_steps, m)

                # --- AGB-Epoch ---
                t0 = time.time()
                epoch_cps = compute_agb_epoch_bounds(
                    copy.deepcopy(model), X_train, y_train, T, LR, GAMMA,
                    n_batches=nb, checkpoint_epochs=[T],
                )
                t_epoch = time.time() - t0
                agb_bounds = epoch_cps[T]
                ep_cert = compute_ranked_certificate(
                    [agb_bounds], IntervalBoundedModel, model_cpu,
                    [(X_val, y_val)], m, DELTA, top_k=1,
                )
                agb_w = avg_width(agb_bounds)
                del epoch_cps; gc.collect()

                # --- AGB-Batch ---
                t0 = time.time()
                batch_cps = compute_batch_level_bounds(
                    copy.deepcopy(model), X_train, y_train, T, LR, GAMMA,
                    n_batches=nb, checkpoint_epochs=[T],
                )
                t_batch = time.time() - t0
                batch_bounds = batch_cps[T]
                ba_cert = compute_ranked_certificate(
                    [batch_bounds], IntervalBoundedModel, model_cpu,
                    [(X_val, y_val)], m, DELTA, top_k=1,
                )
                ba_w = avg_width(batch_bounds)
                del batch_cps; gc.collect()

                # --- Hoeffding ---
                hoeffding = math.sqrt(math.log(2.0 / DELTA) / (2 * N_VAL))

                print(f"HRS={hrs_raw:.4f}  Epoch={ep_cert['gen_gap_bound_ranked']:.4f}  "
                      f"Batch={ba_cert['gen_gap_bound_ranked']:.4f}")

                rec = {
                    "dataset": "half_moons",
                    "m": m,
                    "T": T,
                    "n_batches": nb,
                    "batch_size": bs,
                    "n_steps": n_steps,
                    "train_acc": round(train_acc, 4),
                    "val_acc": round(val_acc, 4),
                    "gen_gap": round(gen_gap, 4),
                    "hrs_bound": round(hrs_raw, 6),
                    "hrs_valid": hrs_valid,
                    "beta": round(beta, 4),
                    "L": round(L, 4),
                    "agb_epoch_bound": round(ep_cert["gen_gap_bound_ranked"], 6),
                    "agb_epoch_width": round(agb_w, 10),
                    "agb_batch_bound": round(ba_cert["gen_gap_bound_ranked"], 6),
                    "agb_batch_width": round(ba_w, 10),
                    "hoeffding": round(hoeffding, 6),
                    "time_epoch_s": round(t_epoch, 2),
                    "time_batch_s": round(t_batch, 2),
                }
                all_results.append(rec)

    outfile = os.path.join(results_dir, "batch_size_ablation_half_moons.json")
    with open(outfile, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✅ Saved {len(all_results)} records to {outfile}")


if __name__ == "__main__":
    main()
