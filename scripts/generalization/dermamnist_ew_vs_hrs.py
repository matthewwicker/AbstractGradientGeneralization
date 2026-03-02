"""
DermaMNIST: EW AGT certificates vs HRS on pre-trained ResNet-18.

Frozen-prefix approach:
  1. Pre-trained ResNet-18 (frozen) extracts 512-dim features
  2. Trainable head: Linear(512,64) -> ReLU -> Linear(64,2)
  3. Binary: Melanoma (class 4) vs Melanocytic Nevi (class 5)
  4. 64x64 DermaMNIST images upscaled to 224x224 for ResNet

Only the head (~33K params) is trained and certified by AGT.
"""

import sys
import copy
import math
import time
import logging

import torch
import torch.utils.data
import numpy as np
from torchvision import models, transforms
from medmnist import DermaMNIST

sys.path.insert(0, "/data/mwicker/AbstractGradientGeneralization")

from abstract_gradient_training.bounded_models import IntervalBoundedModel
from abstract_gradient_training.generalization import (
    compute_ranked_bounds_elementwise,
    compute_ranked_certificate,
    compute_hrs_bound,
    compute_hrs_bound_high_prob,
    compute_beta_mlp_sound,
)

# ──────────────────────────────────────────────────────────────────────
N_TRAIN = 500
N_VAL = 2000          # use remaining train + test for validation
LEARNING_RATE = 0.1
CLIP_GAMMA = 0.5
DELTA = 0.05
SEED = 42
HIDDEN_DIM = 64
TOP_K = 5
STEPS_TO_TRY = [1, 2, 3, 5, 10, 20]
MELANOMA_CLASS = 4
NEVI_CLASS = 5
# ──────────────────────────────────────────────────────────────────────


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    agt_logger = logging.getLogger("abstract_gradient_training")
    agt_logger.setLevel(logging.ERROR)


def load_dermamnist_binary():
    """Load DermaMNIST 64x64, filter to melanoma vs nevi, extract ResNet features."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # ImageNet normalization for ResNet
    resnet_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print("  Loading DermaMNIST (64x64)...")
    train_ds = DermaMNIST(split='train', download=True, size=64, transform=resnet_transform)
    test_ds = DermaMNIST(split='test', download=True, size=64, transform=resnet_transform)

    # Filter to binary classes (melanoma=4 vs nevi=5)
    def filter_binary(dataset):
        images, labels = [], []
        for i in range(len(dataset)):
            img, label = dataset[i]
            label = label.item()
            if label in (MELANOMA_CLASS, NEVI_CLASS):
                images.append(img)
                labels.append(0 if label == MELANOMA_CLASS else 1)  # melanoma=0, nevi=1
        return torch.stack(images), torch.tensor(labels, dtype=torch.long)

    print("  Filtering to melanoma vs nevi...")
    X_train_imgs, y_train = filter_binary(train_ds)
    X_test_imgs, y_test = filter_binary(test_ds)
    print(f"  Train: {X_train_imgs.shape[0]} (mel={int((y_train==0).sum())}, nevi={int((y_train==1).sum())})")
    print(f"  Test:  {X_test_imgs.shape[0]} (mel={int((y_test==0).sum())}, nevi={int((y_test==1).sum())})")

    # Extract ResNet-18 features (frozen backbone)
    print("  Loading pre-trained ResNet-18...")
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet.eval()
    # Remove the FC head — use avgpool output (512-dim)
    backbone = torch.nn.Sequential(*list(resnet.children())[:-1], torch.nn.Flatten())

    print("  Extracting features (this may take a moment)...")
    with torch.no_grad():
        # Process in batches to avoid OOM
        batch_size = 128
        train_features = []
        for i in range(0, len(X_train_imgs), batch_size):
            batch = X_train_imgs[i:i+batch_size]
            train_features.append(backbone(batch))
        X_train_feat = torch.cat(train_features)

        test_features = []
        for i in range(0, len(X_test_imgs), batch_size):
            batch = X_test_imgs[i:i+batch_size]
            test_features.append(backbone(batch))
        X_test_feat = torch.cat(test_features)

    print(f"  Features: train={X_train_feat.shape}, test={X_test_feat.shape}")

    # Shuffle and split
    perm = torch.randperm(len(X_train_feat))
    X_train_feat = X_train_feat[perm]
    y_train = y_train[perm]

    n_train = min(N_TRAIN, len(X_train_feat))
    n_val_from_train = len(X_train_feat) - n_train

    X_train = X_train_feat[:n_train].double()
    y_tr = y_train[:n_train]

    # Use leftover train + test for validation
    X_val_parts = [X_train_feat[n_train:].double(), X_test_feat.double()]
    y_val_parts = [y_train[n_train:], y_test]
    X_val = torch.cat(X_val_parts)
    y_val = torch.cat(y_val_parts)

    # Cap validation size
    if len(X_val) > N_VAL:
        perm_val = torch.randperm(len(X_val))[:N_VAL]
        X_val = X_val[perm_val]
        y_val = y_val[perm_val]

    print(f"  Final: train={X_train.shape[0]}, val={X_val.shape[0]}")
    return X_train, y_tr, X_val, y_val


def create_head():
    """Create trainable MLP head on top of frozen ResNet features."""
    torch.manual_seed(SEED)
    return torch.nn.Sequential(
        torch.nn.Linear(512, HIDDEN_DIM),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_DIM, 2),
    ).double()


def clamped_sgd_step(model, X, y, lr, clip_gamma):
    """One step of per-sample clamped SGD."""
    n = X.shape[0]
    params = list(model.parameters())
    logits = model(X)
    losses = torch.nn.functional.cross_entropy(logits, y, reduction='none')
    avg_grads = [torch.zeros_like(p) for p in params]
    for i in range(n):
        model.zero_grad()
        losses[i].backward(retain_graph=(i < n - 1))
        for j, p in enumerate(params):
            avg_grads[j] += p.grad.data.clamp(-clip_gamma, clip_gamma)
    with torch.no_grad():
        for j, p in enumerate(params):
            p.data -= lr * avg_grads[j] / n


def train_clamped(init_model, X_train, y_train, n_steps):
    model = copy.deepcopy(init_model)
    for _ in range(n_steps):
        clamped_sgd_step(model, X_train, y_train, LEARNING_RATE, CLIP_GAMMA)
    return model


def main():
    setup_logging()
    print("=" * 100)
    print("DermaMNIST: EW AGT Certificates on Pre-trained ResNet-18")
    print("  Backbone: ResNet-18 (frozen, pre-trained on ImageNet)")
    print("  Head: Linear(512,64) -> ReLU -> Linear(64,2)")
    print("  Task: Melanoma vs Melanocytic Nevi (binary)")
    print("=" * 100)

    X_train, y_train, X_val, y_val = load_dermamnist_binary()
    head = create_head()
    n_params = sum(p.numel() for p in head.parameters())
    n_train = X_train.shape[0]
    n_val = X_val.shape[0]
    hoeffding = math.sqrt(math.log(1.0 / DELTA) / (2.0 * n_val))

    print(f"\nConfig: m={n_train}, n_val={n_val}, d={n_params:,}, top_k={TOP_K}")
    print(f"        lr={LEARNING_RATE}, gamma={CLIP_GAMMA}, delta={DELTA}")
    print(f"Hoeffding correction = {hoeffding:.4f}")

    # Pre-compute beta
    print(f"\nSound beta per step count:")
    betas = {}
    for n_steps in STEPS_TO_TRY:
        beta = compute_beta_mlp_sound(head, X_train, n_steps, LEARNING_RATE, CLIP_GAMMA)
        betas[n_steps] = beta
        valid = LEARNING_RATE <= 2.0 / beta
        print(f"  T={n_steps}: beta={beta:.2f}, 2/beta={2.0/beta:.6f}, "
              f"alpha<2/beta? {'YES' if valid else 'NO (HRS invalid!)'}")

    # Header
    print(f"\n{'T':>3} | {'Tr':>5} {'Val':>5} {'Gap':>6} | "
          f"{'EW e1':>7} {'EW avg':>7} {'EW bd':>7} | "
          f"{'HRS(E)':>7} {'HRS(hp)':>7} | {'Time':>6}")
    print("-" * 90)

    for n_steps in STEPS_TO_TRY:
        # Nominal training
        t0 = time.time()
        nom = train_clamped(head, X_train, y_train, n_steps)
        t_train = time.time() - t0
        with torch.no_grad():
            train_acc = (nom(X_train).argmax(1) == y_train).float().mean().item()
            val_acc = (nom(X_val).argmax(1) == y_val).float().mean().item()
        gen_gap = (1 - val_acc) - (1 - train_acc)

        # EW bounds (sparse: top_k ranks)
        t0 = time.time()
        ew_bounds = compute_ranked_bounds_elementwise(
            head, X_train, y_train, n_steps, LEARNING_RATE, CLIP_GAMMA,
            top_k=TOP_K,
        )
        t_ew_bounds = time.time() - t0

        # Ranked certificate
        t0 = time.time()
        cert = compute_ranked_certificate(
            ew_bounds, IntervalBoundedModel, head,
            [(X_val, y_val)], n_train, DELTA, top_k=TOP_K,
        )
        t_cert = time.time() - t0
        total_time = t_train + t_ew_bounds + t_cert

        # HRS bounds
        beta = betas[n_steps]
        hrs_exp = compute_hrs_bound(beta, LEARNING_RATE, n_steps, n_train)
        hrs_hp = compute_hrs_bound_high_prob(beta, LEARNING_RATE, n_steps, n_train, DELTA)

        ew_e1 = cert['epsilon_1_mean']
        ew_avg = cert['epsilon_avg_mean']
        ew_bd = cert['gen_gap_bound_ranked']

        print(f"{n_steps:>3} | {train_acc:>5.3f} {val_acc:>5.3f} {gen_gap:>+6.3f} | "
              f"{ew_e1:>7.4f} {ew_avg:>7.4f} {ew_bd:>7.4f} | "
              f"{hrs_exp:>7.4f} {hrs_hp:>7.4f} | {total_time:>5.1f}s")

        # Timing breakdown and interval width
        widths = []
        param_l, _, param_u = ew_bounds[0]
        for pl, pu in zip(param_l, param_u):
            widths.append((pu - pl).abs().mean().item())
        avg_w = sum(widths) / len(widths)
        print(f"      Rank-1 width: {avg_w:.8f} | "
              f"train:{t_train:.1f}s bounds:{t_ew_bounds:.1f}s cert:{t_cert:.1f}s")
        print()

    print(f"EW = Elementwise Rank (Path B: per-coordinate sort, sparse K={TOP_K})")
    print(f"e1 = E[epsilon_1], avg = E[epsilon_avg], bd = avg + {hoeffding:.4f}")
    print(f"d = {n_params:,} trainable params (head only)")
    print(f"Backbone: ResNet-18 (frozen, 11.2M params)")
    print(f"Task: Melanoma vs Melanocytic Nevi (DermaMNIST 64x64)")


if __name__ == "__main__":
    main()
