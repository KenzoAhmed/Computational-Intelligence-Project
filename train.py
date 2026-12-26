"""Train FashionCNN on Fashion-MNIST with ONE optimizer and save the results.

Example:
    python train.py --optimizer momentum --lr 0.01 --epochs 20 --seed 0

Writes:
    results/<run name>.csv        one row per epoch (losses, accuracies, time)
    results/<run name>_fine.csv   validation measured 10x per epoch (finer convergence speed)
    results/summary.csv           one row per run (settings + final numbers,
                                  incl. the fraction of units whose input
                                  is always negative, see negative_input_fractions)

SiLU VERSION: the network uses SiLU instead of ReLU (see model.py);
everything else is identical to the ReLU version on the main branch.

The test set is only evaluated when --test is given (for the final runs),
so it can never influence which settings we pick.
"""

import argparse
import csv
import math
import os
import random
import statistics
import time

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets

from model import FashionCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OPTIMIZERS = ["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw"]
EVALS_PER_EPOCH = 10      # extra validation measurements inside each epoch

# All paths are relative to this file, so running from another folder
# still finds the same data, starting weights and results.
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
INIT_DIR = os.path.join(ROOT, "init_weights")
RESULTS_DIR = os.path.join(ROOT, "results")


# ---------------------------------------------------------------- settings
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--optimizer", required=True, choices=OPTIMIZERS)
    p.add_argument("--lr", type=float, required=True, help="learning rate")
    p.add_argument("--momentum", type=float, default=0.9,
                   help="beta, only used by 'momentum' and 'nesterov'")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test", action="store_true",
                   help="also evaluate on the test set (final runs only)")
    return p.parse_args()


def set_seed(seed):
    # Fix every source of randomness so a run can be repeated exactly.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                     # CPU and GPU
    torch.backends.cudnn.deterministic = True   # same GPU conv algorithm every time
    torch.backends.cudnn.benchmark = False


# -------------------------------------------------------------------- data
def load_data(normalize=True):
    """Return {"train": (X, y), "val": (X, y), "test": (X, y)}, all on the GPU.

    normalize=False (Phase 2 autoencoders) keeps the raw pixels in 0..1,
    because their decoder ends in a sigmoid, which can only output 0..1.
    """
    train_full = datasets.FashionMNIST(DATA_DIR, train=True, download=True)
    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True)

    # uint8 pixels 0..255 of shape (N, 28, 28) -> floats 0..1 of shape (N, 1, 28, 28)
    X = train_full.data.float().unsqueeze(1) / 255.0
    y = train_full.targets
    X_test = test.data.float().unsqueeze(1) / 255.0
    y_test = test.targets

    # Split the 60k training images into 50k train / 10k validation.
    # The split always uses seed 0, so EVERY run sees exactly the same sets.
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    train_idx, val_idx = perm[:50000], perm[50000:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Normalize to mean 0, std 1 using statistics of the TRAINING set only
    # (using val/test statistics would leak information about them).
    mean, std = (X_train.mean(), X_train.std()) if normalize else (0.0, 1.0)
    data = {
        "train": ((X_train - mean) / std, y_train),
        "val": ((X_val - mean) / std, y_val),
        "test": ((X_test - mean) / std, y_test),
    }
    # The whole dataset is ~220 MB, so it fits on the GPU at once. This is
    # faster than a DataLoader and keeps the timing about the optimizer.
    return {name: (X.to(DEVICE), y.to(DEVICE)) for name, (X, y) in data.items()}


# ------------------------------------------------------- model + optimizer
def get_initial_model(seed):
    """Every optimizer with the same seed starts from the SAME saved weights."""
    path = os.path.join(INIT_DIR, f"seed{seed}.pt")
    model = FashionCNN()
    if os.path.exists(path):
        model.load_state_dict(torch.load(path))
    else:
        os.makedirs(INIT_DIR, exist_ok=True)
        torch.save(model.state_dict(), path)
        print(f"saved new starting weights to {path}")
    return model.to(DEVICE)


def get_optimizer(name, params, lr, momentum):
    # VERSION 1 uses ONLY PyTorch's built-in optimizers (torch.optim).
    # (Our own from-scratch optimizers live separately in v2/optimizers.py.)
    # Every hyperparameter is written out (these are PyTorch's defaults)
    # so nothing is hidden and version 2 can match them exactly.
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr)
    if name == "momentum":
        return torch.optim.SGD(params, lr=lr, momentum=momentum)
    if name == "nesterov":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, nesterov=True)
    if name == "adagrad":
        return torch.optim.Adagrad(params, lr=lr, eps=1e-10)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, alpha=0.99, eps=1e-8)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8,
                                 weight_decay=0.01)


# ------------------------------------------------------- training + testing
def train_one_epoch(model, optimizer, data, batch_size, generator, epoch, fine_rows):
    """One pass over the training set. Every 1/10 epoch it also measures
    validation loss/accuracy and appends it to fine_rows.
    Returns the seconds spent on those measurements (to remove from the timing)."""
    X, y = data["train"]
    loss_fn = nn.CrossEntropyLoss()      # softmax + log-loss in one step
    order = torch.randperm(len(X), generator=generator).to(DEVICE)  # shuffle
    steps = math.ceil(len(X) / batch_size)
    eval_every = math.ceil(steps / EVALS_PER_EPOCH)
    eval_seconds = 0.0

    model.train()                        # dropout ON
    for step in range(steps):
        idx = order[step * batch_size:(step + 1) * batch_size]
        logits = model(X[idx])           # 1. forward pass
        loss = loss_fn(logits, y[idx])   # 2. how wrong are we?
        optimizer.zero_grad()            # 3. clear old gradients
        loss.backward()                  # 4. compute new gradients
        optimizer.step()                 # 5. update the weights

        # extra validation point (not at the last step: the epoch-end check covers it).
        # evaluate() uses no randomness, so this does NOT change the training itself.
        if (step + 1) % eval_every == 0 and step + 1 < steps:
            sync()
            t0 = time.perf_counter()
            val_loss, val_acc = evaluate(model, *data["val"])
            fine_rows.append({"epoch": epoch - 1 + (step + 1) / steps,
                              "val_loss": val_loss, "val_acc": val_acc})
            model.train()                # evaluate() switched dropout off
            sync()
            eval_seconds += time.perf_counter() - t0
    return eval_seconds


@torch.no_grad()                         # no gradients needed: faster, less memory
def evaluate(model, X, y, batch_size=1000):
    """Average loss and accuracy over the WHOLE set, with dropout OFF."""
    model.eval()                         # dropout OFF
    total_loss, correct = 0.0, 0
    for start in range(0, len(X), batch_size):
        logits = model(X[start:start + batch_size])
        labels = y[start:start + batch_size]
        total_loss += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return total_loss / len(X), correct / len(X)


@torch.no_grad()
def negative_input_fractions(model, X, batch_size=1000):
    """For each of the 5 SiLU layers: the fraction of units (conv channels or
    FC neurons) whose INPUT is <= 0 for EVERY image in X (the validation set).
    Under ReLU such a unit would be "dead" (output 0, gradient 0, it learns
    nothing); this is exactly the "dead ReLU" number of the ReLU version.
    Under SiLU the same unit still passes a (small) gradient back, so it is
    not cut off completely. This number counts units that WOULD be dead under
    ReLU; it does not prove that they learn (for inputs below about -5,
    SiLU's gradient is also close to 0)."""
    model.eval()
    silus = [m for m in model.modules() if isinstance(m, nn.SiLU)]
    ever_positive = [None] * len(silus)

    def make_hook(i):
        def hook(module, inputs, output):
            x = inputs[0]                                    # what goes INTO the SiLU
            dims = (0, 2, 3) if x.dim() == 4 else (0,)      # all images (+ positions)
            positive = (x > 0).sum(dim=dims) > 0
            ever_positive[i] = positive if ever_positive[i] is None \
                else ever_positive[i] | positive
        return hook

    hooks = [m.register_forward_hook(make_hook(i)) for i, m in enumerate(silus)]
    for start in range(0, len(X), batch_size):
        model(X[start:start + batch_size])
    for h in hooks:
        h.remove()
    return [1 - p.float().mean().item() for p in ever_positive]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def sync():
    # GPU work runs asynchronously; wait for it to finish before reading the clock.
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def make_run_name(optimizer, lr, momentum, batch_size, epochs, seed):
    """e.g. 'adam_lr0.001_bs128_ep15_s0'. Only momentum/nesterov use beta,
    so only they get '_m0.9' in their name."""
    m_part = f"_m{momentum}" if optimizer in ("momentum", "nesterov") else ""
    return f"{optimizer}_lr{lr}{m_part}_bs{batch_size}_ep{epochs}_s{seed}"


def save_summary(summary):
    """Add this run to results/summary.csv, replacing an older row of the same run."""
    path = os.path.join(RESULTS_DIR, "summary.csv")
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["run"] != summary["run"]]
    rows.append(summary)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerows(rows)


# -------------------------------------------------------------------- main
def main():
    args = parse_args()
    set_seed(args.seed)
    data = load_data()
    model = get_initial_model(args.seed)
    optimizer = get_optimizer(args.optimizer, model.parameters(), args.lr, args.momentum)
    shuffle_gen = torch.Generator().manual_seed(args.seed)

    uses_momentum = args.optimizer in ("momentum", "nesterov")
    run_name = make_run_name(args.optimizer, args.lr, args.momentum,
                             args.batch_size, args.epochs, args.seed)
    print(f"run: {run_name}   device: {DEVICE}")

    neg_start = negative_input_fractions(model, data["val"][0])
    rows, fine_rows = [], []
    diverged = False
    # Epoch 0 = before any training, so every curve starts from the same point.
    for epoch in range(args.epochs + 1):
        epoch_time = 0.0
        if epoch > 0:
            sync()
            t0 = time.perf_counter()
            eval_seconds = train_one_epoch(model, optimizer, data, args.batch_size,
                                           shuffle_gen, epoch, fine_rows)
            sync()
            epoch_time = time.perf_counter() - t0 - eval_seconds   # training time only

        train_loss, train_acc = evaluate(model, *data["train"])
        val_loss, val_acc = evaluate(model, *data["val"])
        rows.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                     "val_loss": val_loss, "val_acc": val_acc, "epoch_time": epoch_time})
        fine_rows.append({"epoch": epoch, "val_loss": val_loss, "val_acc": val_acc})
        print(f"epoch {epoch:3d} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | {epoch_time:.2f}s")

        if not math.isfinite(train_loss):   # loss became NaN/inf: lr too large
            print("loss diverged, stopping early")
            diverged = True
            break

    neg_end = negative_input_fractions(model, data["val"][0])
    print("always-negative-input fraction per layer at the end:",
          [round(d, 3) for d in neg_end])

    # Per-epoch and 10x-per-epoch results for this run
    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_csv(os.path.join(RESULTS_DIR, f"{run_name}.csv"), rows)
    write_csv(os.path.join(RESULTS_DIR, f"{run_name}_fine.csv"), fine_rows)

    # Test set: only with --test, at the very end, never for choosing settings.
    test_loss, test_acc = "", ""
    if args.test:
        test_loss, test_acc = evaluate(model, *data["test"])
        print(f"test loss {test_loss:.4f} acc {test_acc:.4f}")

    # Epoch 1 includes GPU warm-up, so time per epoch = median of epochs 2+.
    times = [r["epoch_time"] for r in rows[1:]]
    epoch_time = statistics.median(times[1:] if len(times) > 1 else times)
    best = max(rows, key=lambda r: r["val_acc"])
    last = rows[-1]
    first_88 = next((r["epoch"] for r in fine_rows if r["val_acc"] >= 0.88), "")

    save_summary({
        "run": run_name, "optimizer": args.optimizer, "lr": args.lr,
        "momentum": args.momentum if uses_momentum else "",
        "batch_size": args.batch_size, "epochs": args.epochs, "seed": args.seed,
        "diverged": diverged,
        "best_val_acc": best["val_acc"], "best_epoch": best["epoch"],
        "final_train_loss": last["train_loss"], "final_val_loss": last["val_loss"],
        "final_val_acc": last["val_acc"], "epoch_time": epoch_time,
        "epochs_to_88": first_88,                       # measured to 0.1 epoch
        "neg_input_start": sum(neg_start) / len(neg_start),
        # after a NaN run every input fails "> 0", which would fake "100% negative"
        "neg_input_end": "" if diverged else sum(neg_end) / len(neg_end),
        "neg_input_end_per_layer": "" if diverged else " ".join(f"{d:.3f}" for d in neg_end),
        "test_loss": test_loss, "test_acc": test_acc,
    })


if __name__ == "__main__":
    main()
