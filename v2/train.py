"""VERSION 2: train FashionCNN with ONE of OUR OWN optimizers (optimizers.py).

Same as version 1 (../train.py), plus:
  * optimizers written from scratch (--impl scratch, the default);
    --impl torch uses torch.optim instead (used only for checks/benchmarks)
  * validation is ALSO measured 10 times per epoch -> results/<run>_fine.csv,
    so "epochs to reach 88%" is measured to 0.1 epoch instead of 1 epoch
  * the fraction of "dead" ReLU units is measured at the start and the end
    of every run (a dead unit outputs 0 for every image and can never learn again)

Example:
    python v2/train.py --optimizer adam --lr 0.001 --epochs 20 --seed 0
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

import optimizers
from model import FashionCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OPTIMIZERS = ["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw"]
EVALS_PER_EPOCH = 10      # extra validation measurements inside each epoch

ROOT = os.path.dirname(os.path.abspath(__file__))     # the v2/ folder
DATA_DIR = os.path.join(ROOT, "..", "data")          # share version 1's downloaded dataset
INIT_DIR = os.path.join(ROOT, "init_weights")         # identical copies of v1's files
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
    p.add_argument("--impl", choices=["scratch", "torch"], default="scratch",
                   help="our optimizers.py (default) or torch.optim")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -------------------------------------------------------------------- data
def load_data():
    """Identical to version 1: fixed 50k/10k split, train-set normalization, on GPU."""
    train_full = datasets.FashionMNIST(DATA_DIR, train=True, download=True)
    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True)

    X = train_full.data.float().unsqueeze(1) / 255.0
    y = train_full.targets
    X_test = test.data.float().unsqueeze(1) / 255.0
    y_test = test.targets

    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    train_idx, val_idx = perm[:50000], perm[50000:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    mean, std = X_train.mean(), X_train.std()
    data = {
        "train": ((X_train - mean) / std, y_train),
        "val": ((X_val - mean) / std, y_val),
        "test": ((X_test - mean) / std, y_test),
    }
    return {name: (X.to(DEVICE), y.to(DEVICE)) for name, (X, y) in data.items()}


# ------------------------------------------------------- model + optimizer
def get_initial_model(seed):
    path = os.path.join(INIT_DIR, f"seed{seed}.pt")
    model = FashionCNN()
    model.load_state_dict(torch.load(path))   # must exist: same weights as version 1
    return model.to(DEVICE)


def get_optimizer(name, params, lr, momentum, impl="scratch"):
    if impl == "scratch":                       # OUR code, from optimizers.py
        if name == "sgd":
            return optimizers.SGD(params, lr)
        if name == "momentum":
            return optimizers.Momentum(params, lr, beta=momentum)
        if name == "nesterov":
            return optimizers.Nesterov(params, lr, beta=momentum)
        if name == "adagrad":
            return optimizers.Adagrad(params, lr, eps=1e-10)
        if name == "rmsprop":
            return optimizers.RMSProp(params, lr, alpha=0.99, eps=1e-8)
        if name == "adam":
            return optimizers.Adam(params, lr, betas=(0.9, 0.999), eps=1e-8)
        if name == "adamw":
            return optimizers.AdamW(params, lr, betas=(0.9, 0.999), eps=1e-8,
                                    weight_decay=0.01)
    else:                                       # PyTorch's code (same settings)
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
    loss_fn = nn.CrossEntropyLoss()
    order = torch.randperm(len(X), generator=generator).to(DEVICE)
    steps = math.ceil(len(X) / batch_size)
    eval_every = math.ceil(steps / EVALS_PER_EPOCH)
    eval_seconds = 0.0

    model.train()
    for step in range(steps):
        idx = order[step * batch_size:(step + 1) * batch_size]
        logits = model(X[idx])
        loss = loss_fn(logits, y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # extra validation point (not at the last step: the epoch-end check covers it)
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


@torch.no_grad()
def evaluate(model, X, y, batch_size=1000):
    """Average loss and accuracy over the WHOLE set, with dropout OFF."""
    model.eval()
    total_loss, correct = 0.0, 0
    for start in range(0, len(X), batch_size):
        logits = model(X[start:start + batch_size])
        labels = y[start:start + batch_size]
        total_loss += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return total_loss / len(X), correct / len(X)


@torch.no_grad()
def dead_relu_fractions(model, X, batch_size=1000):
    """For each of the 5 ReLU layers: the fraction of units (conv channels or
    FC neurons) that output 0 for EVERY image in X (the validation set).
    A dead unit gets zero gradient through its own weights, so it cannot fix
    itself; it can only come back if the layers BEFORE it change its input."""
    model.eval()
    relus = [m for m in model.modules() if isinstance(m, nn.ReLU)]
    ever_active = [None] * len(relus)

    def make_hook(i):
        def hook(module, inputs, output):
            dims = (0, 2, 3) if output.dim() == 4 else (0,)   # all images (+ positions)
            active = (output > 0).sum(dim=dims) > 0
            ever_active[i] = active if ever_active[i] is None else ever_active[i] | active
        return hook

    hooks = [r.register_forward_hook(make_hook(i)) for i, r in enumerate(relus)]
    for start in range(0, len(X), batch_size):
        model(X[start:start + batch_size])
    for h in hooks:
        h.remove()
    return [1 - a.float().mean().item() for a in ever_active]


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def make_run_name(optimizer, lr, momentum, batch_size, epochs, seed, impl="scratch"):
    m_part = f"_m{momentum}" if optimizer in ("momentum", "nesterov") else ""
    impl_part = "_torch" if impl == "torch" else ""
    return f"{optimizer}_lr{lr}{m_part}_bs{batch_size}_ep{epochs}_s{seed}{impl_part}"


def save_summary(summary):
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


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# -------------------------------------------------------------------- main
def main():
    args = parse_args()
    set_seed(args.seed)
    data = load_data()
    model = get_initial_model(args.seed)
    optimizer = get_optimizer(args.optimizer, model.parameters(), args.lr,
                              args.momentum, args.impl)
    shuffle_gen = torch.Generator().manual_seed(args.seed)

    uses_momentum = args.optimizer in ("momentum", "nesterov")
    run_name = make_run_name(args.optimizer, args.lr, args.momentum,
                             args.batch_size, args.epochs, args.seed, args.impl)
    print(f"run: {run_name}   impl: {args.impl}   device: {DEVICE}")

    dead_start = dead_relu_fractions(model, data["val"][0])
    rows, fine_rows = [], []
    diverged = False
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

        if not math.isfinite(train_loss):
            print("loss diverged, stopping early")
            diverged = True
            break

    dead_end = dead_relu_fractions(model, data["val"][0])
    print("dead ReLU fraction per layer at the end:", [round(d, 3) for d in dead_end])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_csv(os.path.join(RESULTS_DIR, f"{run_name}.csv"), rows)
    write_csv(os.path.join(RESULTS_DIR, f"{run_name}_fine.csv"), fine_rows)

    test_loss, test_acc = "", ""
    if args.test:
        test_loss, test_acc = evaluate(model, *data["test"])
        print(f"test loss {test_loss:.4f} acc {test_acc:.4f}")

    times = [r["epoch_time"] for r in rows[1:]]
    epoch_time = statistics.median(times[1:] if len(times) > 1 else times)
    best = max(rows, key=lambda r: r["val_acc"])
    last = rows[-1]
    first_88 = next((r["epoch"] for r in fine_rows if r["val_acc"] >= 0.88), "")

    save_summary({
        "run": run_name, "impl": args.impl, "optimizer": args.optimizer, "lr": args.lr,
        "momentum": args.momentum if uses_momentum else "",
        "batch_size": args.batch_size, "epochs": args.epochs, "seed": args.seed,
        "diverged": diverged,
        "best_val_acc": best["val_acc"], "best_epoch": best["epoch"],
        "final_train_loss": last["train_loss"], "final_val_loss": last["val_loss"],
        "final_val_acc": last["val_acc"], "epoch_time": epoch_time,
        "epochs_to_88": first_88,
        "dead_relu_start": sum(dead_start) / len(dead_start),
        # after a NaN run every output fails "> 0", which would fake "100% dead"
        "dead_relu_end": "" if diverged else sum(dead_end) / len(dead_end),
        "dead_relu_end_per_layer": "" if diverged else " ".join(f"{d:.3f}" for d in dead_end),
        "test_loss": test_loss, "test_acc": test_acc,
    })


if __name__ == "__main__":
    main()
