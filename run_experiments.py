"""Run a whole experiment with one command (SiLU VERSION: same experiments as the ReLU version).

Usage:
    python run_experiments.py e1      (or e2, e3, e4, e5)
    python run_experiments.py all     (everything, in order)

Runs that already have a results CSV are skipped, so if the script is
stopped halfway, running it again continues where it left off. The same
skip means a run shared by two experiments is only trained once.
"""

import csv
import os
import subprocess
import sys
import time

from train import OPTIMIZERS, RESULTS_DIR, ROOT, make_run_name


def run(optimizer, lr, momentum=0.9, batch_size=128, epochs=20, seed=0, test=False):
    """Run train.py once with these settings, unless it was already done."""
    name = make_run_name(optimizer, lr, momentum, batch_size, epochs, seed)
    if os.path.exists(os.path.join(RESULTS_DIR, f"{name}.csv")):
        print(f"skip (already done): {name}")
        return

    command = [sys.executable, os.path.join(ROOT, "train.py"),
               "--optimizer", optimizer, "--lr", str(lr), "--momentum", str(momentum),
               "--batch-size", str(batch_size), "--epochs", str(epochs),
               "--seed", str(seed)]
    if test:
        command.append("--test")
    subprocess.run(command, check=True)   # check=True: stop everything if a run crashes


SEEDS = [0, 1, 2]
SGD_EXTRA_LRS = [0.2, 0.5, 1.0]   # SGD's best lr (0.1) was at the edge of the grid


def e1():
    """E1: learning-rate sweep. 7 optimizers x 4 learning rates, 15 epochs = 28 runs,
    plus 3 larger learning rates for plain SGD = 31 runs."""
    for optimizer in OPTIMIZERS:
        for lr in [0.1, 0.01, 0.001, 0.0001]:
            run(optimizer, lr, epochs=15)
    for lr in SGD_EXTRA_LRS:
        run("sgd", lr, epochs=15)


def best_lr(optimizer):
    """The E1 learning rate that gave this optimizer its highest validation
    accuracy (chosen on VALIDATION data only, never test).
    Runs that diverged (NaN), or that peaked and then collapsed (final accuracy
    more than 2 points below their best), are not allowed to win."""
    with open(os.path.join(RESULTS_DIR, "summary.csv"), newline="") as f:
        e1_rows = [r for r in csv.DictReader(f)
                   if r["optimizer"] == optimizer and r["epochs"] == "15"
                   and r["batch_size"] == "128" and r["seed"] == "0"
                   and r["momentum"] in ("", "0.9") and r["diverged"] == "False"
                   and float(r["final_val_acc"]) >= float(r["best_val_acc"]) - 0.02]
    if not e1_rows:
        raise RuntimeError(f"no usable E1 run for {optimizer}: run e1 first")
    best = max(e1_rows, key=lambda r: float(r["best_val_acc"]))
    return float(best["lr"])


def e2():
    """E2: main comparison. Every optimizer at its best lr, 20 epochs, 3 seeds = 21 runs.
    These are final runs, so the test set is evaluated (--test)."""
    for optimizer in OPTIMIZERS:
        lr = best_lr(optimizer)
        for seed in SEEDS:
            run(optimizer, lr, epochs=20, seed=seed, test=True)


def e3():
    """E3: momentum. Momentum with beta in {0, 0.5, 0.9, 0.99} and Nesterov with
    beta in {0.5, 0.9, 0.99}, all at Momentum's best lr so only beta changes.
    20 epochs, 3 seeds. (Nesterov with beta=0 IS plain SGD, which the momentum
    beta=0 run already covers; PyTorch refuses it.)"""
    lr = best_lr("momentum")
    for seed in SEEDS:
        for beta in [0.0, 0.5, 0.9, 0.99]:
            run("momentum", lr, momentum=beta, epochs=20, seed=seed)
        for beta in [0.5, 0.9, 0.99]:
            run("nesterov", lr, momentum=beta, epochs=20, seed=seed)


def e4():
    """E4: batch size. Momentum and Adam with batch size 32 / 128 / 512 at their
    best lr (lr is NOT rescaled, so only the batch size changes). 20 epochs, 3 seeds."""
    for seed in SEEDS:
        for optimizer in ["momentum", "adam"]:
            for batch_size in [32, 128, 512]:
                run(optimizer, best_lr(optimizer), batch_size=batch_size,
                    epochs=20, seed=seed)


def e5():
    """E5: long training. Momentum vs Adam at their best lr for 50 epochs, 3 seeds,
    to see overfitting and generalization."""
    for seed in SEEDS:
        for optimizer in ["momentum", "adam"]:
            run(optimizer, best_lr(optimizer), epochs=50, seed=seed, test=True)


def run_all():
    for experiment in [e1, e2, e3, e4, e5]:
        print(f"===== {experiment.__name__} =====", flush=True)
        experiment()


# E6 (computational cost) is measured separately by benchmark_time.py (round-robin).
EXPERIMENTS = {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "all": run_all}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXPERIMENTS:
        print("usage: python run_experiments.py", "|".join(EXPERIMENTS))
        sys.exit(1)
    start = time.time()
    EXPERIMENTS[sys.argv[1]]()
    print(f"finished {sys.argv[1]} in {(time.time() - start) / 60:.1f} min")
