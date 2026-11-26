"""Tests WHY our optimizers are slower than torch.optim (no training results, timing only).

Hypothesis: torch.optim updates all 10 weight tensors with a few combined
("foreach", multi-tensor) GPU operations, while our Python code launches
several small GPU operations per tensor. If that is the reason, then torch's
OWN slow path (foreach=False, which also loops over the tensors one by one)
should be about as slow as ours.

Times one epoch each, round-robin, 5 rounds (+1 warm-up), batch 128 and 32.
Usage:   python v2/benchmark_foreach.py   -> v2/results/foreach_timing.csv
"""

import csv
import os
import statistics
import time

import torch

import optimizers
import train

ROUNDS = 5
VARIANTS = {
    "torch Adam, foreach=True (default)": lambda p: torch.optim.Adam(p, lr=1e-3, foreach=True),
    "torch Adam, foreach=False (loop)": lambda p: torch.optim.Adam(p, lr=1e-3, foreach=False),
    "our Adam (loop)": lambda p: optimizers.Adam(p, lr=1e-3),
    "torch SGD, foreach=True (default)": lambda p: torch.optim.SGD(p, lr=1e-3, foreach=True),
    "torch SGD, foreach=False (loop)": lambda p: torch.optim.SGD(p, lr=1e-3, foreach=False),
    "our SGD (loop)": lambda p: optimizers.SGD(p, lr=1e-3),
}


def main():
    train.EVALS_PER_EPOCH = 1    # time training only
    data = train.load_data()
    rows = []
    for batch_size in [128, 32]:
        times = {name: [] for name in VARIANTS}
        for round_number in range(ROUNDS + 1):        # round 0 = warm-up
            for name, make in VARIANTS.items():
                model = train.get_initial_model(0)
                optimizer = make(model.parameters())
                generator = torch.Generator().manual_seed(0)
                train.sync()
                start = time.perf_counter()
                train.train_one_epoch(model, optimizer, data, batch_size, generator, 1, [])
                train.sync()
                if round_number > 0:
                    times[name].append(time.perf_counter() - start)
        for name in VARIANTS:
            rows.append({"variant": name, "batch_size": batch_size,
                         "mean_s": statistics.mean(times[name]),
                         "std_s": statistics.stdev(times[name])})
            print(f"bs={batch_size:4d} {name:36s} {rows[-1]['mean_s']:.3f}s "
                  f"± {rows[-1]['std_s']:.3f}")

    with open(os.path.join(train.RESULTS_DIR, "foreach_timing.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
