"""VERSION 2, E6: time and memory of OUR optimizers vs PyTorch's, measured fairly.

One epoch per (implementation, optimizer) in turn, round-robin, repeated
ROUNDS times, so slow drift (the laptop GPU heating up) affects all equally.
Also records the memory each optimizer keeps between steps.

Usage:   python v2/benchmark_time.py   -> v2/results/e6_timing.csv
"""

import csv
import os
import statistics
import time

import torch

import train

ROUNDS = 5   # timed rounds (plus one warm-up round that is not counted)
IMPLS = ["torch", "scratch"]


def state_megabytes(optimizer):
    """Memory of the optimizer's own buffers (tensors only), in MB."""
    total = 0
    for buffers in optimizer.state.values():
        for value in buffers.values():
            if torch.is_tensor(value):
                total += value.numel() * value.element_size()
    return total / 2**20


def main():
    train.EVALS_PER_EPOCH = 1    # no extra validation inside the epoch: time training only
    data = train.load_data()
    rows = []
    for batch_size in [128, 32]:
        times = {(impl, name): [] for impl in IMPLS for name in train.OPTIMIZERS}
        memory = {}
        for round_number in range(ROUNDS + 1):        # round 0 = warm-up
            for name in train.OPTIMIZERS:
                for impl in IMPLS:
                    model = train.get_initial_model(0)
                    optimizer = train.get_optimizer(name, model.parameters(), 1e-3, 0.9, impl)
                    generator = torch.Generator().manual_seed(0)
                    train.sync()
                    start = time.perf_counter()
                    train.train_one_epoch(model, optimizer, data, batch_size, generator, 1, [])
                    train.sync()
                    if round_number > 0:
                        times[(impl, name)].append(time.perf_counter() - start)
                    memory[(impl, name)] = state_megabytes(optimizer)

        for name in train.OPTIMIZERS:
            for impl in IMPLS:
                t = times[(impl, name)]
                rows.append({"impl": impl, "optimizer": name, "batch_size": batch_size,
                             "mean_s": statistics.mean(t), "std_s": statistics.stdev(t),
                             "state_mb": memory[(impl, name)]})
                print(f"bs={batch_size:4d} {name:9s} {impl:8s} {rows[-1]['mean_s']:.3f}s "
                      f"± {rows[-1]['std_s']:.3f}  state {rows[-1]['state_mb']:.2f} MB")

    os.makedirs(train.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(train.RESULTS_DIR, "e6_timing.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
