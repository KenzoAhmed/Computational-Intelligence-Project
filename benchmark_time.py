"""E6: fair timing and memory cost of every optimizer (SiLU VERSION of the network).

Instead of timing runs that happened one after another (where the laptop GPU
slowly heats up), this times ONE epoch per optimizer in turn, round-robin,
repeated ROUNDS times. Any slow drift then affects all optimizers equally.

Also measures the exact memory each optimizer keeps between steps
(its "state", e.g. Adam's m and v buffers).

Usage:   python benchmark_time.py        -> results/e6_timing.csv
"""

import csv
import os
import statistics
import time

import torch

import train

ROUNDS = 5   # timed rounds per optimizer (plus one warm-up round that is not counted)


def state_megabytes(optimizer):
    """Memory of the optimizer's own buffers, in MB."""
    total = 0
    for buffers in optimizer.state.values():          # one entry per weight tensor
        for value in buffers.values():
            if torch.is_tensor(value):
                total += value.numel() * value.element_size()
    return total / 2**20


def time_one_epoch(model, optimizer, data, batch_size):
    """Seconds for one training epoch (same shuffle order every time)."""
    generator = torch.Generator().manual_seed(0)
    train.sync()
    start = time.perf_counter()
    train.train_one_epoch(model, optimizer, data, batch_size, generator, 1, [])
    train.sync()
    return time.perf_counter() - start


def main():
    train.EVALS_PER_EPOCH = 1    # no extra validation inside the epoch: time training only
    data = train.load_data()
    rows = []
    for batch_size in [128, 32]:
        times = {name: [] for name in train.OPTIMIZERS}
        memory = {}
        for round_number in range(ROUNDS + 1):        # round 0 = warm-up
            for name in train.OPTIMIZERS:
                model = train.get_initial_model(0)
                # lr does not change the amount of computation, so one small lr for all
                optimizer = train.get_optimizer(name, model.parameters(), lr=1e-3, momentum=0.9)
                seconds = time_one_epoch(model, optimizer, data, batch_size)
                if round_number > 0:
                    times[name].append(seconds)
                memory[name] = state_megabytes(optimizer)

        for name in train.OPTIMIZERS:
            rows.append({"optimizer": name, "batch_size": batch_size,
                         "mean_s": statistics.mean(times[name]),
                         "std_s": statistics.stdev(times[name]),
                         "state_mb": memory[name]})
            print(f"bs={batch_size:4d} {name:9s} {rows[-1]['mean_s']:.3f}s "
                  f"± {rows[-1]['std_s']:.3f}  state {memory[name]:.2f} MB")

    with open(os.path.join(train.RESULTS_DIR, "e6_timing.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
