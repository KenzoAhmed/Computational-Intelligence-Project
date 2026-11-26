"""Is SiLU slower than ReLU? Times one epoch of each, interleaved (round-robin),
in the same session, so GPU heat and background load affect both equally.
(Comparing against the old ReLU timing from another day would not be fair.)

Usage:   python benchmark_activation.py   -> results/activation_timing.csv
"""

import csv
import os
import statistics
import time

import torch
import torch.nn as nn

import train

ROUNDS = 5   # timed rounds (plus one warm-up round that is not counted)


def make_model(activation):
    """The seed-0 starting model, with every SiLU swapped for `activation`."""
    model = train.get_initial_model(0)
    for container in [model.block1, model.block2, model.classifier]:
        for i, layer in enumerate(container):
            if isinstance(layer, nn.SiLU):
                container[i] = activation()
    return model


def main():
    train.EVALS_PER_EPOCH = 1    # time training only
    data = train.load_data()
    rows = []
    for batch_size in [128, 32]:
        variants = [(opt, act) for opt in ["sgd", "adam"] for act in ["relu", "silu"]]
        times = {v: [] for v in variants}
        for round_number in range(ROUNDS + 1):        # round 0 = warm-up
            for opt, act in variants:
                model = make_model(nn.ReLU if act == "relu" else nn.SiLU)
                optimizer = train.get_optimizer(opt, model.parameters(), lr=1e-3, momentum=0.9)
                generator = torch.Generator().manual_seed(0)
                train.sync()
                start = time.perf_counter()
                train.train_one_epoch(model, optimizer, data, batch_size, generator, 1, [])
                train.sync()
                if round_number > 0:
                    times[(opt, act)].append(time.perf_counter() - start)
        for opt, act in variants:
            rows.append({"optimizer": opt, "activation": act, "batch_size": batch_size,
                         "mean_s": statistics.mean(times[(opt, act)]),
                         "std_s": statistics.stdev(times[(opt, act)])})
            print(f"bs={batch_size:4d} {opt:5s} {act:5s} {rows[-1]['mean_s']:.3f}s "
                  f"± {rows[-1]['std_s']:.3f}")

    with open(os.path.join(train.RESULTS_DIR, "activation_timing.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
