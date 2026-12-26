"""Part A: seconds per training epoch of each network.

Uses Milestone 1's timing function. The networks take turns (round-robin), so
GPU heat affects them all equally. Run it when nothing else uses the GPU.

Usage:   python phase2/benchmark_networks.py  -> phase2/results/network_timing.csv
"""

import os
import statistics

import torch

import classify
import train                           # classify.py already made these importable
from benchmark_time import time_one_epoch

ROUNDS = 5


def main():
    train.EVALS_PER_EPOCH = 1          # time the training only
    data = train.load_data()
    times = {name: [] for name in classify.NETWORKS}
    for round_number in range(ROUNDS + 1):             # round 0 = warm-up, not counted
        for name, network in classify.NETWORKS.items():
            train.set_seed(0)
            model = network().to(train.DEVICE)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            seconds = time_one_epoch(model, optimizer, data, classify.BATCH_SIZE)
            if round_number > 0:
                times[name].append(seconds)

    rows = [{"network": name, "mean_s": statistics.mean(t), "std_s": statistics.stdev(t)}
            for name, t in times.items()]
    train.write_csv(os.path.join(classify.RESULTS_DIR, "network_timing.csv"), rows)
    for row in rows:
        print(f"{row['network']:14s} {row['mean_s']:.2f} s ± {row['std_s']:.2f}")


if __name__ == "__main__":
    main()
