"""Part A: find a better clothing classifier than the Milestone 1 CNN.

One function, train_classifier(...), does ALL the training. Every trial is a
call to it with different settings. We change one setting at a time, keep the
winner, and move on to the next setting:

    A1 network -> A2 activation -> A3 learning rate -> A4 dropout -> A5 image shifts
    -> A6 training schedule -> A7 optimizer
    A8 control: the old Milestone 1 CNN with the new training settings

Every trial is run with 3 seeds and judged on VALIDATION accuracy only.
The test set is never used here (see test_classifier.py).

Usage:   python phase2/classify.py        (about 2.5 hours on the GPU)
         Runs already listed in classify_runs.csv are not trained again.
Writes:  phase2/results/classify/*.csv    one row per epoch, for every run
         phase2/results/classify_runs.csv one row per run
         phase2/results/chosen.json       the winning settings
         phase2/results/control.json      the settings of the control (A8)
         phase2/saved_models/*.pt         the best weights of every run
"""

import json
import os
import sys

import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))      # so we can import Milestone 1's train.py
import train
from models import MLP, CNN, CNN_BatchNorm, DeepCNN, GapCNN

RESULTS_DIR = os.path.join(HERE, "results")
MODELS_DIR = os.path.join(HERE, "saved_models")

NETWORKS = {"MLP": MLP, "CNN": CNN, "CNN_BatchNorm": CNN_BatchNorm,
            "DeepCNN": DeepCNN, "GapCNN": GapCNN}
ACTIVATIONS = {"SiLU": nn.SiLU, "GELU": nn.GELU}
# The optimizers compared in A7, and the 4 learning rates tried for each one.
OPTIMIZERS = {"Adam": [0.001, 0.003, 0.01, 0.03], "NAdam": [0.001, 0.003, 0.01, 0.03],
              "Momentum": [0.01, 0.03, 0.1, 0.3]}

# How long to train, and whether the learning rate slowly decreases to almost 0.
SCHEDULES = {"20_constant": (20, False), "20_decay": (20, True),
             "40_constant": (40, False), "40_decay": (40, True)}

# The Milestone 1 network and settings: our starting point, and the baseline to beat.
MILESTONE_1 = {"network": "CNN", "act": "SiLU", "lr": 0.001, "dropout": 0.3, "shift": False,
               "schedule": "20_constant", "optimizer": "Adam"}

BATCH_SIZE = 128     # same as Milestone 1
SEEDS = [0, 1, 2]
MARGIN = 0.003       # differences below 0.3% accuracy count as "no clear winner"


def shift_images(X):
    """Move every image by up to 2 pixels in a random direction (augmentation).
    Pad 2 black pixels on each side, then cut a random 28x28 window."""
    black = X.min().item()                     # black is not 0 after standardizing
    padded = nn.functional.pad(X, (2, 2, 2, 2), value=black)      # 32x32
    corners = torch.randint(0, 5, (len(X), 2)).tolist()           # 0..4 for each image
    shifted = []
    for image, (top, left) in zip(padded, corners):
        shifted.append(image[:, top:top + 28, left:left + 28])
    return torch.stack(shifted)


def run_name(network, act, lr, dropout, shift, schedule, optimizer, seed):
    return f"{network}_{act}_lr{lr}_drop{dropout}_shift{shift}_{schedule}_{optimizer}_s{seed}"


def train_classifier(data, network, act, lr, dropout, shift, schedule, optimizer, seed):
    """Train one network with one group of settings. Returns one row of results."""
    name = run_name(network, act, lr, dropout, shift, schedule, optimizer, seed)
    epochs, decay = SCHEDULES[schedule]
    train.set_seed(seed)                       # same seed -> same starting weights
    model = NETWORKS[network](ACTIVATIONS[act], dropout).to(train.DEVICE)
    if optimizer == "Adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    if optimizer == "NAdam":                   # Adam + Nesterov's look-ahead
        opt = torch.optim.NAdam(model.parameters(), lr=lr)
    if optimizer == "Momentum":                # SGD with momentum
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    # Cosine decay: the learning rate follows half a cosine wave from lr down to almost 0.
    # Big steps first (learn fast), tiny steps at the end (settle down).
    lr_decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()            # includes the softmax
    X, y = data["train"]
    # The shuffle has its own random generator, so changing the dropout
    # does not change the order of the images.
    shuffle_gen = torch.Generator().manual_seed(seed)

    curve, best_acc, best_epoch = [], 0.0, 0
    for epoch in range(1, epochs + 1):
        model.train()                          # dropout ON, BatchNorm uses the batch
        order = torch.randperm(len(X), generator=shuffle_gen).to(train.DEVICE)
        for batch in order.split(BATCH_SIZE):
            images = shift_images(X[batch]) if shift else X[batch]
            loss = loss_fn(model(images), y[batch])   # forward pass + how wrong are we?
            opt.zero_grad()                    # clear old gradients
            loss.backward()                    # compute new gradients
            opt.step()                         # update the weights
        if decay:
            lr_decay.step()                    # a slightly smaller learning rate next epoch

        train_loss, train_acc = train.evaluate(model, X, y)
        val_loss, val_acc = train.evaluate(model, *data["val"])
        curve.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                      "val_loss": val_loss, "val_acc": val_acc})
        if val_acc > best_acc:                 # keep the weights of the best epoch
            best_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, name + ".pt"))

    train.write_csv(os.path.join(RESULTS_DIR, "classify", name + ".csv"), curve)
    print(f"{name:75s} best val acc {best_acc:.4f} (epoch {best_epoch})", flush=True)
    return {"network": network, "act": act, "lr": lr, "dropout": dropout,
            "shift": shift, "schedule": schedule, "optimizer": optimizer, "seed": seed,
            "params": sum(p.numel() for p in model.parameters()),
            "best_val_acc": best_acc, "best_epoch": best_epoch,
            "final_train_acc": train_acc, "final_val_acc": val_acc,
            "final_val_loss": val_loss}


def try_values(data, runs, settings, key, values):
    """Try each value of ONE setting, with all the others fixed (3 seeds each).
    Returns {value: mean best validation accuracy}."""
    means = {}
    for value in values:
        trial = {**settings, key: value}       # copy the settings, change only `key`
        accs = []
        for seed in SEEDS:
            name = run_name(**trial, seed=seed)
            if name not in runs:               # the current winner was already trained
                runs[name] = train_classifier(data, **trial, seed=seed)
            accs.append(runs[name]["best_val_acc"])
        means[value] = sum(accs) / len(accs)
        print(f"   -> {key}={value}: mean {means[value]:.4f}", flush=True)
    train.write_csv(os.path.join(RESULTS_DIR, "classify_runs.csv"), list(runs.values()))
    return means


def choose_network(means, runs):
    """Among the networks within MARGIN of the best one, take the smallest."""
    params = {row["network"]: row["params"] for row in runs.values()}
    good = [n for n in means if means[n] >= max(means.values()) - MARGIN]
    return min(good, key=lambda n: params[n])


def choose_value(means, current):
    """Keep the current value unless another one is better by at least MARGIN."""
    best = max(means, key=means.get)
    return best if means[best] - means[current] >= MARGIN else current


def load_finished_runs():
    """Results of earlier runs, so that restarting does not train them again."""
    path = os.path.join(RESULTS_DIR, "classify_runs.csv")
    runs = {}
    if os.path.exists(path):
        for row in pd.read_csv(path).to_dict("records"):
            name = run_name(**{key: row[key] for key in MILESTONE_1}, seed=row["seed"])
            runs[name] = row
    return runs


def main():
    os.makedirs(os.path.join(RESULTS_DIR, "classify"), exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    data = train.load_data()
    runs = load_finished_runs()
    settings = dict(MILESTONE_1)               # a copy: our starting point

    print("A1: network")
    means = try_values(data, runs, settings, "network", list(NETWORKS))
    settings["network"] = choose_network(means, runs)
    print("CHOSEN:", settings["network"])

    for title, key, values in [("A2: activation", "act", ["SiLU", "GELU"]),
                               ("A3: learning rate", "lr", [0.0003, 0.001, 0.003, 0.01]),
                               ("A4: dropout", "dropout", [0.0, 0.3, 0.5]),
                               ("A5: image shifts", "shift", [False, True]),
                               ("A6: schedule", "schedule", list(SCHEDULES))]:
        print(title)
        means = try_values(data, runs, settings, key, values)
        settings[key] = choose_value(means, settings[key])
        print("CHOSEN:", settings[key], flush=True)

    # A7: each optimizer gets its own search over 4 learning rates, to be fair.
    print("A7: optimizer")
    best_acc, best_lr = {}, {}
    for optimizer, rates in OPTIMIZERS.items():
        means = try_values(data, runs, {**settings, "optimizer": optimizer}, "lr", rates)
        best_lr[optimizer] = max(means, key=means.get)
        best_acc[optimizer] = means[best_lr[optimizer]]
        print(f"   {optimizer}: best lr {best_lr[optimizer]}, mean {best_acc[optimizer]:.4f}")
    settings["optimizer"] = choose_value(best_acc, "Adam")
    settings["lr"] = best_lr[settings["optimizer"]]
    print("CHOSEN:", settings["optimizer"], settings["lr"])

    with open(os.path.join(RESULTS_DIR, "chosen.json"), "w") as f:
        json.dump(settings, f, indent=2)
    print("final settings:", settings)

    # A8: is the gain from the new network, or from the new training settings?
    # Train the OLD network with the new settings. This is a check, it chooses nothing
    # (except the learning rate that suits the old network best, to be fair to it).
    print("A8: control, the Milestone 1 CNN with the new settings")
    control = {**settings, "network": "CNN"}
    means = try_values(data, runs, control, "lr", [0.0003, 0.001, 0.003, 0.01, 0.03])
    control["lr"] = max(means, key=means.get)
    with open(os.path.join(RESULTS_DIR, "control.json"), "w") as f:
        json.dump(control, f, indent=2)
    print("control settings:", control)


if __name__ == "__main__":
    main()
