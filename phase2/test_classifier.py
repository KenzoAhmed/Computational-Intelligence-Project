"""Part A, final step: the ONLY script that uses the test set for classification.

Compares three models (3 seeds each), using the weights saved by classify.py:
    1. the Milestone 1 CNN with its Milestone 1 settings
    2. the same CNN with the new training settings (the control, A8)
    3. the chosen network with the new training settings
No training happens here.

Usage:   python phase2/test_classifier.py    (after classify.py)
Writes:  phase2/results/classify_test.csv        accuracy, precision, recall, F1 per run
         phase2/results/classify_per_class.csv   the same per clothing class
         phase2/figures/a_*.png
"""

import json
import os

import matplotlib
matplotlib.use("Agg")                  # draw to files, no window
import matplotlib.pyplot as plt
import pandas as pd
import torch

import classify
import train                           # classify.py already made this importable
from classify import MILESTONE_1

FIG_DIR = os.path.join(classify.HERE, "figures")
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

CURVES = {"train_loss": "training loss", "val_loss": "validation loss",
          "train_acc": "training accuracy", "val_acc": "validation accuracy"}


@torch.no_grad()
def predict(settings, seed, X):
    """Load the saved weights and return the predicted class of every image."""
    model = classify.NETWORKS[settings["network"]](classify.ACTIVATIONS[settings["act"]])
    path = os.path.join(classify.MODELS_DIR, classify.run_name(**settings, seed=seed) + ".pt")
    model.load_state_dict(torch.load(path))
    model.to(train.DEVICE).eval()
    return torch.cat([model(images).argmax(dim=1) for images in X.split(1000)])


def confusion_matrix(y, predicted):
    """matrix[true class][predicted class] = number of images."""
    matrix = torch.zeros(10, 10)
    for true, guess in zip(y.tolist(), predicted.tolist()):
        matrix[true][guess] += 1
    return matrix


def class_scores(matrix):
    """Precision, recall and F1 of each class, from the confusion matrix."""
    correct = matrix.diag()
    precision = correct / matrix.sum(dim=0)    # of all images CALLED shirt, how many are shirts?
    recall = correct / matrix.sum(dim=1)       # of all REAL shirts, how many did we find?
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close(fig)


def plot_confusion(matrices, titles):
    fig, axes = plt.subplots(1, len(matrices), figsize=(7.5 * len(matrices), 7), squeeze=False)
    for ax, matrix, title in zip(axes[0], matrices, titles):
        ax.imshow(matrix, cmap="Blues")
        for i in range(10):
            for j in range(10):
                ax.text(j, i, f"{matrix[i][j]:.0f}", ha="center", va="center",
                        color="white" if matrix[i][j] > 500 else "black", fontsize=8)
        ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(10), CLASSES)
        ax.set_xlabel("predicted class")
        ax.set_ylabel("true class")
        ax.set_title(title)
    save(fig, "a_confusion.png")


def plot_mistakes(X, y, predicted):
    """The first 20 test images that the chosen network got wrong."""
    wrong = (predicted != y).nonzero().flatten()[:20]
    fig, axes = plt.subplots(2, 10, figsize=(15, 4))
    for ax, i in zip(axes.flatten(), wrong):
        ax.imshow(X[i, 0].cpu(), cmap="gray")
        ax.set_title(f"{CLASSES[y[i]]}\n-> {CLASSES[predicted[i]]}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Mistakes of the chosen network (true -> predicted)")
    save(fig, "a_mistakes.png")


def plot_curves(models, title, filename):
    """Loss and accuracy at every epoch (mean of 3 seeds). models = {label: settings}."""
    fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
    for label, settings in models.items():
        names = [classify.run_name(**settings, seed=s) for s in classify.SEEDS]
        curves = pd.concat([pd.read_csv(os.path.join(classify.RESULTS_DIR, "classify", n + ".csv"))
                            for n in names])
        mean = curves.groupby("epoch").mean()  # average the 3 seeds at each epoch
        for ax, (column, name) in zip(axes, CURVES.items()):
            ax.plot(mean.index, mean[column], label=label)
            ax.set_xlabel("epoch")
            ax.set_ylabel(name)
            ax.set_xticks(range(0, len(mean) + 1, 5))
    axes[0].legend()
    fig.suptitle(title + " (mean of 3 seeds)")
    save(fig, filename)


def plot_optimizers(chosen):
    """A7: each optimizer at each learning rate (mean of 3 seeds, bars = lowest and highest)."""
    runs = pd.read_csv(os.path.join(classify.RESULTS_DIR, "classify_runs.csv"))
    for key in ["network", "act", "dropout", "shift", "schedule"]:
        runs = runs[runs[key] == chosen[key]]  # keep only the runs of step A7
    fig, ax = plt.subplots(figsize=(8, 5))
    for optimizer in classify.OPTIMIZERS:
        accs = runs[runs["optimizer"] == optimizer].groupby("lr")["best_val_acc"]
        mean = accs.mean()
        ax.errorbar(mean.index, mean, yerr=[mean - accs.min(), accs.max() - mean],
                    marker="o", capsize=4, label=optimizer)
    ax.set_xscale("log")
    ax.set_xlabel("learning rate (log scale)")
    ax.set_ylabel("best validation accuracy")
    ax.set_title("A7: three optimizers, 40 epochs with decreasing learning rate")
    ax.legend()
    save(fig, "a_optimizers.png")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(os.path.join(classify.RESULTS_DIR, "chosen.json")) as f:
        chosen = json.load(f)
    with open(os.path.join(classify.RESULTS_DIR, "control.json")) as f:
        control = json.load(f)
    X, y = train.load_data()["test"]

    models = {"Milestone 1 CNN": MILESTONE_1, "Milestone 1 CNN, new training": control,
              "Chosen network": chosen}
    rows, per_class, matrices, titles = [], [], [], []
    for label, settings in models.items():
        total = torch.zeros(10, 10)
        for seed in classify.SEEDS:
            predicted = predict(settings, seed, X)
            matrix = confusion_matrix(y, predicted)
            precision, recall, f1 = class_scores(matrix)
            rows.append({"model": label, "seed": seed,
                         "accuracy": (matrix.diag().sum() / matrix.sum()).item(),
                         "precision": precision.mean().item(),
                         "recall": recall.mean().item(), "f1": f1.mean().item()})
            total += matrix
            if label == "Chosen network" and seed == 0:
                plot_mistakes(X, y, predicted)
        precision, recall, f1 = class_scores(total)      # all 3 seeds together
        for i, name in enumerate(CLASSES):
            per_class.append({"model": label, "class": name, "precision": precision[i].item(),
                              "recall": recall[i].item(), "f1": f1[i].item()})
        matrices.append(total / len(classify.SEEDS))
        titles.append(f"{label} (test set, mean of 3 seeds)")

    plot_confusion(matrices, titles)
    plot_curves({network: {**MILESTONE_1, "network": network} for network in classify.NETWORKS},
                "A1: five networks, same settings", "a_networks.png")
    plot_curves(models, "The three final models", "a_training.png")
    plot_optimizers(chosen)
    test = pd.DataFrame(rows)
    test.to_csv(os.path.join(classify.RESULTS_DIR, "classify_test.csv"), index=False)
    pd.DataFrame(per_class).to_csv(
        os.path.join(classify.RESULTS_DIR, "classify_per_class.csv"), index=False)
    print("chosen settings:", chosen)
    print(test.round(4).to_string(index=False))
    print(test.groupby("model").agg(["mean", "std"]).drop(columns="seed").round(4).to_string())
    print(pd.DataFrame(per_class).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
