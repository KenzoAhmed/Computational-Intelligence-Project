"""Turn the results CSVs into figures (figures/*.png) and summary tables.

Usage:
    python plot.py      (after `python run_experiments.py all`)

Prints one table per experiment and saves the E2 table to results/e2_table.csv.
"""

import os

import matplotlib
matplotlib.use("Agg")                    # write PNG files, don't open windows
import matplotlib.pyplot as plt
import pandas as pd

from run_experiments import best_lr
from train import OPTIMIZERS, RESULTS_DIR, ROOT, make_run_name

FIG_DIR = os.path.join(ROOT, "figures")
LRS = [0.1, 0.01, 0.001, 0.0001]
TARGET_ACC = 0.88   # "convergence speed" = first epoch where val acc >= 88%

# One fixed colour per optimizer, the same in every figure.
COLORS = dict(zip(OPTIMIZERS, ["#257de0", "#f47230", "#00b894", "#f2a600",
                               "#ee7fac", "#008a17", "#6a4ce2"]))
# Clearly different colours for the levels of one setting (lr, beta, batch size).
SHADES = ["#f47230", "#00b894", "#257de0", "#6a4ce2"]
# Dashed lines for the optimizers whose curves sit on top of a twin.
DASHED = {"nesterov", "adamw"}

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 2,
                     "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ helpers
def load(optimizer, lr, momentum=0.9, batch_size=128, epochs=20, seed=0):
    """Per-epoch results of one run as a table (DataFrame)."""
    name = make_run_name(optimizer, lr, momentum, batch_size, epochs, seed)
    return pd.read_csv(os.path.join(RESULTS_DIR, f"{name}.csv"))


def epochs_to_target(curve):
    """First epoch with val acc >= TARGET_ACC (None if never reached)."""
    hits = curve[curve["val_acc"] >= TARGET_ACC]
    return int(hits["epoch"].iloc[0]) if len(hits) else None


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close(fig)
    print(f"saved figures/{filename}")


# ---------------------------------------------------------------------- E1
def plot_e1(summary):
    e1 = summary[(summary["epochs"] == 15) & (summary["batch_size"] == 128)
                 & (summary["seed"] == 0)
                 & (summary["momentum"].isna() | (summary["momentum"] == 0.9))]

    # Figure 1: best validation accuracy vs learning rate
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for opt in OPTIMIZERS:
        rows = e1[e1["optimizer"] == opt].sort_values("lr")
        ax.plot(rows["lr"], rows["best_val_acc"], "--" if opt in DASHED else "-",
                marker="o", markersize=7, color=COLORS[opt], label=opt)
        nan_runs = rows[rows["diverged"]]                                # loss became NaN
        stuck = rows[~rows["diverged"] & (rows["best_val_acc"] < 0.2)]   # finite but at chance
        ax.scatter(nan_runs["lr"], nan_runs["best_val_acc"], marker="x", s=140,
                   color=COLORS[opt], zorder=3)
        ax.scatter(stuck["lr"], stuck["best_val_acc"], marker="s", s=110,
                   facecolors="white", edgecolors=COLORS[opt], linewidths=2, zorder=3)
    ax.axhline(0.1, color="gray", linestyle=":", linewidth=1.5)
    ax.text(1.2e-4, 0.12, "chance level (10%)", color="gray")
    ax.set_xscale("log")
    ax.set_xlabel("learning rate (log scale)")
    ax.set_ylabel("best validation accuracy")
    ax.set_title("E1: sensitivity to learning rate (15 epochs)\n"
                 "x = loss became NaN, □ = stuck at chance (finite loss)")
    ax.legend(ncol=2, loc="center left")
    save(fig, "e1_lr_sensitivity.png")

    # Figure 2: validation loss curves, one small plot per optimizer
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharey=True)
    for ax, opt in zip(axes.flat, OPTIMIZERS):
        for lr, shade in zip(LRS, SHADES):
            curve = load(opt, lr, epochs=15)
            ax.plot(curve["epoch"], curve["val_loss"], color=shade, label=f"lr={lr}")
        ax.set_title(opt)
        ax.set_ylim(0, 2.5)
        ax.set_xlabel("epoch")
    axes[0, 0].set_ylabel("validation loss")
    axes[1, 0].set_ylabel("validation loss")
    axes.flat[-1].axis("off")
    axes[0, 0].legend()
    fig.suptitle("E1: validation loss for each learning rate (missing lines = diverged)")
    save(fig, "e1_curves.png")

    table = e1.pivot(index="optimizer", columns="lr", values="best_val_acc")
    print("\nE1 best val acc (rows = optimizer, columns = lr):")
    print(table.reindex(OPTIMIZERS).round(4).to_string())
    print("diverged:", ", ".join(e1[e1["diverged"]]["run"]) or "none")


# ---------------------------------------------------------------- E2 + E6
def plot_e2():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    table = []
    for opt in OPTIMIZERS:
        lr = best_lr(opt)
        curves = [load(opt, lr, epochs=20, seed=s) for s in [0, 1, 2]]
        both = pd.concat(curves)
        mean = both.groupby("epoch").mean()
        low, high = both.groupby("epoch").min(), both.groupby("epoch").max()
        for ax, col in zip(axes, ["train_loss", "val_loss", "val_acc"]):
            ax.plot(mean.index, mean[col], color=COLORS[opt], label=f"{opt} (lr={lr})")
            ax.fill_between(mean.index, low[col], high[col], color=COLORS[opt], alpha=0.15)

        runs = pd.read_csv(os.path.join(RESULTS_DIR, "summary.csv"))
        runs = runs[runs["run"].isin(
            [make_run_name(opt, lr, 0.9, 128, 20, s) for s in [0, 1, 2]])]
        reach = [epochs_to_target(c) for c in curves]
        table.append({
            "optimizer": opt, "lr": lr,
            "best_val_acc_mean": runs["best_val_acc"].mean(),
            "best_val_acc_std": runs["best_val_acc"].std(),
            "final_train_loss": runs["final_train_loss"].mean(),
            "final_val_loss": runs["final_val_loss"].mean(),
            "min_val_loss": mean["val_loss"].min(),
            f"epochs_to_{int(TARGET_ACC * 100)}pct": (
                sum(reach) / 3 if None not in reach else None),
            "epoch_time_s": runs["epoch_time"].mean(),
            "test_acc_mean": runs["test_acc"].mean(),
            "test_acc_std": runs["test_acc"].std(),
        })

    for ax, ylabel in zip(axes, ["training loss", "validation loss", "validation accuracy"]):
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
    axes[0].set_ylim(0, 1.0)
    axes[1].set_ylim(0.15, 1.0)
    axes[2].set_ylim(0.80, 0.95)
    axes[0].legend()
    fig.suptitle("E2: all optimizers at their best learning rate "
                 "(line = mean of 3 seeds, band = min to max)")
    save(fig, "e2_curves.png")

    table = pd.DataFrame(table)
    table.to_csv(os.path.join(RESULTS_DIR, "e2_table.csv"), index=False)
    print("\nE2 summary (means over 3 seeds):")
    print(table.round(4).to_string(index=False))


# ---------------------------------------------------------------------- E6
def plot_e6():
    """Uses results/e6_timing.csv from benchmark_time.py (round-robin timing)."""
    timing = pd.read_csv(os.path.join(RESULTS_DIR, "e6_timing.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    print("\nE6 cost (round-robin, 5 rounds):")
    for ax, bs in zip(axes, [128, 32]):
        rows = timing[timing["batch_size"] == bs]
        sgd_time = rows[rows["optimizer"] == "sgd"]["mean_s"].iloc[0]
        ax.bar(rows["optimizer"], rows["mean_s"], yerr=rows["std_s"], capsize=4,
               color=[COLORS[o] for o in rows["optimizer"]])
        ax.set_ylim(sgd_time * 0.9, rows["mean_s"].max() * 1.05)   # zoomed: differences are small
        ax.set_ylabel("seconds per epoch (mean ± std)")
        ax.set_title(f"batch size {bs}  (y-axis zoomed, does not start at 0)")
        for _, r in rows.iterrows():
            print(f"  bs={bs:4d} {r['optimizer']:9s} {r['mean_s']:.3f}s "
                  f"({(r['mean_s'] / sgd_time - 1) * 100:+.1f}% vs sgd)  "
                  f"state {r['state_mb']:.2f} MB")
    fig.suptitle("E6: time per epoch for each optimizer (RTX 5070 laptop GPU)")
    save(fig, "e6_time.png")


# ---------------------------------------------------------------------- E3
def plot_e3():
    lr = best_lr("momentum")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    print(f"\nE3 momentum (lr={lr}, 20 epochs):")
    for opt, style in [("momentum", "-"), ("nesterov", "--")]:
        for beta, shade in zip([0.0, 0.5, 0.9, 0.99], SHADES):
            if opt == "nesterov" and beta == 0.0:
                continue                 # same as plain SGD (momentum beta=0)
            curve = load(opt, lr, momentum=beta)
            axes[0].plot(curve["epoch"], curve["train_loss"], style, color=shade,
                         label=f"{opt} β={beta}")
            axes[1].plot(curve["epoch"], curve["val_acc"], style, color=shade)
            print(f"  {opt:9s} beta={beta:<5} best val acc {curve['val_acc'].max():.4f}  "
                  f"final train loss {curve['train_loss'].iloc[-1]:.4f}  "
                  f"epochs to 88%: {epochs_to_target(curve)}")
    axes[0].set_ylabel("training loss")
    axes[0].set_ylim(0, 1.0)
    axes[1].set_ylabel("validation accuracy")
    axes[1].set_ylim(0.80, 0.95)
    for ax in axes:
        ax.set_xlabel("epoch")
    axes[0].legend(ncol=2)
    fig.suptitle(f"E3: effect of momentum β (lr={lr}; solid = momentum, dashed = Nesterov)")
    save(fig, "e3_momentum.png")


# ---------------------------------------------------------------------- E4
def plot_e4():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    print("\nE4 batch size (20 epochs):")
    for opt, style in [("momentum", "-"), ("adam", "--")]:
        lr = best_lr(opt)
        for bs, shade in zip([32, 128, 512], SHADES[1:]):
            curve = load(opt, lr, batch_size=bs)
            seconds = curve["epoch_time"].cumsum()
            label = f"{opt} bs={bs}"
            axes[0].plot(curve["epoch"], curve["val_loss"], style, color=shade, label=label)
            axes[1].plot(seconds, curve["val_loss"], style, color=shade)
            print(f"  {label:15s} lr={lr:<7} best val acc {curve['val_acc'].max():.4f}  "
                  f"min val loss {curve['val_loss'].min():.4f}  "
                  f"time/epoch {curve['epoch_time'].iloc[2:].median():.2f}s")
    axes[0].set_xlabel("epoch")
    axes[1].set_xlabel("training time (seconds)")
    for ax in axes:
        ax.set_ylabel("validation loss")
        ax.set_ylim(0.15, 1.0)
    axes[0].legend(ncol=2)
    fig.suptitle("E4: effect of batch size (solid = momentum, dashed = Adam)")
    save(fig, "e4_batch.png")


# ---------------------------------------------------------------------- E5
def plot_e5():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    runs = pd.read_csv(os.path.join(RESULTS_DIR, "summary.csv"))
    print("\nE5 long training (50 epochs):")
    for opt in ["momentum", "adam"]:
        lr = best_lr(opt)
        curve = load(opt, lr, epochs=50)
        axes[0].plot(curve["epoch"], curve["train_loss"], color=COLORS[opt],
                     label=f"{opt} train")
        axes[0].plot(curve["epoch"], curve["val_loss"], "--", color=COLORS[opt],
                     label=f"{opt} validation")
        axes[1].plot(curve["epoch"], curve["val_acc"], color=COLORS[opt], label=opt)
        best = curve.loc[curve["val_loss"].idxmin()]
        test = runs[runs["run"] == make_run_name(opt, lr, 0.9, 128, 50, 0)]["test_acc"]
        print(f"  {opt:9s} lr={lr:<7} lowest val loss {best['val_loss']:.4f} at epoch "
              f"{int(best['epoch'])}, final val loss {curve['val_loss'].iloc[-1]:.4f}, "
              f"final train loss {curve['train_loss'].iloc[-1]:.4f}, "
              f"best val acc {curve['val_acc'].max():.4f}, test acc {test.iloc[0]:.4f}")
    axes[0].set_ylabel("loss")
    axes[0].set_ylim(0, 1.0)
    axes[1].set_ylabel("validation accuracy")
    axes[1].set_ylim(0.80, 0.95)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    fig.suptitle("E5: 50 epochs, SGD+momentum vs Adam (overfitting)")
    save(fig, "e5_long.png")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    summary = pd.read_csv(os.path.join(RESULTS_DIR, "summary.csv"))
    plot_e1(summary)
    plot_e2()
    plot_e6()
    plot_e3()
    plot_e4()
    plot_e5()
