"""ReLU vs SiLU: compares the two versions of the network, experiment by experiment.

    ReLU results: results_relu/  (copied from the main branch, never re-run here)
    SiLU results: results/       (this branch)

Both versions use the same data split, the same saved starting weights
(init_weights/), the same optimizers, learning-rate grid, seeds and code.
The ONLY difference is the activation function.

Usage (after run_experiments.py all, benchmark_time.py, benchmark_activation.py, plot.py):
    python compare_activations.py
Writes results/relu_vs_silu_*.csv and figures/relu_vs_silu_*.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn

import run_experiments
import train
from plot import FIG_DIR, percent_of_all_units, save
from train import OPTIMIZERS, ROOT, make_run_name

DIRS = {"relu": os.path.join(ROOT, "results_relu"), "silu": os.path.join(ROOT, "results")}
COLORS = {"relu": "#257de0", "silu": "#f47230"}
SEEDS = run_experiments.SEEDS


def load_summary(version):
    summary = pd.read_csv(os.path.join(DIRS[version], "summary.csv"))
    # The ReLU version called the same measurement "dead_relu" (for ReLU,
    # "input always <= 0" and "output always 0" are exactly the same thing).
    return summary.rename(columns=lambda c: c.replace("dead_relu", "neg_input"))


def best_lr(version, optimizer):
    """The same learning-rate choice rule as run_experiments.py, on either folder.
    run_experiments.best_lr reads the folder name RESULTS_DIR when it is called,
    so we point that name at the ReLU or the SiLU folder first."""
    run_experiments.RESULTS_DIR = DIRS[version]
    return run_experiments.best_lr(optimizer)


def seed_runs(summary, optimizer, lr, momentum=0.9, batch_size=128, epochs=20):
    names = [make_run_name(optimizer, lr, momentum, batch_size, epochs, s) for s in SEEDS]
    return summary[summary["run"].isin(names)]


def write(table, filename):
    table.to_csv(os.path.join(DIRS["silu"], filename), index=False)
    print(f"\n{filename}:")
    print(table.to_string(index=False))


# ------------------------------------------------------------ starting point
def start_signal_size():
    """Size (root-mean-square) of what goes INTO each activation, at the start of
    training (seed 0 starting weights, 1000 validation images, CPU).
    Shows whether keeping Kaiming's "relu" setting is fine for SiLU."""
    train.DEVICE = "cpu"
    X = train.load_data()["val"][0][:1000]
    rows = []
    for version, activation in [("relu", nn.ReLU), ("silu", nn.SiLU)]:
        model = train.FashionCNN()
        model.load_state_dict(torch.load(os.path.join(train.INIT_DIR, "seed0.pt")))
        for container in [model.block1, model.block2, model.classifier]:
            for i, layer in enumerate(container):
                if isinstance(layer, nn.SiLU):
                    container[i] = activation()        # SiLU -> ReLU for the ReLU row
        sizes = []
        hooks = [m.register_forward_hook(lambda m, inp, out: sizes.append(
                     inp[0].pow(2).mean().sqrt().item()))
                 for m in model.modules() if isinstance(m, activation)]
        model.eval()
        with torch.no_grad():
            logits = model(X)
        for h in hooks:
            h.remove()
        rows.append({"version": version,
                     **{name: round(v, 3) for name, v in
                        zip(["conv1", "conv2", "conv3", "conv4", "fc"], sizes)},
                     "logits": round(logits.pow(2).mean().sqrt().item(), 3)})
    write(pd.DataFrame(rows), "relu_vs_silu_start_signal.csv")


# ---------------------------------------------------------------------- E1
def compare_e1(summaries):
    rows = []
    for version, summary in summaries.items():
        e1 = summary[(summary["epochs"] == 15) & (summary["batch_size"] == 128)
                     & (summary["seed"] == 0)
                     & (summary["momentum"].isna() | (summary["momentum"] == 0.9))]
        for _, r in e1.iterrows():
            collapsed = (not r["diverged"]) and (r["final_val_acc"] < 0.2 or
                                                 r["final_val_acc"] < r["best_val_acc"] - 0.02)
            rows.append({"version": version, "optimizer": r["optimizer"], "lr": r["lr"],
                         "best_val_acc": r["best_val_acc"], "final_val_acc": r["final_val_acc"],
                         "outcome": "NaN" if r["diverged"] else
                                    ("collapsed" if collapsed else "ok"),
                         "neg_input_pct_end": "" if r["diverged"] else
                                    round(percent_of_all_units(r["neg_input_end_per_layer"]), 1)})
    e1 = pd.DataFrame(rows)
    wide = e1.pivot_table(index=["optimizer", "lr"], columns="version",
                          values=["best_val_acc", "outcome", "neg_input_pct_end"],
                          aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    wide["best_val_acc_diff"] = (wide["best_val_acc_silu"] - wide["best_val_acc_relu"]).round(4)
    write(wide, "relu_vs_silu_e1.csv")

    # Figure: learning-rate sensitivity, one small plot per optimizer
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharey=True)
    for ax, opt in zip(axes.flat, OPTIMIZERS):
        for version, style in [("relu", "--"), ("silu", "-")]:
            rows = e1[(e1["version"] == version) & (e1["optimizer"] == opt)].sort_values("lr")
            ax.plot(rows["lr"], rows["best_val_acc"], style, marker="o",
                    color=COLORS[version], label=version)
            bad = rows[rows["outcome"] != "ok"]
            ax.scatter(bad["lr"], bad["best_val_acc"], marker="x", s=110,
                       color=COLORS[version], linewidths=2.5, zorder=3)
        ax.set_xscale("log")
        ax.set_title(opt)
        ax.set_xlabel("learning rate")
        ax.legend(fontsize=9)
    axes[0, 0].set_ylabel("best validation accuracy")
    axes[1, 0].set_ylabel("best validation accuracy")
    axes.flat[-1].axis("off")
    fig.suptitle("E1: ReLU (dashed) vs SiLU (solid), best validation accuracy per "
                 "learning rate (x = NaN or collapsed)")
    save(fig, "relu_vs_silu_e1.png")

    lrs = pd.DataFrame([{"optimizer": o, "best_lr_relu": best_lr("relu", o),
                         "best_lr_silu": best_lr("silu", o)} for o in OPTIMIZERS])
    write(lrs, "relu_vs_silu_chosen_lr.csv")


# ---------------------------------------------------------------------- E2
def compare_e2(summaries):
    rows = []
    for opt in OPTIMIZERS:
        row = {"optimizer": opt}
        for version, summary in summaries.items():
            runs = seed_runs(summary, opt, best_lr(version, opt))
            row[f"lr_{version}"] = best_lr(version, opt)
            row[f"test_mean_{version}"] = runs["test_acc"].mean()
            row[f"test_std_{version}"] = runs["test_acc"].std()
            row[f"best_val_{version}"] = runs["best_val_acc"].mean()
            row[f"best_val_acc_epoch_{version}"] = runs["best_epoch"].median()
            row[f"epochs_to_88_{version}"] = runs["epochs_to_88"].median()
            row[f"neg_input_pct_{version}"] = runs["neg_input_end_per_layer"] \
                .map(percent_of_all_units).mean()
            row[f"diverged_{version}"] = int(runs["diverged"].sum())
            row[f"test_each_{version}"] = list(runs.sort_values("seed")["test_acc"])
        # PAIRED comparison: with the same seed, ReLU and SiLU start from the same
        # weights and see the images in the same order, so we compare seed by seed.
        diffs = pd.Series([s - r for s, r in zip(row.pop("test_each_silu"),
                                                 row.pop("test_each_relu"))])
        row["test_diff"] = diffs.mean()                       # SiLU minus ReLU
        row["test_diff_each_seed"] = " ".join(f"{d:+.4f}" for d in diffs)
        # rough noise level: 2 standard errors of the mean difference.
        # With only 3 seeds this is a rough check, NOT a proper significance test.
        row["noise_2se"] = 2 * diffs.std() / len(diffs) ** 0.5
        row["beyond_noise"] = abs(row["test_diff"]) > row["noise_2se"]
        if row["diverged_relu"] or row["diverged_silu"]:
            # a 0.10 "accuracy" from a diverged seed makes the difference meaningless
            row["test_diff"] = row["noise_2se"] = row["beyond_noise"] = float("nan")
        rows.append(row)
    e2 = pd.DataFrame(rows)
    write(e2.round(4), "relu_vs_silu_e2.csv")

    # Figure: test accuracy (left) and epochs to 88% (right)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    x = range(len(OPTIMIZERS))
    for k, version in enumerate(["relu", "silu"]):
        xs = [i + (k - 0.5) * 0.38 for i in x]
        axes[0].bar(xs, e2[f"test_mean_{version}"], width=0.36,
                    yerr=e2[f"test_std_{version}"], capsize=3,
                    color=COLORS[version], label=version)
        axes[1].bar(xs, e2[f"epochs_to_88_{version}"], width=0.36,
                    color=COLORS[version], label=version)
    # bars that fall below the zoomed axis because seeds diverged get a note
    for k, version in enumerate(["relu", "silu"]):
        for i, r in e2.iterrows():
            if r[f"diverged_{version}"]:
                axes[0].text(i + (k - 0.5) * 0.38, 0.9005,
                             f"{r[f'diverged_{version}']}/3 seeds\ndiverged\n"
                             f"(mean {r[f'test_mean_{version}']:.2f})",
                             ha="center", va="bottom", fontsize=8)
                axes[1].text(i + (k - 0.5) * 0.38, r[f"epochs_to_88_{version}"] + 0.03,
                             f"{len(SEEDS) - r[f'diverged_{version}']} of 3\nseeds",
                             ha="center", va="bottom", fontsize=8)
    axes[0].set_ylim(0.90, 0.93)
    axes[0].set_ylabel("test accuracy (mean ± std of 3 seeds)")
    axes[0].set_title("test accuracy after 20 epochs (y-axis zoomed)")
    axes[1].set_ylabel("epochs until validation accuracy ≥ 88% (median)")
    axes[1].set_title("convergence speed (lower = faster)")
    for ax in axes:
        ax.set_xticks(list(x))
        ax.set_xticklabels(OPTIMIZERS)
        ax.legend()
    fig.suptitle("E2: ReLU vs SiLU, every optimizer at its own best learning rate "
                 "(same lr in both versions, except SGD: ReLU 0.1, SiLU 0.2)")
    save(fig, "relu_vs_silu_e2.png")


def compare_sgd_same_lr(summaries):
    """SUPPLEMENTARY (not part of the protocol): plain SGD at lr=0.1 in BOTH
    versions. With SiLU, E1 chose lr=0.2 for SGD and 2 of its 3 E2 seeds
    diverged, so this gives SGD a comparison at the same lr.
    (The 3 SiLU runs were started by hand: python train.py --optimizer sgd
    --lr 0.1 --epochs 20 --seed N --test, N = 0, 1, 2.)"""
    rows = []
    for version, summary in summaries.items():
        runs = seed_runs(summary, "sgd", 0.1).sort_values("seed")
        for _, r in runs.iterrows():
            rows.append({"version": version, "seed": r["seed"], "diverged": r["diverged"],
                         "best_val_acc": r["best_val_acc"], "test_acc": r["test_acc"],
                         "epochs_to_88": r["epochs_to_88"]})
    write(pd.DataFrame(rows).round(4), "relu_vs_silu_sgd_lr0.1.csv")


# ------------------------------------------------------------------ E3 - E5
def compare_e3_e4_e5(summaries):
    rows = []
    for version, summary in summaries.items():
        m_lr, a_lr = best_lr(version, "momentum"), best_lr(version, "adam")
        settings = [("E3", "momentum", m_lr, b, 128, 20) for b in [0.0, 0.5, 0.9, 0.99]] \
            + [("E3", "nesterov", m_lr, b, 128, 20) for b in [0.5, 0.9, 0.99]] \
            + [("E4", o, lr, 0.9, bs, 20) for o, lr in [("momentum", m_lr), ("adam", a_lr)]
               for bs in [32, 128, 512]] \
            + [("E5", o, lr, 0.9, 128, 50) for o, lr in [("momentum", m_lr), ("adam", a_lr)]]
        for exp, opt, lr, beta, bs, ep in settings:
            runs = seed_runs(summary, opt, lr, beta, bs, ep)
            rows.append({"experiment": exp, "optimizer": opt,
                         # beta only means something for momentum / Nesterov
                         "beta": beta if opt in ("momentum", "nesterov") else "",
                         "batch_size": bs,
                         "epochs": ep, "version": version, "lr": lr,
                         "best_val_acc": runs["best_val_acc"].mean(),
                         "final_val_acc": runs["final_val_acc"].mean(),
                         "diverged": runs["diverged"].sum(),
                         "best_epoch": runs["best_epoch"].median(),
                         "epochs_to_88": runs["epochs_to_88"].median(),
                         "test_acc": runs["test_acc"].mean() if ep == 50 else float("nan")})
    table = pd.DataFrame(rows)
    keys = ["experiment", "optimizer", "beta", "batch_size", "epochs"]
    # one row per setting, with a ReLU column and a SiLU column for each number.
    # lr is shown for both: if the two versions chose different lrs, the row
    # compares runs at different lrs (each version at its OWN best lr).
    wide = table.pivot_table(index=keys, columns="version",
                             values=["lr", "best_val_acc", "final_val_acc", "epochs_to_88",
                                     "diverged"])
    # column names like ("best_val_acc", "relu") -> "best_val_acc_relu"
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index().round(4)
    wide["best_val_diff"] = (wide["best_val_acc_silu"] - wide["best_val_acc_relu"]).round(4)
    write(wide, "relu_vs_silu_e3_e4_e5.csv")
    e5 = table[table["experiment"] == "E5"][["optimizer", "version", "lr", "best_epoch",
                                            "best_val_acc", "final_val_acc", "test_acc"]]
    write(e5.round(4), "relu_vs_silu_e5_test.csv")


# ---------------------------------------------------------------------- E6
def compare_e6():
    """Uses benchmark_activation.py: ReLU and SiLU timed in the SAME session,
    interleaved (the old ReLU e6_timing.csv is from another day: not comparable)."""
    timing = pd.read_csv(os.path.join(DIRS["silu"], "activation_timing.csv"))
    both = timing.pivot_table(index=["optimizer", "batch_size"], columns="activation",
                              values="mean_s").reset_index()
    both["silu_extra_pct"] = (both["silu"] / both["relu"] - 1) * 100
    write(both.round(3), "relu_vs_silu_e6.csv")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    summaries = {v: load_summary(v) for v in DIRS}
    compare_e1(summaries)
    compare_e2(summaries)
    compare_sgd_same_lr(summaries)
    compare_e3_e4_e5(summaries)
    compare_e6()
    start_signal_size()
