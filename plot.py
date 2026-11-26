"""Turn the results CSVs into figures (figures/*.png) and summary tables.

Usage:
    python plot.py         (version 1, after `python run_experiments.py all`)
    python v2/plot.py      (version 2: the same file, reading v2/results)

The same file works for both versions: it imports train.py / run_experiments.py
from its OWN folder, so v2/plot.py reads v2/results and writes v2/figures.
Prints one table per experiment and saves results/e2_table.csv.

SiLU VERSION: same figures as the ReLU version (whose figures are kept in
figures_relu/). The "dead ReLU" figure becomes the "always-negative input"
figure (units that WOULD be dead under ReLU; SiLU still passes a small gradient).
The ReLU-vs-SiLU comparison is made by compare_activations.py.
"""

import os

import matplotlib
matplotlib.use("Agg")                    # write PNG files, don't open windows
import matplotlib.pyplot as plt
import pandas as pd

from run_experiments import SEEDS, best_lr
from train import OPTIMIZERS, RESULTS_DIR, ROOT, make_run_name

FIG_DIR = os.path.join(ROOT, "figures")
LRS = [0.0001, 0.001, 0.01, 0.1, 0.2, 0.5, 1.0]
TARGET_ACC = 0.88   # "convergence speed" = first time val acc >= 88%

# One fixed colour per optimizer, the same in every figure.
COLORS = dict(zip(OPTIMIZERS, ["#257de0", "#f47230", "#00b894", "#f2a600",
                               "#ee7fac", "#008a17", "#6a4ce2"]))
# Clearly different colours for the levels of one setting (lr, beta, batch size).
LEVEL_COLORS = ["#f47230", "#00b894", "#257de0", "#6a4ce2", "#f2a600", "#ee7fac", "#008a17"]
# Dashed lines for the optimizers whose curves sit on top of a twin.
DASHED = {"nesterov", "adamw"}

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 2,
                     "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ helpers
def load(optimizer, lr, momentum=0.9, batch_size=128, epochs=20, seed=0, fine=False):
    """Per-epoch results of one run (fine=True: the 10-per-epoch validation file).
    If the run diverged, the rows from the first NaN loss on are dropped, so a
    diverged seed simply ends early and the seed average after that point is
    the average of the surviving seeds."""
    name = make_run_name(optimizer, lr, momentum, batch_size, epochs, seed)
    suffix = "_fine" if fine else ""
    curve = pd.read_csv(os.path.join(RESULTS_DIR, f"{name}{suffix}.csv"))
    nan_rows = curve.index[curve["val_loss"].isna()]
    return curve.loc[:nan_rows[0] - 1] if len(nan_rows) else curve


def load_seeds(optimizer, lr, fine=False, **settings):
    return [load(optimizer, lr, seed=s, fine=fine, **settings) for s in SEEDS]


def mean_min_max(curves):
    """Mean, min and max over seeds, epoch by epoch."""
    both = pd.concat(curves)
    group = both.groupby("epoch")
    return group.mean(), group.min(), group.max()


def plot_band(ax, curves, column, color, label=None, style="-"):
    mean, low, high = mean_min_max(curves)
    ax.plot(mean.index, mean[column], style, color=color, label=label)
    ax.fill_between(mean.index, low[column], high[column], color=color, alpha=0.15)
    return mean


def epochs_to_target(fine_curve):
    """First time (to ~0.1 epoch) that val acc >= TARGET_ACC; None if never."""
    hits = fine_curve[fine_curve["val_acc"] >= TARGET_ACC]
    return float(hits["epoch"].iloc[0]) if len(hits) else None


def summary_rows(names):
    runs = pd.read_csv(os.path.join(RESULTS_DIR, "summary.csv"))
    return runs[runs["run"].isin(names)]


def mean_std(values):
    return f"{values.mean():.4f} ± {values.std():.4f}"


UNITS_PER_LAYER = [32, 32, 64, 64, 128]  # conv1, conv2, conv3, conv4, fc (320 units)


def percent_of_all_units(per_layer_text):
    """'0.000 0.969 0.188 1.000 1.000' (fraction per layer) -> % of all 320 units."""
    fractions = [float(x) for x in str(per_layer_text).split()]
    count = sum(f * n for f, n in zip(fractions, UNITS_PER_LAYER))
    return 100 * count / sum(UNITS_PER_LAYER)


def print_negative_at_start():
    """Always-negative-input units in the saved STARTING weights (the same for every optimizer
    with that seed). Measured on the CPU so a running experiment isn't disturbed."""
    import torch
    import train
    train.DEVICE = "cpu"
    X_val = train.load_data()["val"][0]
    print("\nalways-negative-input fraction per layer at the START (conv1 conv2 conv3 conv4 fc):")
    for seed in SEEDS:
        model = train.FashionCNN()
        model.load_state_dict(torch.load(os.path.join(train.INIT_DIR, f"seed{seed}.pt")))
        fractions = train.negative_input_fractions(model, X_val)
        text = " ".join(f"{f:.3f}" for f in fractions)
        print(f"  seed {seed}: {text}  = {percent_of_all_units(text):.1f}% of all units")


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close(fig)
    print(f"saved {os.path.relpath(os.path.join(FIG_DIR, filename), os.path.dirname(ROOT))}")


# ---------------------------------------------------------------------- E1
def e1_rows(summary):
    return summary[(summary["epochs"] == 15) & (summary["batch_size"] == 128)
                   & (summary["seed"] == 0)
                   & (summary["momentum"].isna() | (summary["momentum"] == 0.9))]


def plot_e1(summary):
    e1 = e1_rows(summary)
    # a run "collapsed" if it got stuck near chance level, or ended far below its own best
    collapsed = ~e1["diverged"] & ((e1["final_val_acc"] < 0.2)
                                   | (e1["final_val_acc"] < e1["best_val_acc"] - 0.02))

    # Figure 1: best validation accuracy vs learning rate
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for opt in OPTIMIZERS:
        rows = e1[e1["optimizer"] == opt].sort_values("lr")
        ax.plot(rows["lr"], rows["best_val_acc"], "--" if opt in DASHED else "-",
                marker="o", markersize=7, color=COLORS[opt], label=opt)
        nan_runs = rows[rows["diverged"]]
        bad = rows[collapsed.loc[rows.index]]
        ax.scatter(bad["lr"], bad["best_val_acc"], marker="s", s=110,
                   facecolors="white", edgecolors=COLORS[opt], linewidths=2, zorder=3)
        ax.scatter(nan_runs["lr"], nan_runs["best_val_acc"], marker="x", s=140,
                   color=COLORS[opt], linewidths=2.5, zorder=4)   # drawn on top of □
    ax.axhline(0.1, color="gray", linestyle=":", linewidth=1.5)
    ax.text(1.2e-4, 0.12, "chance level (10%)", color="gray")
    ax.set_xscale("log")
    ax.set_xlabel("learning rate (log scale)")
    ax.set_ylabel("best validation accuracy")
    ax.set_title("E1 (SiLU): sensitivity to learning rate (15 epochs)\n"
                 "x = loss became NaN, □ = collapsed (stuck at chance, finite loss)")
    ax.legend(ncol=2, loc="center left")
    save(fig, "e1_lr_sensitivity.png")

    # Figure 2: validation loss curves, one small plot per optimizer
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharey=True)
    for ax, opt in zip(axes.flat, OPTIMIZERS):
        for lr, color in zip(LRS, LEVEL_COLORS):
            if not ((e1["optimizer"] == opt) & (e1["lr"] == lr)).any():
                continue
            curve = load(opt, lr, epochs=15)
            ax.plot(curve["epoch"], curve["val_loss"], color=color, label=f"lr={lr}")
        ax.set_title(opt)
        ax.set_ylim(0, 2.5)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("validation loss")
    axes[1, 0].set_ylabel("validation loss")
    axes.flat[-1].axis("off")
    fig.suptitle("E1 (SiLU): validation loss for each learning rate (missing lines = diverged)")
    save(fig, "e1_curves.png")

    # Figure 3: always-negative-input units at the end of each E1 run
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ok = e1[~e1["diverged"]].copy()
    ok["neg_pct"] = ok["neg_input_end_per_layer"].map(percent_of_all_units)
    for opt in OPTIMIZERS:
        rows = ok[ok["optimizer"] == opt]
        ax.scatter(rows["neg_pct"], rows["final_val_acc"], s=70,
                   color=COLORS[opt], label=opt, zorder=3)
    ax.set_xlabel("units whose input is negative for every image, end of training\n"
                  "(% of all 320 units; under ReLU these would be dead)")
    ax.set_ylabel("final validation accuracy")
    ax.set_title("E1 (SiLU): always-negative-input units vs final accuracy\n"
                 "(NaN runs left out: the count is meaningless there)")
    ax.legend(ncol=2)
    save(fig, "e1_negative_input.png")

    table = e1.pivot(index="optimizer", columns="lr", values="best_val_acc")
    print("\nE1 best val acc (rows = optimizer, columns = lr):")
    print(table.reindex(OPTIMIZERS).round(4).to_string())
    print("diverged (NaN):", ", ".join(e1[e1["diverged"]]["run"]) or "none")
    print("collapsed:", ", ".join(e1[collapsed]["run"]) or "none")
    print("chosen lr:", {opt: best_lr(opt) for opt in OPTIMIZERS})
    print("\nE1 always-negative-input fraction per layer at the end (conv1 conv2 conv3 conv4 fc):")
    for _, r in ok.sort_values("neg_pct", ascending=False).iterrows():
        print(f"  {r['run']:38s} {r['neg_input_end_per_layer']}  = {r['neg_pct']:5.1f}% "
              f"of all units, final val acc {r['final_val_acc']:.4f}")
    print_negative_at_start()


# ---------------------------------------------------------------------- E2
def plot_e2():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig_early, ax_early = plt.subplots(figsize=(8, 4.8))
    table = []
    for opt in OPTIMIZERS:
        lr = best_lr(opt)
        curves = load_seeds(opt, lr)
        n_diverged = summary_rows([make_run_name(opt, lr, 0.9, 128, 20, s)
                                   for s in SEEDS])["diverged"].sum()
        # a diverged seed stops after epoch 1, so later points come from the others
        label = f"{opt} (lr={lr})" + (f", {n_diverged}/3 seeds diverged" if n_diverged else "")
        mean = None
        for ax, col in zip(axes, ["train_loss", "val_loss", "val_acc"]):
            mean = plot_band(ax, curves, col, COLORS[opt], label,
                             "--" if opt in DASHED else "-")
        plot_band(ax_early, load_seeds(opt, lr, fine=True), "val_acc", COLORS[opt],
                  opt + (f" ({n_diverged}/3 seeds diverged)" if n_diverged else ""),
                  "--" if opt in DASHED else "-")

        runs = summary_rows([make_run_name(opt, lr, 0.9, 128, 20, s) for s in SEEDS])
        # diverged seeds are left out of the per-curve numbers (and of the
        # final losses, which are NaN for them); test_acc_mean still includes
        # them (about 0.10 each), because that is what the protocol produced.
        finished = [c for c in curves if c["epoch"].max() == 20]
        val_mins = [int(c.loc[c["val_loss"].idxmin(), "epoch"]) for c in finished]
        acc = pd.concat([c.set_index("epoch")["val_acc"] for c in curves], axis=1).loc[1:]
        table.append({
            "optimizer": opt, "lr": lr,
            "test_acc_mean": runs["test_acc"].mean(), "test_acc_std": runs["test_acc"].std(),
            "best_val_acc_mean": runs["best_val_acc"].mean(),
            "final_train_loss": runs["final_train_loss"].mean(),
            "final_val_loss": runs["final_val_loss"].mean(),
            "min_val_loss": pd.Series([c["val_loss"].min() for c in finished]).mean(),
            "min_val_loss_epochs": " ".join(map(str, val_mins)),
            "epochs_to_88_median": runs["epochs_to_88"].median(),
            "epochs_to_88_each": " ".join(f"{v:.2f}" for v in runs["epochs_to_88"]),
            "seed_spread_val_acc": (acc.max(axis=1) - acc.min(axis=1)).mean(),
            "neg_input_pct_end": runs["neg_input_end_per_layer"]
                                 .map(percent_of_all_units).mean(),
            # a diverged (NaN) run has no value here: shown as "NaN"
            "neg_input_fc_end": " ".join(s.split()[-1] if isinstance(s, str) else "NaN"
                                         for s in runs["neg_input_end_per_layer"]),
            "diverged_seeds": int(runs["diverged"].sum()),
        })

    for ax, ylabel in zip(axes, ["training loss", "validation loss", "validation accuracy"]):
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
    axes[0].set_ylim(0, 1.0)
    axes[1].set_ylim(0.15, 1.0)
    axes[2].set_ylim(0.80, 0.95)
    axes[0].legend()
    fig.suptitle("E2 (SiLU): all optimizers at their best learning rate "
                 "(line = mean of 3 seeds, band = min to max;\n"
                 "after a seed diverges: mean of the surviving seeds)")
    save(fig, "e2_curves.png")

    ax_early.axhline(TARGET_ACC, color="gray", linestyle=":", linewidth=1.5)
    ax_early.set_xlim(0, 4)
    ax_early.set_ylim(0.6, 0.93)
    ax_early.set_xlabel("epoch (validation measured every ~0.1 epoch)")
    ax_early.set_ylabel("validation accuracy")
    ax_early.set_title("E2 (SiLU): the first 4 epochs in detail (mean of 3 seeds,\n"
                       "or of the surviving seeds after a divergence; dotted = 88%)")
    ax_early.legend(ncol=2)
    save(fig_early, "e2_early.png")

    table = pd.DataFrame(table)
    table.to_csv(os.path.join(RESULTS_DIR, "e2_table.csv"), index=False)
    print("\nE2 summary (3 seeds; time per epoch: see E6):")
    print(table.round(4).to_string(index=False))


# ---------------------------------------------------------------------- E3
def plot_e3():
    lr = best_lr("momentum")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    print(f"\nE3 momentum (lr={lr}, 20 epochs, 3 seeds):")
    for opt, style in [("momentum", "-"), ("nesterov", "--")]:
        for beta, color in zip([0.0, 0.5, 0.9, 0.99], LEVEL_COLORS):
            if opt == "nesterov" and beta == 0.0:
                continue                 # same as plain SGD (momentum beta=0)
            curves = load_seeds(opt, lr, momentum=beta)
            n_diverged = summary_rows([make_run_name(opt, lr, beta, 128, 20, s)
                                       for s in SEEDS])["diverged"].sum()
            label = f"{opt} β={beta}" + (f" ({n_diverged}/3 diverged)" if n_diverged else "")
            plot_band(axes[0], curves, "train_loss", color, label, style)
            plot_band(axes[1], curves, "val_acc", color, None, style)
            runs = summary_rows([make_run_name(opt, lr, beta, 128, 20, s) for s in SEEDS])
            print(f"  {label:16s} best val acc {mean_std(runs['best_val_acc'])}  "
                  f"final val acc {mean_std(runs['final_val_acc'])}  "
                  f"final train loss {runs['final_train_loss'].mean():.4f}  "
                  f"epochs to 88% (each seed): "
                  f"{' '.join(f'{v:.2f}' for v in runs['epochs_to_88'])} "
                  f"(median {runs['epochs_to_88'].median():.2f})  "
                  f"diverged: {runs['diverged'].sum()}/3")
    axes[0].set_ylabel("training loss")
    axes[0].set_ylim(0, 1.0)
    axes[1].set_ylabel("validation accuracy")
    axes[1].set_ylim(0.80, 0.95)
    for ax in axes:
        ax.set_xlabel("epoch")
    axes[0].legend(ncol=2)
    fig.suptitle(f"E3 (SiLU): effect of momentum β (lr={lr}; solid = momentum, dashed = Nesterov;\n"
                 "mean of 3 seeds, band = min to max; after a seed diverges: "
                 "mean of the surviving seeds)")
    save(fig, "e3_momentum.png")


# ---------------------------------------------------------------------- E4
def plot_e4():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    print("\nE4 batch size (20 epochs, 3 seeds):")
    for opt, style in [("momentum", "-"), ("adam", "--")]:
        lr = best_lr(opt)
        for bs, color in zip([32, 128, 512], LEVEL_COLORS):
            curves = load_seeds(opt, lr, batch_size=bs)
            label = f"{opt} bs={bs}"
            plot_band(axes[0], curves, "val_loss", color, label, style)
            plot_band(axes[1], curves, "train_loss", color, None, style)
            runs = summary_rows([make_run_name(opt, lr, 0.9, bs, 20, s) for s in SEEDS])
            min_epochs = [int(c.loc[c["val_loss"].idxmin(), "epoch"]) for c in curves]
            print(f"  {label:15s} lr={lr:<7} best val acc {mean_std(runs['best_val_acc'])}  "
                  f"min val loss {pd.Series([c['val_loss'].min() for c in curves]).mean():.4f} "
                  f"at epochs {min_epochs}  final train loss "
                  f"{runs['final_train_loss'].mean():.4f}")
    axes[0].set_ylabel("validation loss")
    axes[0].set_ylim(0.15, 0.6)
    axes[1].set_ylabel("training loss")
    axes[1].set_ylim(0, 0.6)
    for ax in axes:
        ax.set_xlabel("epoch")
    axes[0].legend(ncol=2)
    fig.suptitle("E4 (SiLU): effect of batch size (solid = momentum, dashed = Adam; "
                 "mean of 3 seeds, band = min to max). Per-epoch cost: see E6")
    save(fig, "e4_batch.png")


# ---------------------------------------------------------------------- E5
def plot_e5():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    print("\nE5 long training (50 epochs, 3 seeds):")
    for opt in ["momentum", "adam"]:
        lr = best_lr(opt)
        curves = load_seeds(opt, lr, epochs=50)
        plot_band(axes[0], curves, "train_loss", COLORS[opt], f"{opt} train")
        plot_band(axes[0], curves, "val_loss", COLORS[opt], f"{opt} validation", "--")
        plot_band(axes[1], curves, "val_acc", COLORS[opt], opt)
        runs = summary_rows([make_run_name(opt, lr, 0.9, 128, 50, s) for s in SEEDS])
        best_epochs = [int(c.loc[c["val_loss"].idxmin(), "epoch"]) for c in curves]
        late_acc = pd.Series([c[c["epoch"] > 20]["val_acc"].mean() for c in curves])
        print(f"  {opt:9s} lr={lr:<7} lowest val loss at epochs {best_epochs}, "
              f"final val loss {runs['final_val_loss'].mean():.4f}, "
              f"final train loss {runs['final_train_loss'].mean():.4f}, "
              f"mean val acc epochs 21-50 {late_acc.mean():.4f}, "
              f"test acc (epoch 50) {mean_std(runs['test_acc'])}")
    axes[0].set_ylabel("loss")
    axes[0].set_ylim(0, 1.0)
    axes[1].set_ylabel("validation accuracy")
    axes[1].set_ylim(0.80, 0.95)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    fig.suptitle("E5 (SiLU): 50 epochs, SGD+momentum vs Adam (mean of 3 seeds, band = min to max)")
    save(fig, "e5_long.png")


# ---------------------------------------------------------------------- E6
def plot_e6():
    """Uses results/e6_timing.csv from benchmark_time.py (round-robin timing).
    The version-2 file also has an 'impl' column (torch vs our own optimizers)."""
    path = os.path.join(RESULTS_DIR, "e6_timing.csv")
    if not os.path.exists(path):
        print("\nE6: no e6_timing.csv yet (run benchmark_time.py)")
        return
    timing = pd.read_csv(path)
    impls = list(timing["impl"].unique()) if "impl" in timing else [None]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    print("\nE6 cost (round-robin, 5 rounds):")
    width = 0.8 / len(impls)
    for ax, bs in zip(axes, [128, 32]):
        sgd = timing[(timing["batch_size"] == bs) & (timing["optimizer"] == "sgd")]
        sgd_time = sgd[sgd["impl"] == "torch"]["mean_s"].iloc[0] if impls[0] else \
            sgd["mean_s"].iloc[0]
        for k, impl in enumerate(impls):
            rows = timing[timing["batch_size"] == bs]
            if impl:
                rows = rows[rows["impl"] == impl]
            xs = [i + (k - (len(impls) - 1) / 2) * width for i in range(len(rows))]
            bars = ax.bar(xs, rows["mean_s"], width=width, yerr=rows["std_s"], capsize=3,
                          color=[COLORS[o] for o in rows["optimizer"]],
                          alpha=1.0 if k == 0 else 0.55,
                          hatch=None if k == 0 else "//", label=impl)
            for _, r in rows.iterrows():
                print(f"  bs={bs:4d} {r['optimizer']:9s} {impl or '':8s} {r['mean_s']:.3f}s "
                      f"({(r['mean_s'] / sgd_time - 1) * 100:+.1f}% vs torch sgd)  "
                      f"state {r['state_mb']:.2f} MB")
        ax.set_xticks(range(len(OPTIMIZERS)))
        ax.set_xticklabels(OPTIMIZERS)
        top = timing[timing["batch_size"] == bs]["mean_s"].max()
        ax.set_ylim(sgd_time * 0.9, top * 1.05)
        ax.set_ylabel("seconds per epoch (mean ± std)")
        ax.set_title(f"batch size {bs}  (y-axis zoomed, does not start at 0)")
        if impls[0]:
            ax.legend(title="solid = torch, hatched = ours")
    fig.suptitle("E6 (SiLU): time per epoch for each optimizer (RTX 5070 laptop GPU)")
    save(fig, "e6_time.png")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    summary = pd.read_csv(os.path.join(RESULTS_DIR, "summary.csv"))
    plot_e1(summary)
    plot_e2()
    plot_e6()
    plot_e3()
    plot_e4()
    plot_e5()
