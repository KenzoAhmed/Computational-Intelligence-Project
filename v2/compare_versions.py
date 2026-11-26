"""Version 1 (torch.optim) vs version 2 (our own optimizers): the SAME experiments
with the same data, starting weights and seeds, compared run by run.

Usage:   python v2/compare_versions.py
Writes:  v2/results/v1_vs_v2_runs.csv   every run that exists in both versions
         v2/results/v1_vs_v2_e2.csv     the main comparison (E2), per optimizer
         v2/figures/v1_vs_v2_scatter.png, v2/figures/v1_vs_v2_e2.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

V2 = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.dirname(V2)
OPTIMIZERS = ["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw"]
COLORS = dict(zip(OPTIMIZERS, ["#257de0", "#f47230", "#00b894", "#f2a600",
                               "#ee7fac", "#008a17", "#6a4ce2"]))
SEEDS = [0, 1, 2]
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 2,
                     "axes.spines.top": False, "axes.spines.right": False})


def read_summary(version_dir):
    return pd.read_csv(os.path.join(version_dir, "results", "summary.csv"))


def best_lr(summary, optimizer):
    """Same rule as run_experiments.best_lr (E1, validation only, no collapsed runs)."""
    e1 = summary[(summary["optimizer"] == optimizer) & (summary["epochs"] == 15)
                 & (summary["batch_size"] == 128) & (summary["seed"] == 0)
                 & (summary["momentum"].isna() | (summary["momentum"] == 0.9))
                 & ~summary["diverged"]
                 & (summary["final_val_acc"] >= summary["best_val_acc"] - 0.02)]
    return float(e1.loc[e1["best_val_acc"].idxmax(), "lr"])


def run_name(opt, lr, epochs=20, seed=0):
    m_part = "_m0.9" if opt in ("momentum", "nesterov") else ""
    return f"{opt}_lr{lr}{m_part}_bs128_ep{epochs}_s{seed}"


def curve(version_dir, name):
    return pd.read_csv(os.path.join(version_dir, "results", f"{name}.csv"))


def main():
    os.makedirs(os.path.join(V2, "figures"), exist_ok=True)
    s1, s2 = read_summary(V1), read_summary(V2)

    # ---- 1. every run that exists in both versions (same name = same settings)
    cols = ["run", "optimizer", "lr", "momentum", "batch_size", "epochs", "seed",
            "diverged", "best_val_acc", "final_val_acc", "final_val_loss", "test_acc",
            "epochs_to_88", "dead_relu_end"]
    both = s1[cols].merge(s2[cols], on=["run", "optimizer", "lr", "momentum",
                                        "batch_size", "epochs", "seed"],
                          suffixes=("_v1", "_v2"))
    both["diff_best_val_acc"] = both["best_val_acc_v2"] - both["best_val_acc_v1"]
    both.to_csv(os.path.join(V2, "results", "v1_vs_v2_runs.csv"), index=False)

    healthy = both[~both["diverged_v1"] & ~both["diverged_v2"]
                   & (both["best_val_acc_v1"] > 0.5) & (both["best_val_acc_v2"] > 0.5)]
    print(f"runs in both versions: {len(both)}  (healthy in both: {len(healthy)})")
    print(f"  same outcome type (diverged / collapsed / healthy) in both: "
          f"{((both['diverged_v1'] == both['diverged_v2']) & ((both['best_val_acc_v1'] > 0.5) == (both['best_val_acc_v2'] > 0.5))).sum()}"
          f" / {len(both)}")
    print(f"  healthy runs, |v2 - v1| best val acc: mean {healthy['diff_best_val_acc'].abs().mean():.4f}, "
          f"max {healthy['diff_best_val_acc'].abs().max():.4f}, "
          f"mean signed {healthy['diff_best_val_acc'].mean():+.4f}")

    # ---- 2. chosen learning rates
    print("\nchosen lr (E1):")
    for opt in OPTIMIZERS:
        print(f"  {opt:9s} v1 {best_lr(s1, opt):<7} v2 {best_lr(s2, opt)}")

    # ---- 3. the main comparison E2, per optimizer
    rows = []
    for opt in OPTIMIZERS:
        r = {"optimizer": opt}
        for tag, s in [("v1", s1), ("v2", s2)]:
            lr = best_lr(s, opt)
            runs = s[s["run"].isin([run_name(opt, lr, seed=k) for k in SEEDS])]
            r[f"lr_{tag}"] = lr
            r[f"test_acc_{tag}"] = runs["test_acc"].mean()
            r[f"test_std_{tag}"] = runs["test_acc"].std()
            r[f"epochs_to_88_{tag}"] = runs["epochs_to_88"].mean()
            r[f"final_val_loss_{tag}"] = runs["final_val_loss"].mean()
        r["test_diff"] = r["test_acc_v2"] - r["test_acc_v1"]
        # "noise level" for a difference of two 3-seed means
        r["noise_2se"] = 2 * ((r["test_std_v1"] ** 2 + r["test_std_v2"] ** 2) / 3) ** 0.5
        r["within_noise"] = abs(r["test_diff"]) <= r["noise_2se"]
        rows.append(r)
    e2 = pd.DataFrame(rows)
    e2.to_csv(os.path.join(V2, "results", "v1_vs_v2_e2.csv"), index=False)
    print("\nE2 test accuracy, v1 (torch) vs v2 (ours), 3 seeds:")
    print(e2[["optimizer", "test_acc_v1", "test_acc_v2", "test_diff", "noise_2se",
              "within_noise", "epochs_to_88_v1", "epochs_to_88_v2"]].round(4)
          .to_string(index=False))

    # ---- Figure 1: every healthy run, v1 vs v2
    fig, ax = plt.subplots(figsize=(6, 6))
    for opt in OPTIMIZERS:
        r = healthy[healthy["optimizer"] == opt]
        ax.scatter(r["best_val_acc_v1"], r["best_val_acc_v2"], s=40, color=COLORS[opt],
                   label=opt, alpha=0.8)
    low = min(healthy["best_val_acc_v1"].min(), healthy["best_val_acc_v2"].min()) - 0.005
    ax.plot([low, 0.935], [low, 0.935], color="gray", linestyle=":", label="v1 = v2")
    ax.set_xlim(low, 0.935)
    ax.set_ylim(low, 0.935)
    ax.set_xlabel("best val acc, version 1 (torch.optim)")
    ax.set_ylabel("best val acc, version 2 (our optimizers)")
    ax.set_title(f"Every run in both versions ({len(healthy)} healthy runs)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(V2, "figures", "v1_vs_v2_scatter.png"), dpi=150)
    plt.close(fig)

    # ---- Figure 2: E2 validation accuracy curves, v1 solid vs v2 dashed
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharey=True)
    for ax, opt in zip(axes.flat, OPTIMIZERS):
        for tag, version_dir, s, style in [("v1 torch", V1, s1, "-"), ("v2 ours", V2, s2, "--")]:
            lr = best_lr(s, opt)
            curves = pd.concat([curve(version_dir, run_name(opt, lr, seed=k)) for k in SEEDS])
            g = curves.groupby("epoch")["val_acc"]
            ax.plot(g.mean().index, g.mean(), style, color=COLORS[opt], label=f"{tag} (lr={lr})")
            ax.fill_between(g.mean().index, g.min(), g.max(), color=COLORS[opt], alpha=0.12)
        ax.set_title(opt)
        ax.set_ylim(0.85, 0.94)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("validation accuracy")
    axes[1, 0].set_ylabel("validation accuracy")
    axes.flat[-1].axis("off")
    fig.suptitle("E2: version 1 (torch.optim, solid) vs version 2 (our optimizers, dashed); "
                 "mean of 3 seeds, band = min to max")
    fig.tight_layout()
    fig.savefig(os.path.join(V2, "figures", "v1_vs_v2_e2.png"), dpi=150)
    plt.close(fig)
    print("\nsaved v2/figures/v1_vs_v2_scatter.png, v2/figures/v1_vs_v2_e2.png")


if __name__ == "__main__":
    main()
