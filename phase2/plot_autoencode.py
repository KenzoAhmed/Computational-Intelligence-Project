"""Part B: figures and tables from the trained autoencoders and VAEs. No training.

Pictures use the seed-0 models; numbers in the tables are the mean of 3 seeds.

Usage:   python phase2/plot_autoencode.py    (after autoencode.py)
Writes:  phase2/figures/b_*.png  and  phase2/results/autoencode_table.csv
"""

import os

import matplotlib
matplotlib.use("Agg")                  # draw to files, no window
import matplotlib.pyplot as plt
import pandas as pd
import torch

import autoencode
import train                           # autoencode.py already made this importable
from models import VAE
from test_classifier import CLASSES, FIG_DIR, save


def load_model(network, d, loss="BCE", seed=0):
    model = autoencode.NETWORKS[network](d)
    path = os.path.join(autoencode.MODELS_DIR, autoencode.run_name(network, d, loss, seed) + ".pt")
    model.load_state_dict(torch.load(path))
    return model.to(train.DEVICE).eval()


def load_curve(network, d):
    path = os.path.join(autoencode.RESULTS_DIR, "autoencode",
                        autoencode.run_name(network, d, "BCE", 0) + ".csv")
    return pd.read_csv(path)


def get_codes(model, X):
    """The latent code z of every image (for a VAE: the centre mu of its cloud)."""
    codes = model.encode(X)
    return codes[0] if isinstance(model, VAE) else codes


def image_grid(rows, labels, title, filename):
    """Each row is a tensor of images; one label per row."""
    columns = len(rows[0])
    fig, axes = plt.subplots(len(rows), columns, figsize=(columns * 1.1 + 2, len(rows) * 1.2 + 0.6))
    for row, images, label in zip(axes, rows, labels):
        for ax, image in zip(row, images):
            ax.imshow(image[0].cpu(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(label, rotation=0, ha="right", va="center")
    fig.suptitle(title)
    save(fig, filename)


def plot_reconstructions(X, y):
    """One test image of each class, and how each model rebuilds it."""
    images = torch.stack([X[y == c][0] for c in range(10)])
    rows, labels = [images], ["original"]
    for network in ["AE", "VAE"]:
        for d in [2, 8, 32, 128]:
            model = load_model(network, d)
            rebuilt = model(images)
            rows.append(rebuilt[0] if network == "VAE" else rebuilt)
            labels.append(f"{network} d={d}")
    rows.append(load_model("AE", 1024)(images))
    labels.append("AE d=1024")
    image_grid(rows, labels, "Original and rebuilt test images", "b_reconstructions.png")

    rows = [images, load_model("AE", 32)(images), load_model("AE", 32, "MSE")(images),
            load_model("MLP_AE", 32)(images)]
    image_grid(rows, ["original", "conv, BCE", "conv, MSE", "MLP, BCE"],
               "Autoencoder d=32: training loss and design", "b_loss_and_design.png")


def plot_curves():
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for d in [2, 8, 32, 128, 1024]:
        curve = load_curve("AE", d)
        line = axes[0].plot(curve["epoch"], curve["val_rec"], label=f"d={d}")
        axes[0].plot(curve["epoch"], curve["train_rec"], "--", color=line[0].get_color())
    for d in [2, 8, 32, 128]:
        curve = load_curve("VAE", d)
        for ax, part in [(axes[1], "rec"), (axes[2], "kl")]:
            line = ax.plot(curve["epoch"], curve["val_" + part], label=f"d={d}")
            ax.plot(curve["epoch"], curve["train_" + part], "--", color=line[0].get_color())
    for ax, title in zip(axes, ["AE: reconstruction loss (BCE)",
                                "VAE: reconstruction loss (BCE, z = mu)", "VAE: KL loss"]):
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss per image")
        ax.legend(loc="upper right", ncols=2, fontsize=8)
        ax.margins(y=0.2)                      # room for the legend
    fig.suptitle("Solid = validation, dashed = training (seed 0)")
    save(fig, "b_curves.png")


def plot_error_vs_d(table):
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for network in ["AE", "VAE"]:
        rows = table[(table["network"] == network) & (table["loss"] == "BCE")]
        ax.errorbar(rows["d"], rows["test_mse_mean"], yerr=rows["test_mse_std"],
                    marker="o", capsize=3, label=network)
    ax.set_xscale("log")
    ax.set_xticks([2, 8, 32, 128, 1024], ["2", "8", "32", "128", "1024"])
    ax.minorticks_off()
    ax.axvline(784, color="gray", linestyle=":", label="784 pixels")
    ax.set_xlabel("latent size d")
    ax.set_ylabel("test MSE per pixel (mean ± std, 3 seeds)")
    ax.set_title("More latent numbers, better reconstruction?")
    ax.legend()
    save(fig, "b_error_vs_d.png")


def plot_latent_map(X, y):
    """d=2: each test image is one point, coloured by its class."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, network in zip(axes, ["AE", "VAE"]):
        codes = get_codes(load_model(network, 2), X[:5000]).cpu()
        points = ax.scatter(codes[:, 0], codes[:, 1], c=y[:5000].cpu(), cmap="tab10", s=5)
        ax.set_title(f"{network}, d=2")
        ax.set_xlabel("z1")
        ax.set_ylabel("z2")
    bar = fig.colorbar(points, ax=axes[1], ticks=range(10))
    bar.ax.set_yticklabels(CLASSES)
    save(fig, "b_latent_map.png")


def generate(model, d, X_train, count=12):
    """Create new images from random latent codes.
    VAE: z from N(0, 1), the range it was trained to use.
    AE:  z from a normal distribution with the mean and std of its own training
         codes (N(0, 1) would be unfair: nothing trained the AE to use it)."""
    torch.manual_seed(0)
    z = torch.randn(count, d, device=train.DEVICE)
    if not isinstance(model, VAE):
        codes = torch.cat([get_codes(model, images) for images in X_train.split(1000)])
        z = codes.mean(dim=0) + codes.std(dim=0) * z
    return model.decoder(z)


def plot_generated(X_train):
    rows, labels = [], []
    for d in [2, 8, 32, 128]:
        for network in ["AE", "VAE"]:
            rows.append(generate(load_model(network, d), d, X_train))
            labels.append(f"{network} d={d}")
    image_grid(rows, labels, "New images from random latent codes", "b_generated.png")


def plot_decoded_grid():
    """VAE d=2: decode a regular grid of (z1, z2) points from -2.5 to 2.5."""
    model = load_model("VAE", 2)
    steps = torch.linspace(-2.5, 2.5, 15)
    fig, axes = plt.subplots(15, 15, figsize=(9, 9.5))
    for i, z2 in enumerate(steps.flip(0)):     # top row = largest z2
        for j, z1 in enumerate(steps):
            image = model.decoder(torch.tensor([[z1, z2]], device=train.DEVICE))
            axes[i][j].imshow(image[0, 0].cpu(), cmap="gray", vmin=0, vmax=1)
            axes[i][j].axis("off")
    fig.suptitle("VAE d=2: decoded grid, z1 (left-right) and z2 (bottom-top) from -2.5 to 2.5")
    save(fig, "b_decoded_grid.png")


def plot_morph(X, y):
    """Walk in a straight line from the code of a sneaker to the code of a T-shirt."""
    start, end = X[y == CLASSES.index("Sneaker")][:1], X[y == CLASSES.index("T-shirt")][:1]
    rows, labels = [], []
    for network in ["AE", "VAE"]:
        model = load_model(network, 8)
        a, b = get_codes(model, start), get_codes(model, end)
        rows.append(torch.cat([model.decoder(a + (b - a) * t) for t in torch.linspace(0, 1, 10)]))
        labels.append(f"{network} d=8")
    image_grid(rows, labels, "Morph from a sneaker to a T-shirt", "b_morph.png")


def print_used_latents(X):
    """How many of the d latent numbers does each VAE really use?
    A number with KL close to 0 is the same N(0, 1) noise for every image, so it
    carries no information. We count a number as used if its mean KL is above 0.1."""
    for d in [2, 8, 32, 128]:
        mu, logvar = load_model("VAE", d).encode(X)
        kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).mean(dim=0)     # one value per number
        print(f"VAE d={d}: {(kl > 0.1).sum().item()} of {d} latent numbers used")


def make_table():
    runs = pd.read_csv(os.path.join(autoencode.RESULTS_DIR, "autoencode_runs.csv"))
    groups = runs.groupby(["network", "loss", "d"])
    table = groups[["params", "val_kl"]].mean()
    table["test_mse_mean"] = groups["test_mse"].mean()
    table["test_mse_std"] = groups["test_mse"].std()
    table = table.reset_index()
    table.to_csv(os.path.join(autoencode.RESULTS_DIR, "autoencode_table.csv"), index=False)
    print(table.round(5).to_string(index=False))
    return table


@torch.no_grad()                       # nothing is trained here
def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    data = train.load_data(normalize=False)
    X_train = data["train"][0]
    X, y = data["test"]
    plot_error_vs_d(make_table())
    print_used_latents(X)
    plot_reconstructions(X, y)
    plot_curves()
    plot_latent_map(X, y)
    plot_generated(X_train)
    plot_decoded_grid()
    plot_morph(X, y)


if __name__ == "__main__":
    main()
