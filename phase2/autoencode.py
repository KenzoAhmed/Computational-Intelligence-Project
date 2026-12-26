"""Part B: train the autoencoders (B.1) and the VAEs (B.2).

One function, train_autoencoder(...), does ALL the training. Every trial is a
call to it with different settings (network, latent size d, loss).

Usage:   python phase2/autoencode.py
Writes:  phase2/results/autoencode/*.csv     one row per epoch, for every run
         phase2/results/autoencode_runs.csv  one row per run
         phase2/saved_models/*.pt            the final weights of every run
"""

import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))      # so we can import Milestone 1's train.py
import train
from models import AutoEncoder, MLPAutoEncoder, VAE

RESULTS_DIR = os.path.join(HERE, "results")
MODELS_DIR = os.path.join(HERE, "saved_models")

NETWORKS = {"AE": AutoEncoder, "MLP_AE": MLPAutoEncoder, "VAE": VAE}
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.001
SEEDS = [0, 1, 2]

# (network, d, training loss)
TRIALS = [
    ("AE", 2, "BCE"), ("AE", 8, "BCE"), ("AE", 32, "BCE"), ("AE", 128, "BCE"),
    ("AE", 1024, "BCE"),                       # B1: latent size (1024 > 784 pixels)
    ("AE", 32, "MSE"),                         # B2: training loss
    ("MLP_AE", 32, "BCE"),                     # B3: encoder/decoder design
    ("VAE", 2, "BCE"), ("VAE", 8, "BCE"), ("VAE", 32, "BCE"), ("VAE", 128, "BCE"),   # B4
]


def run_name(network, d, loss, seed):
    return f"{network}_d{d}_{loss}_s{seed}"


def reconstruction_loss(rebuilt, images, loss):
    """How different is the rebuilt image? Summed over the 784 pixels,
    then averaged over the images in the batch."""
    if loss == "BCE":
        total = F.binary_cross_entropy(rebuilt, images, reduction="sum")
    else:
        total = F.mse_loss(rebuilt, images, reduction="sum")
    return total / len(images)


def kl_loss(mu, logvar):
    """How far is each image's cloud N(mu, sigma^2) from the standard N(0, 1)?
    Summed over the d latent numbers, averaged over the images in the batch."""
    return -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp()) / len(mu)


def compute_losses(model, images, loss):
    """Returns (reconstruction loss, KL loss). KL is 0 for a plain autoencoder."""
    if isinstance(model, VAE):
        rebuilt, mu, logvar = model(images)
        return reconstruction_loss(rebuilt, images, loss), kl_loss(mu, logvar)
    return reconstruction_loss(model(images), images, loss), torch.tensor(0.0)


@torch.no_grad()
def evaluate(model, X, loss):
    """Average (reconstruction loss, KL loss) over a whole set.
    In eval mode the VAE uses z = mu, so there is no randomness."""
    model.eval()
    total_rec, total_kl = 0.0, 0.0
    for images in X.split(1000):
        rec, kl = compute_losses(model, images, loss)
        total_rec += rec.item() * len(images)
        total_kl += kl.item() * len(images)
    return total_rec / len(X), total_kl / len(X)


@torch.no_grad()
def pixel_mse(model, X):
    """Mean squared error per pixel: the SAME score for every model,
    whatever loss it was trained with."""
    model.eval()
    total = 0.0
    for images in X.split(1000):
        rebuilt = model(images)[0] if isinstance(model, VAE) else model(images)
        total += F.mse_loss(rebuilt, images, reduction="sum").item()
    return total / X.numel()


def train_autoencoder(data, network, d, loss, seed):
    """Train one autoencoder or VAE. Returns one row of results."""
    name = run_name(network, d, loss, seed)
    train.set_seed(seed)                       # same seed -> same starting weights
    model = NETWORKS[network](d).to(train.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    X, X_val, X_test = data["train"][0], data["val"][0], data["test"][0]   # no labels needed
    # Own generator, so the VAE's random noise does not change the image order.
    shuffle_gen = torch.Generator().manual_seed(seed)

    curve = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(X), generator=shuffle_gen).to(train.DEVICE)
        for batch in order.split(BATCH_SIZE):
            rec, kl = compute_losses(model, X[batch], loss)
            optimizer.zero_grad()
            (rec + kl).backward()              # the target is the input image itself
            optimizer.step()
        train_rec, train_kl = evaluate(model, X, loss)
        val_rec, val_kl = evaluate(model, X_val, loss)
        curve.append({"epoch": epoch, "train_rec": train_rec, "train_kl": train_kl,
                      "val_rec": val_rec, "val_kl": val_kl})

    train.write_csv(os.path.join(RESULTS_DIR, "autoencode", name + ".csv"), curve)
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, name + ".pt"))
    row = {"network": network, "d": d, "loss": loss, "seed": seed,
           "params": sum(p.numel() for p in model.parameters()),
           "val_rec": val_rec, "val_kl": val_kl,
           "val_mse": pixel_mse(model, X_val), "test_mse": pixel_mse(model, X_test)}
    print(f"{name:20s} val MSE {row['val_mse']:.5f}  test MSE {row['test_mse']:.5f}  "
          f"KL {val_kl:.2f}", flush=True)
    return row


def main():
    os.makedirs(os.path.join(RESULTS_DIR, "autoencode"), exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    data = train.load_data(normalize=False)    # raw pixels in 0..1
    rows = [train_autoencoder(data, network, d, loss, seed)
            for network, d, loss in TRIALS for seed in SEEDS]
    train.write_csv(os.path.join(RESULTS_DIR, "autoencode_runs.csv"), rows)


if __name__ == "__main__":
    main()
