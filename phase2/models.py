"""Every network used in Phase 2. Each one is written out layer by layer, top to bottom.

Part A (classify clothing):   MLP, CNN, CNN_BatchNorm, DeepCNN, GapCNN
Part B (compress / generate): AutoEncoder, VAE, MLPAutoEncoder

Shapes in comments are channels x height x width.
Run `python phase2/models.py` to check every shape.
"""

import torch
import torch.nn as nn


def init_weights(model):
    """He (Kaiming) init, the same scheme as Phase 1, for every activation."""
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


# ===================================================== Part A: classification
# One design change at a time:
#   MLP -> CNN (Milestone 1) -> + BatchNorm -> + third block -> + global average pooling
# Two changes have a side effect: the third block also shrinks the input of the
# first Linear layer, and global average pooling removes the 128-unit hidden layer.
# `act` is the activation function (nn.SiLU or nn.GELU).
# `dropout` is the fraction of numbers randomly set to 0 during training.
# Every network ends with 10 class scores; the softmax is inside the loss.

class MLP(nn.Module):
    """No convolutions: sees 784 separate pixels, not shapes. The baseline to beat."""

    def __init__(self, act=nn.SiLU, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                              # 1x28x28 -> 784
            nn.Linear(784, 256), act(),
            nn.Linear(256, 128), act(),
            nn.Dropout(dropout),
            nn.Linear(128, 10),
        )
        init_weights(self)

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """The Phase 1 network: same layers in the same order (the self-check proves it)."""

    def __init__(self, act=nn.SiLU, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), act(),     # 32x28x28  (padding=1 keeps the size)
            nn.Conv2d(32, 32, 3, padding=1), act(),
            nn.MaxPool2d(2),                           # 32x14x14  (pool halves the size)
            nn.Conv2d(32, 64, 3, padding=1), act(),    # 64x14x14
            nn.Conv2d(64, 64, 3, padding=1), act(),
            nn.MaxPool2d(2),                           # 64x7x7
            nn.Flatten(),                              # 3136
            nn.Linear(3136, 128), act(),
            nn.Dropout(dropout),
            nn.Linear(128, 10),
        )
        init_weights(self)

    def forward(self, x):
        return self.net(x)


class CNN_BatchNorm(nn.Module):
    """The CNN above with BatchNorm after every conv (steadier training).
    The convs have no bias: BatchNorm subtracts the mean, which would cancel it."""

    def __init__(self, act=nn.SiLU, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), act(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), act(),
            nn.MaxPool2d(2),                           # 32x14x14
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), act(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), act(),
            nn.MaxPool2d(2),                           # 64x7x7
            nn.Flatten(),
            nn.Linear(3136, 128), act(),
            nn.Dropout(dropout),
            nn.Linear(128, 10),
        )
        init_weights(self)

    def forward(self, x):
        return self.net(x)


class DeepCNN(nn.Module):
    """CNN_BatchNorm plus a third block (128 channels), to detect larger patterns.
    It has FEWER parameters than CNN_BatchNorm: the third pool shrinks 7x7 to 3x3,
    so the first Linear layer gets 1152 inputs instead of 3136."""

    def __init__(self, act=nn.SiLU, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), act(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), act(),
            nn.MaxPool2d(2),                           # 32x14x14
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), act(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), act(),
            nn.MaxPool2d(2),                           # 64x7x7
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), act(),
            nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), act(),
            nn.MaxPool2d(2),                           # 128x3x3 (7 / 2 rounds down)
            nn.Flatten(),                              # 1152
            nn.Linear(1152, 128), act(),
            nn.Dropout(dropout),
            nn.Linear(128, 10),
        )
        init_weights(self)

    def forward(self, x):
        return self.net(x)


class GapCNN(nn.Module):
    """DeepCNN with global average pooling (GAP) instead of the big Linear layer.
    GAP averages each of the 128 feature maps into 1 number, so only a small
    Linear(128, 10) is left at the end."""

    def __init__(self, act=nn.SiLU, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), act(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), act(),
            nn.MaxPool2d(2),                           # 32x14x14
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), act(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), act(),
            nn.MaxPool2d(2),                           # 64x7x7
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), act(),
            nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), act(),
            nn.MaxPool2d(2),                           # 128x3x3
            nn.AdaptiveAvgPool2d(1),                   # 128x1x1  (the average of each map)
            nn.Flatten(),                              # 128
            nn.Dropout(dropout),
            nn.Linear(128, 10),
        )
        init_weights(self)

    def forward(self, x):
        return self.net(x)


# ===================================================== Part B: autoencoders
# Image -> encoder -> d numbers (the "latent code" z) -> decoder -> rebuilt image.
# The AutoEncoder and the VAE use the SAME two functions below, so their
# encoder and decoder are identical: the only difference is the VAE part.

def conv_encoder(act):
    """1x28x28 -> 3136 numbers. Stride 2 halves the size, like a pool."""
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, stride=2, padding=1), act(),     # 32x14x14
        nn.Conv2d(32, 64, 3, stride=2, padding=1), act(),    # 64x7x7
        nn.Flatten(),                                        # 3136
    )


def conv_decoder(d, act):
    """d numbers -> 1x28x28 image in 0..1. The encoder in reverse.
    ConvTranspose2d doubles the size (output_padding=1 makes it exactly double)."""
    return nn.Sequential(
        nn.Linear(d, 3136), act(),
        nn.Unflatten(1, (64, 7, 7)),                                         # 64x7x7
        nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), act(),  # 32x14x14
        nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),          # 1x28x28
        nn.Sigmoid(),                                  # pixels in 0..1, like the input
    )


class AutoEncoder(nn.Module):
    """Squeeze the image into d numbers, then rebuild it from only those."""

    def __init__(self, d, act=nn.SiLU):
        super().__init__()
        self.encoder = conv_encoder(act)
        self.to_z = nn.Linear(3136, d)        # the bottleneck: everything passes through d numbers
        self.decoder = conv_decoder(d, act)
        init_weights(self)

    def encode(self, x):
        return self.to_z(self.encoder(x))

    def forward(self, x):
        return self.decoder(self.encode(x))


class VAE(nn.Module):
    """Like AutoEncoder, but each image becomes a small cloud (mean mu, spread sigma)
    instead of a single point, so random points can be decoded into new images."""

    def __init__(self, d, act=nn.SiLU):
        super().__init__()
        self.encoder = conv_encoder(act)
        self.to_mu = nn.Linear(3136, d)       # centre of the cloud
        self.to_logvar = nn.Linear(3136, d)   # log(sigma^2): any real number, so sigma > 0
        self.decoder = conv_decoder(d, act)
        init_weights(self)

    def encode(self, x):
        h = self.encoder(x)
        return self.to_mu(h), self.to_logvar(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        if self.training:
            # Reparameterization trick: the randomness is in eps, so the
            # gradient can still flow back through mu and sigma.
            sigma = torch.exp(0.5 * logvar)
            z = mu + sigma * torch.randn_like(mu)
        else:
            z = mu                            # at test time: no randomness
        return self.decoder(z), mu, logvar


class MLPAutoEncoder(nn.Module):
    """Same idea as AutoEncoder without convolutions: 784 -> 256 -> d -> 256 -> 784."""

    def __init__(self, d, act=nn.SiLU):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), act(), nn.Linear(256, d))
        self.decoder = nn.Sequential(nn.Linear(d, 256), act(), nn.Linear(256, 784), nn.Sigmoid(),
                                     nn.Unflatten(1, (1, 28, 28)))
        init_weights(self)

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.decoder(self.encode(x))


# ===================================================== self-check
if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model import FashionCNN

    def count(m):
        return sum(p.numel() for p in m.parameters())

    x = torch.rand(4, 1, 28, 28)              # a fake batch of 4 images
    for m in [MLP(), CNN(), CNN_BatchNorm(), DeepCNN(), GapCNN()]:
        assert m(x).shape == (4, 10)
        print(f"{type(m).__name__:14s} params {count(m):,}")

    # CNN() is the Phase 1 network: with the same seed, every weight is identical.
    torch.manual_seed(0); phase1 = FashionCNN()
    torch.manual_seed(0); ours = CNN()
    assert all(torch.equal(a, b) for a, b in
               zip(phase1.state_dict().values(), ours.state_dict().values()))
    print("CNN() has exactly the Phase 1 weights")

    for d in [2, 32, 1024]:
        for m in [AutoEncoder(d), MLPAutoEncoder(d)]:
            rebuilt = m(x)
            assert rebuilt.shape == x.shape and 0 <= rebuilt.min() and rebuilt.max() <= 1
            assert m.encode(x).shape == (4, d)
        rebuilt, mu, logvar = VAE(d)(x)
        assert rebuilt.shape == x.shape and mu.shape == logvar.shape == (4, d)
    for m in [AutoEncoder(32), VAE(32), MLPAutoEncoder(32)]:
        print(f"{type(m).__name__:14s} d=32 params {count(m):,}")
    print("all shape checks passed")
