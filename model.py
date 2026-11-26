"""The CNN used for every optimizer experiment (Fashion-MNIST, 10 classes)."""

import torch
import torch.nn as nn


class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Block 1: learns low-level patterns (edges, textures).
        # padding=1 keeps the size at 28x28; MaxPool halves it.
        # Shape: 1x28x28 -> 32x14x14
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        # Block 2: combines those patterns into parts (collars, sleeves, heels).
        # Shape: 32x14x14 -> 64x7x7
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        # Classifier: turns the 64x7x7 feature maps into 10 class scores.
        self.classifier = nn.Sequential(
            nn.Flatten(),                 # 64*7*7 = 3136 numbers per image
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),            # randomly zeroes 30% of features (training only)
            nn.Linear(128, 10),           # raw scores ("logits"), NO softmax here:
                                          # nn.CrossEntropyLoss applies softmax itself
        )

        self.init_weights()

    def init_weights(self):
        # He (Kaiming) initialization: designed for ReLU, keeps the signal
        # from shrinking or exploding as it passes through the layers.
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        return self.classifier(x)


# Quick self-check: run `python model.py`
if __name__ == "__main__":
    model = FashionCNN()
    x = torch.randn(4, 1, 28, 28)          # a fake batch of 4 images
    print("block1 out:", model.block1(x).shape)
    print("block2 out:", model.block2(model.block1(x)).shape)
    print("logits:    ", model(x).shape)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}")
