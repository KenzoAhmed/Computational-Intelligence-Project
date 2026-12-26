# CSE473 Milestone 2 (Phase Two): Plan (v3, simplified)

**Topics:** Part A (classification) + Part B (autoencoder B.1, then VAE B.2). The GAN (Part C) is skipped.
B.2 says "extend the Autoencoder" and "compare with the conventional Autoencoder", so B.1 and B.2 are done together.

## Rules for every experiment (fixed before running)

| Rule | Why |
|---|---|
| Same Fashion-MNIST data and 50k / 10k / 10k split as Milestone 1 | The Milestone 1 network becomes a fair baseline |
| One training function per part; a trial = a call with different settings | Nothing is copied, so there is one place to read and explain |
| Every setting is run with 3 seeds | One lucky seed can't decide a winner |
| Change one setting at a time, keep the winner | We know what caused each change. Limitation: combinations are not tested |
| A difference under **0.3% accuracy** is "no clear winner" | Milestone 1's Adam runs had a seed spread of about 0.16%, so two 3-seed averages can differ by about 0.27% by chance |
| Choices use validation accuracy; the test set is used only at the end | The test score stays honest |

## Part A: Classification

**Question:** Milestone 1 fixed the network and compared optimizers. Here we start with Adam and
redesign the network, then improve its training. In the Milestone 1 CNN, one Linear layer holds 86% of the parameters. Can we do as well or better without it?

| # | What changes | Values | How we choose |
|---|---|---|---|
| A1 | Network, one design change at a time | MLP, CNN (Milestone 1), + BatchNorm, + third block, + global average pooling | Within 0.3% of the best: take the **smallest** |
| A2 | Activation | SiLU, GELU | Keep the current value unless another is at least 0.3% better |
| A3 | Learning rate | 0.0003, 0.001, 0.003, 0.01 | same |
| A4 | Dropout | 0, 0.3, 0.5 | same |
| A5 | Image shifts of up to 2 pixels (augmentation) | off, on | same |
| A6 | Training schedule | 20 or 40 epochs, with a constant or slowly decreasing learning rate | same |
| A7 | Optimizer | Adam, **NAdam** (Adam + Nesterov, new here), SGD + momentum (beat Adam in Milestone 1 at 50 epochs); 4 learning rates each | same, comparing each optimizer at its best learning rate |
| A8 | Control: Milestone 1 CNN with the new training settings | 5 learning rates (0.0003 to 0.03) | chooses nothing; shows how much of the gain comes from the network and how much from the training |
| Final | Milestone 1 CNN, the control and the chosen network on the test set | 3 seeds | accuracy, precision, recall, F1 (mean and spread), confusion matrix |

- **ReLU is not repeated.** Milestone 1 already compared ReLU with SiLU: with Adam, test accuracy was equal within noise, but with ReLU 3.5–18% of units ended up inactive for every validation image, against 0–0.5% with SiLU. (ReLU gives a zero gradient when its *input* is negative. It does not remove negative gradients.)
- **Loss:** cross-entropy, the standard loss for choosing one class out of several.
- **No flips:** the shoes all face the same way in this dataset.
- **A6 and A7 were added while A3–A5 were running**, to look for more accuracy. Only validation results had been seen.
- **A7 first had 3 learning rates per optimizer.** All three optimizers were best at the highest one, so one higher value was added for each (0.03 for Adam and NAdam, 0.3 for momentum). A8 was added at the same time. The old CNN then did best at the lowest rate of its list, so 0.0003 was added for it. All of this was done before the test set was used.
- 20 epochs (until A6) and batch size 128, as in Milestone 1. The weights of the best validation epoch are kept.

## Part B.1: Autoencoder

| # | What changes | Values |
|---|---|---|
| B1 | Latent size d | 2, 8, 32, 128 (smaller than the 784 pixels) and 1024 (larger) |
| B2 | Training loss | BCE, MSE (d = 32) |
| B3 | Encoder/decoder design | conv, MLP (d = 32) |

## Part B.2: VAE

| # | What changes | Values |
|---|---|---|
| B4 | Latent size d | 2, 8, 32, 128 |

- The VAE uses the same encoder and decoder functions as the autoencoder.
- Loss = BCE (summed over pixels) + KL (summed over the d latent numbers), averaged over the images.
- **Generating with the autoencoder:** z is drawn from a normal distribution fitted to its own codes. Drawing from N(0, 1) would be unfair, because nothing trained it to use that range.
- Every reconstruction is scored with the same measure, MSE per pixel, whatever the training loss was.
- Pixels stay in 0..1, because the decoder ends in a sigmoid.

**Figures:** reconstructions, loss curves (reconstruction and KL separately), error vs d, 2-D latent map, generated images (AE vs VAE), decoded 2-D grid, morph between two images.

## Files

```
phase2/
├── models.py            every network, written out layer by layer
├── classify.py          Part A training (validation only)
├── benchmark_networks.py  Part A seconds per epoch
├── test_classifier.py   Part A final test: metrics, confusion matrix, figures
├── autoencode.py        Part B training
├── plot_autoencode.py   Part B figures and tables
├── results/  figures/  saved_models/ (weights, not in git)
└── report/PHASE2_LOG.md
```

## Cut on purpose

| Cut | Why |
|---|---|
| Batch size and the other Milestone 1 optimizers | Studied in Milestone 1 |
| Colour datasets, pretrained networks, ResNet | More to explain, not required |
| β-VAE, linear probe, Inception Score | Extra concepts beyond the assignment |

## Steps

1. ✅ Networks and data option
2. ✅ Part A (results in `phase2/report/PHASE2_LOG.md`)
3. ✅ Part B.1 and B.2
4. Formal Milestone 2 report (problem 1 page, methods 2–3 pages, results and discussion, code appendix)
5. Presentation
