# Milestone 2 log: what was done, what came out, and how to explain it

Part A is classification. Part B is the autoencoder (B.1) and the VAE (B.2).
Every number is the average of 3 seeds unless it says otherwise.

## 1. The results in short

**Part A, test set (10,000 images, used once at the end):**

| Model | Accuracy | Precision | Recall | F1 | Parameters | Seconds per epoch |
|---|---|---|---|---|---|---|
| Milestone 1 CNN, Milestone 1 settings | 92.30% ± 0.23 | 92.31 | 92.30 | 92.27 | 467,818 | 1.48 |
| Milestone 1 CNN, **new training** | 93.94% ± 0.17 | 93.93 | 93.94 | 93.93 | 467,818 | 1.48 |
| **Chosen network** (GapCNN), new training | 93.88% ± 0.11 | 93.87 | 93.88 | 93.87 | **288,170** | 2.08 |

- ± is the standard deviation over the 3 seeds. Seconds were measured without image shifts.
- **Precision:** of all images *called* shirt, how many are shirts? **Recall:** of all *real* shirts, how many did we find? **F1** combines the two. Each is averaged over the 10 classes.
- Recall equals accuracy here because every class has exactly 1,000 test images.

1. **Better training gave the accuracy gain: about 1.6 points.** It means image shifts and a learning rate that decreases over 40 epochs. The curves are in `a_training.png`.
2. **The new network gave no measurable accuracy gain.** It reaches the same level with 38% fewer parameters, but one epoch takes about 40% longer.
3. **No optimizer clearly won.** Adam was ahead, but by less than our 0.3 margin.

**Part B:**

1. The autoencoder copies images better than the VAE at d = 8, 32 and 128. At d = 2 they are equal.
2. The VAE makes more believable new images (judged by eye).

## 2. Part A, step by step

Validation accuracy in %. One setting changes at a time and the winner is kept.
A difference under 0.3 points counts as "no clear winner".

| Step | Results | Kept | Why |
|---|---|---|---|
| A1 network | MLP 89.62, CNN 92.61, + BatchNorm **92.89**, + third block 92.58, + global average pooling 92.61 | global average pooling (GapCNN) | Within 0.3 of the best, so the smallest network wins |
| A2 activation | SiLU 92.61, GELU 92.61 | SiLU | Tie: keep the Milestone 1 choice |
| A3 learning rate | 0.0003: 92.13, 0.001: 92.61, 0.003: **93.12**, 0.01: 93.06 | 0.003 | 0.5 better |
| A4 dropout | 0: 92.94, 0.3: **93.12**, 0.5: 92.99 | 0.3 | No clear winner: keep the current value |
| A5 image shifts | off 93.12, on **93.60** | on | 0.5 better |
| A6 schedule | 20 epochs 93.60, 20 decreasing 94.09, 40 epochs 93.83, 40 decreasing **94.28** | 40 decreasing | 0.7 better. Most of it comes from the decreasing rate (+0.5). Doubling the epochs adds only about 0.2, which is under our margin |
| A7 optimizer | Adam **94.50** (lr 0.01), NAdam 94.29 (lr 0.03), momentum 94.24 (lr 0.3) | Adam, lr 0.01 | No clear winner: keep Adam. Its lr goes from 0.003 to 0.01, the best of its 4 values |
| A8 control | Old CNN with the new training: **94.20** (lr 0.001) | – | Chooses nothing |

### What the control (A8) shows

On validation, the old CNN went from 92.61 to 94.20 just by training it better. The new network reached 94.50.
That lead of 0.30 is right at our margin, and it disappeared on the test set (93.88 against 93.94), so we don't claim it.

What the new network does offer:

- **Fewer parameters:** 288,170 against 467,818.
- **It accepts a wider range of learning rates.** With Adam at 0.01, one of the old CNN's 3 seeds collapsed (it ended at 9.5%, like guessing). At 0.03 all three failed. GapCNN with Adam stayed above 93.9% from 0.001 to 0.03. BatchNorm is the likely reason, but we did not test it separately.

### Which clothes are hard

- **Shirt** is the hardest class for every model. The chosen network finds 80.2% of the real shirts; the Milestone 1 CNN found 74.7%.
- Most missed shirts are called T-shirt (90 of 1,000), coat (51) or pullover (34). At 28×28 pixels in grey, these look alike.
- Trousers, bags and sandals are almost always right (about 99%).

## 3. Part B

Error = mean squared error (MSE) per pixel on the test set. Lower is better. d = how many numbers the image is squeezed into.

| d | Autoencoder | VAE |
|---|---|---|
| 2 | 0.0308 | 0.0307 |
| 8 | 0.0141 | 0.0148 |
| 32 | 0.0073 | 0.0113 |
| 128 | 0.0034 | 0.0115 |
| 1024 | 0.0004 | not run |

The VAE is scored with z = mean, without its random noise. With the noise, its error at d = 32 is 0.0145 instead of 0.0113 (validation, seed 0).

**What do the d numbers keep?** (`b_reconstructions.png`)

- **d = 2:** the rough type and brightness. The autoencoder even turns the dress into trousers.
- **d = 8:** the outline is right, but the "Lee" logo on the pullover is gone.
- **d = 32:** the logo is a dark smudge.
- **d = 128:** the logo is almost readable. In the VAE it never comes back.

So the big shape is kept first and the small details last.

**What does the space look like at d = 2?** (`b_latent_map.png`, `b_decoded_grid.png`)

- Footwear sits apart from the clothes. Trousers and most bags have their own area. Shirts, coats and pullovers overlap, and these are the same classes the classifier confuses.
- The autoencoder's codes spread out to about 8 and −7. The VAE's stay within about ±3 of 0, because the KL loss pulls them there. That is why a random point usually lands somewhere useful.
- The decoded VAE grid is noisy in the bottom right corner, where almost no image lands.

**Other findings**

- **More numbers, better copies** for the autoencoder. d = 1024 is larger than the 784 pixels, so it no longer has to summarise.
- **The VAE stops improving after d = 32.** The KL loss charges for every number used, so it leaves many unused: at d = 128 only 20 of the 128 carry information (seed 0).
- **Training loss (d = 32):** BCE 0.0073, MSE 0.0072. Almost the same.
- **Design (d = 32):** with convolutions 0.0073, without 0.0086. The one without also has 1.7 times the parameters.
- **New images (`b_generated.png`):** random autoencoder codes give broken shapes as d grows. Many VAE images look like clothes, though blurry.
- **Morphing (`b_morph.png`)** looks similar for both. Don't claim that the VAE is smoother.

## 4. How to explain each file

| File | In one or two sentences |
|---|---|
| `models.py` | Every network, layer by layer. Each classifier adds one design change to the one before it |
| `classify.py` | `train_classifier` trains one network with one group of settings. `main` calls it again and again, changing one setting at a time |
| `test_classifier.py` | Loads the saved weights and measures them on the test set. It trains nothing |
| `benchmark_networks.py` | Measures seconds per epoch. The networks take turns, so heat affects them equally |
| `autoencode.py` | `train_autoencoder` trains one autoencoder or VAE. The list `TRIALS` holds every experiment |
| `plot_autoencode.py` | Loads the saved autoencoders and draws the figures |

**The training loop is the same everywhere:** predict → measure the loss → compute gradients → update the weights.

### The new ideas

| Idea | Simple explanation |
|---|---|
| Preprocessing | Part A: subtract the training mean and divide by the training standard deviation, as in Milestone 1. Part B: pixels stay between 0 and 1, because the decoder ends in a sigmoid |
| Cross-entropy | The loss is small when the network gives the right class a high probability. For choosing a class it suits better than MSE, whose gradient can almost vanish when the softmax is confidently wrong |
| BatchNorm | After each convolution, rescale the numbers to about mean 0 and spread 1, so the next layer gets steady inputs. It then learns its own scale and shift. In training it uses the mean and spread of the batch; in evaluation it uses running averages saved during training, which is why `model.eval()` matters |
| Global average pooling | Replace each 3×3 feature map by its average: 1,152 numbers become 128. The big Linear layer before the output is no longer needed. In the Milestone 1 CNN that layer held 86% of the parameters |
| Image shifts | Move each training image by up to 2 pixels at random. The network can't memorise exact positions |
| Decreasing learning rate | Big steps first to learn fast, tiny steps at the end to settle. It follows half a cosine wave |
| NAdam | Adam with Nesterov's look-ahead: it uses the momentum it is about to have, not only the one it has now. The step sizes adapt just like in Adam, so similar results are expected |
| Best epoch | We keep the weights from the epoch with the best validation accuracy, not from the last epoch |
| Autoencoder | Squeeze the image into d numbers, then rebuild it. The target is the image itself |
| VAE | Each image becomes a small cloud (mean and spread), not a point. The KL loss pulls all clouds towards N(0, 1), so a random point can be decoded into an image |
| Reparameterization | z = mean + spread × random noise. The randomness is kept outside, so gradients still reach the mean and the spread |

## 5. Practice questions

1. **Isn't this just Milestone 1 again?** There the network was fixed and the optimizer changed. Here we change the network and how it is trained, then use a control to see which one mattered.
2. **Then why choose the new network, if the old one is as accurate?** The choice was made on validation with a rule fixed beforehand. On validation it led the control by 0.30, right at our margin, and on the test set the lead disappeared. So its advantages are its size and its tolerance of high learning rates. If training time mattered most, the old CNN would be the better choice.
3. **BatchNorm scored highest in A1. Why not use that one?** It led by 0.28, just under our 0.3 margin, and it has 62% more parameters than GapCNN. It was a close decision, and choosing by the best epoch helped GapCNN: its curve jumps the most, and at the last epoch it was 1.3 points behind BatchNorm. With the decreasing learning rate it became steady.
4. **How can fewer parameters be slower?** Parameters are not the same as work. The third block adds two more convolutions and there is BatchNorm to compute, while the removed Linear layer was large but quick.
5. **Is Adam the best optimizer?** It was ahead here: its worst seed (94.44) beats the best NAdam seed (94.43) and the best momentum seed (94.29). But the average lead is under our margin, and the other two were still improving at their highest learning rate. So we keep Adam without calling it a proven winner.
6. **Did you search every combination?** No, we changed one setting at a time. A different order might end somewhere else.
7. **Why not choose with the test set?** Then the test score would no longer be an honest measure of new images.
8. **Is it overfitting?** Some. Training accuracy ends at 99.6% and validation at about 94.4%.
9. **Why is the VAE blurrier?** Its codes are noisy during training and the KL limits how much they can hold, so the decoder learns an average image.
10. **Why not draw autoencoder codes from N(0, 1)?** Nothing trained the autoencoder to use that range. We drew from a normal distribution fitted to its own codes, which is fairer to it. We fitted each number separately and ignored how they depend on each other, which may be part of why its images look broken.
11. **Where does the 0.3 margin come from?** In Milestone 1, Adam's seeds had a spread of about 0.16. Two averages of 3 seeds can then differ by about 0.27 by chance.
12. **The autoencoder's BCE stops near 190 even when the copies are almost perfect. Why not 0?** The pixels are grey, not only 0 or 1. Even a perfect copy has a BCE of about 188 here.
13. **What would happen without the KL loss?** Nothing would pull the clouds towards N(0, 1) or keep them wide, so the VAE would act like an ordinary autoencoder and random points would decode badly.

## 6. Limitations to say openly

- Only 3 seeds. Small differences can be luck.
- "Best validation accuracy" picks the best epoch, so it is optimistic, and most of all for settings with jumpy curves. In A1 it helped GapCNN most (92.61 at the best epoch, 91.25 at the last). With last-epoch scores, BatchNorm would have been chosen. For the final models the gap is under 0.1, so the final comparison is hardly affected.
- A1 compared every network at learning rate 0.001, the old CNN's setting. It may not suit the BatchNorm networks.
- A6, A7 and A8 were added after seeing validation results from earlier steps. In A7, all three optimizers were best at the highest of the first 3 learning rates, so a fourth was added. The control was then best at the lowest of its 4, so 0.0003 was added for it.
- Momentum was included partly because of its Milestone 1 *test* results. It was not chosen, so this did not affect the final model.
- NAdam and momentum are still best at their highest learning rate, so even higher values might help them.
- SiLU and GELU were compared at the first settings only, not at the final ones.
- "New training" is a package. The old CNN was not tested with each part separately.
- The Milestone 1 CNN gets 92.30% here and 92.11% in the Milestone 1 report. Here we use the best-epoch weights, there the last epoch.
- Generated images were judged by eye. There is no score for them.
