# CSE473 Milestone 1: Experiment Log

*Written 26 Nov 2026. Covers the FIRST round of experiments for Phase One (comparing gradient-descent optimizers).*

> **Update:** this is part 1. Afterwards the experiments were re-run with extra measurements, and a second version using hand-written optimizers was added. **The final results and the PyTorch vs from-scratch comparison are in [`v2/report/EXPERIMENT_LOG_V2.md`](../v2/report/EXPERIMENT_LOG_V2.md).** The numbers below were reproduced exactly in that re-run. The original files are kept in `results_before_extras/`.
>
> **Superseded statements in this file** (the part 2 log has the correct versions):
> - "Too large an lr gives NaN for Momentum/Nesterov but collapse for adaptive methods": the failure *type* isn't reproducible (Momentum lr 0.1 collapsed instead of going to NaN in version 2).
> - "SGD needs 3.7 epochs to reach 88%": with ~0.1-epoch measurement the median is 1.92 (adaptive methods ≈ 1.0).
> - E5 "validation and test point in opposite directions" (one seed): with 3 seeds Adam is slightly ahead on test in both versions, within about one standard deviation, so they're still equivalent.
> - "SGD's best lr is at the edge of the grid": 0.2, 0.5 and 1.0 all diverge, so 0.1 is just below its limit.
> - The figures in `figures/` have been regenerated with the newer `plot.py` (seed bands, extra learning rates).

---

## 0. Summary

- **All 6 experiments (E1–E6) are done.** That is 60 training runs plus one timing benchmark, all on the RTX 5070 laptop GPU with PyTorch's built-in optimizers (`torch.optim`).
- **Every optimizer ends up at about the same accuracy.** At their best learning rate, all except plain SGD reach **92.0–92.2% test accuracy**. The differences are within the noise between seeds. Plain SGD reaches 91.4%.
- **The optimizers differ in speed, stability, overfitting and sensitivity to the learning rate, not in final accuracy.**
  - Adaptive methods (Adam, AdamW, RMSProp) reach 88% validation accuracy in about 1.3 epochs. Momentum takes 2 epochs and SGD 3.7.
  - Adaptive methods also start overfitting earlier: their validation loss is lowest at epochs 4–9, against 10–12 for momentum.
  - Each optimizer only works within a certain range of learning rates. SGD needs a large one; Adam and RMSProp need a small one.
- **The TA-reviewer agent estimated the experiments at 8/10.** It flagged five over-claimed interpretations and some plotting problems, and all of these are fixed in this document and in the figures (section 9). Nothing needed re-running.

---

## 1. Fixed conditions for every run (the "controlled experiment")

| Fixed thing | Value |
|---|---|
| Dataset | Fashion-MNIST: 50,000 train, 10,000 validation (always the same split, seed 0), 10,000 test |
| Preprocessing | Pixels scaled to 0–1, then normalised with the training set's mean and std only |
| Network | `model.py`: 4 conv layers in 2 blocks, then FC 128, dropout 0.3, FC 10. 467,818 weights |
| Starting weights | Loaded from `init_weights/seed{N}.pt`, so every optimizer with the same seed starts from identical weights |
| Loss | Cross-entropy (the softmax is inside the loss) |
| Batch size / epochs | 128 / 15 or 20, unless that is the thing being tested |
| Randomness | Seeds fixed for Python, NumPy, PyTorch and cuDNN. **Re-running gives bit-for-bit identical numbers (checked).** |
| Measurement | Train and validation loss/accuracy are computed over the **whole** set after every epoch, with **dropout off**. Epoch 0 is measured before any training. |
| Test set | Only evaluated in the final runs (E2 and E5). It was **never** used to choose a setting. |
| Optimizer settings | PyTorch defaults, written out in `train.py`: momentum β = 0.9; Adagrad ε = 1e-10; RMSProp α = 0.99, ε = 1e-8; Adam/AdamW β = (0.9, 0.999), ε = 1e-8; AdamW weight decay = 0.01 |

> **For the report:** "training loss" here is measured with dropout off, after each epoch. That is the cleaner measure, so say so explicitly.

---

## 2. E1: Learning-rate sweep

**What changed:** the learning rate, set to 0.1, 0.01, 0.001 and 0.0001 for each of the 7 optimizers.
**What stayed fixed:** everything else (15 epochs, seed 0, batch 128, β = 0.9). That makes 28 runs.
**Purpose:** sensitivity to the learning rate, and finding each optimizer's best learning rate for E2–E5.

### Results: best validation accuracy (✗ = loss became NaN, ▢ = stuck at 10%, which is chance level)

| optimizer | lr 0.0001 | lr 0.001 | lr 0.01 | lr 0.1 | **chosen lr** |
|---|---|---|---|---|---|
| sgd | 0.783 | 0.869 | 0.908 | **0.921** | 0.1 |
| momentum | 0.868 | 0.910 | **0.925** | ✗ | 0.01 |
| nesterov | 0.869 | 0.911 | **0.926** | ✗ | 0.01 |
| adagrad | 0.834 | 0.901 | **0.925** | ▢ | 0.01 |
| rmsprop | 0.918 | **0.923** | ▢ | ▢ | 0.001 |
| adam | 0.919 | **0.925** | 0.899 | ▢ | 0.001 |
| adamw | 0.918 | **0.926** | 0.902 | ▢ | 0.001 |

Figures: `figures/e1_lr_sensitivity.png`, `figures/e1_curves.png`

### What it shows
1. **SGD and the adaptive methods behave in opposite ways.** SGD is bad at a tiny learning rate (78%) and best at the largest one tested. RMSProp, Adam and AdamW still reach about 91.8% at lr 0.0001, but break at large learning rates.
2. **Momentum and Nesterov diverge to NaN at lr 0.1.** Momentum adds up past gradients, so the effective step is about lr / (1 − β) = 0.1 / 0.1 = **1.0**, which is far too large.
3. **The adaptive methods don't produce NaN at large learning rates. They collapse to 10% accuracy, with the loss stuck at ln 10 ≈ 2.30.** A loss of exactly ln 10 means the network outputs **almost the same probability (≈10%) for every class, for every image**, as if it has stopped looking at the input.
   - **Why:** an adaptive method divides each gradient by its own size, so its first step moves *every* weight by a fixed amount, however small the gradient was:
     - Adam (thanks to bias correction) and Adagrad: first step = **1 × lr** per weight.
     - RMSProp (α = 0.99, no bias correction): v₁ = 0.01·g², so the step is lr·g / (0.1·|g|) = **10 × lr** per weight.
   - The FC layer's starting weights are only about ±0.025 (He initialisation: √(2/3136)). A step of 0.1 per weight wipes out what the network started with.
   - **This explains the pattern in the table.** RMSProp collapses at lr 0.01 and Adam/Adagrad at lr 0.1: in both cases the first step is **0.1 per weight**.
   - *Likely mechanism, not verified:* most ReLUs probably become "dead" (always output 0), so the gradients vanish and the network can't recover. We didn't save those weights, so this wasn't checked.
4. **Adagrad is the exception among the adaptive methods.** At lr 0.0001 it only reaches 83.4%, worse than momentum. Its accumulator Σg² only grows, so its steps keep shrinking, which hurts most when the learning rate is already tiny.

### Is it logical? Yes.
Everything matches the theory above. **Limitation:** SGD's best learning rate (0.1) is at the **edge** of the tested range, so an even larger one might be better for SGD. Say this in the report.

---

## 3. E2: Main comparison (the core result)

**What changed:** the optimizer, each at its best learning rate from E1.
**What stayed fixed:** 20 epochs, batch 128. Each optimizer was run with **3 seeds** (0, 1, 2), giving 21 runs. Test accuracy was measured at the end.

### Results (mean over the 3 seeds)

| optimizer | lr | **test acc** (± std) | final train loss | final val loss | lowest-val-loss epoch (per seed) | epochs to 88% val acc (per seed) | seed spread of val acc* |
|---|---|---|---|---|---|---|---|
| sgd | 0.1 | 0.9145 ± 0.0024 | 0.081 | 0.267 | 8, 12, 14 | 2, 3, 6 | **0.018** |
| momentum | 0.01 | 0.9197 ± 0.0024 | 0.044 | 0.282 | 10, 12, 12 | 2, 2, 2 | 0.005 |
| nesterov | 0.01 | 0.9206 ± 0.0028 | 0.048 | 0.280 | 8, 7, 11 | 2, 2, 2 | 0.006 |
| adagrad | 0.01 | **0.9220** ± 0.0020 | 0.065 | **0.229** | 12, 17, 16 | 1, 2, 2 | 0.006 |
| rmsprop | 0.001 | 0.9195 ± 0.0038 | **0.018** | 0.371 | 5, 4, 6 | 1, 2, 1 | 0.006 |
| adam | 0.001 | 0.9195 ± 0.0019 | 0.030 | 0.334 | 8, 6, 9 | 1, 1, 2 | 0.004 |
| adamw | 0.001 | 0.9208 ± 0.0027 | 0.025 | 0.340 | 7, 6, 8 | 1, 1, 2 | 0.006 |

\*Average gap between the best and worst seed's validation accuracy per epoch. Higher means less stable.
Figure: `figures/e2_curves.png`. Full table: `results/e2_table.csv`

### What it shows
1. **Final accuracy is the same for all non-SGD optimizers.** Their test accuracies fall between 0.9195 and 0.9220, with a seed-to-seed std of 0.002–0.004. The gaps are about the size of the noise, so no optimizer can be called the winner. SGD is about 2 std lower, but its learning rate was at the edge of the grid (E1).
2. **Convergence speed:** the adaptive methods reach 88% in 1–2 epochs, momentum and Nesterov in 2, SGD in 2–6.
   - *Caveat:* accuracy was only measured once per epoch, so this is a coarse measure.
3. **Training loss:** RMSProp, AdamW and Adam fit the training set best (0.018–0.030). Adagrad (0.065) is *worse* than momentum (0.044). So "adaptive = lowest training loss" holds for RMSProp, Adam and AdamW, but not Adagrad.
4. **Overfitting starts at different times.** Validation loss reaches its minimum and then rises:
   - RMSProp at epochs 4–6
   - Adam and AdamW at epochs 6–9
   - Momentum at 10–12
   - Adagrad at 12–17

   The faster an optimizer fits the training data, the earlier it starts memorising it.
5. **Adagrad ends with the lowest validation loss.** A likely reason (hypothesis): its effective step size keeps shrinking, so it fits the training data more slowly and overfits less within 20 epochs.
6. **Stability:** SGD has by far the widest spread between seeds (0.018, against about 0.005 for the others). You can see this as the wide blue band in the figure.

### Is it logical? Yes.
Validation loss rises while accuracy stays flat because the network becomes **over-confident on the images it gets wrong**. Cross-entropy punishes confident mistakes heavily, while accuracy only counts right vs wrong.

---

## 4. E3: Momentum

**What changed:** momentum β, set to 0, 0.5, 0.9 and 0.99 for Momentum, and 0.5, 0.9 and 0.99 for Nesterov.
**What stayed fixed:** lr 0.01, 20 epochs, seed 0. That makes 7 runs.
*Nesterov with β = 0 is mathematically plain SGD, which the Momentum β = 0 run already covers, and PyTorch refuses that setting. It was dropped after the first attempt crashed.*

| optimizer | β | effective lr = 0.01/(1−β) | best val acc | final train loss | epochs to 88% |
|---|---|---|---|---|---|
| momentum | 0 (= SGD) | 0.01 | 0.9125 | 0.162 | 6 |
| momentum | 0.5 | 0.02 | 0.9221 | 0.111 | 3 |
| momentum | 0.9 | 0.1 | 0.9248 | 0.038 | 2 |
| momentum | 0.99 | 1.0 | 0.8959 | 0.241 | 3 |
| nesterov | 0.5 | 0.02 | 0.9199 | 0.112 | 3 |
| nesterov | 0.9 | 0.1 | 0.9263 | 0.043 | 2 |
| nesterov | 0.99 | 1.0 | 0.9035 | 0.223 | 2 |

Figure: `figures/e3_momentum.png`

### What it shows
1. Going from β = 0 to 0.5 to 0.9 makes training faster and better. At β = 0.99, training **stalls** around loss 0.24, which fits with overshooting: an effective step of 1.0 is too large.
2. **Important caveat from the TA reviewer:** with the learning rate fixed, raising β also raises the effective step size (see the third column). So E3 alone **mixes up "momentum" and "bigger steps"**.
   - **The fair test is already in E2:** SGD at lr 0.1 vs Momentum at lr 0.01 with β = 0.9 have the *same* effective step size of 0.1.
   - Momentum still wins: test 0.9197 vs 0.9145, 88% in 2 epochs vs 3.7, and a seed spread of 0.005 vs 0.018.
   - So momentum helps beyond just bigger steps. By averaging gradients, it **smooths out the noise** of mini-batches.
3. **Nesterov vs Momentum:** at β = 0.9 they are the same (E2, 3 seeds: 0.9206 vs 0.9197 test). At β = 0.99 Nesterov did better (0.9035 vs 0.8959, with lower training loss in every epoch). Because that's a single seed, it's *suggestive, not proven*. It fits the theory: Nesterov's look-ahead corrects the step before overshooting, which matters most when momentum is large.

### Is it logical? Yes, as long as the effective-lr caveat is stated.

---

## 5. E4: Batch size

**What changed:** the batch size, set to 32, 128 and 512, for Momentum (lr 0.01) and Adam (lr 0.001).
**What stayed fixed:** the learning rate (deliberately **not** rescaled), 20 epochs, seed 0. That makes 6 runs; the two batch-128 runs are reused from E2.

| run | updates per epoch | best val acc | lowest val loss | time per epoch |
|---|---|---|---|---|
| momentum bs 32 | 1563 | 0.9219 | 0.228 | 1.83 s |
| momentum bs 128 | 391 | 0.9248 | 0.223 | 1.46 s |
| momentum bs 512 | 98 | 0.9212 | 0.221 | 1.73 s |
| adam bs 32 | 1563 | 0.9257 | 0.225 | 2.20 s* |
| adam bs 128 | 391 | 0.9261 | 0.230 | 1.48 s |
| adam bs 512 | 98 | 0.9266 | 0.215 | 1.73 s |

\*Partly inflated by the GPU warming up during the long sequence of runs. The fair timing is in E6.
Figure: `figures/e4_batch.png`

### What it shows
1. **Final accuracy barely changes**: within about 0.5%, and only one seed. So it shouldn't be over-interpreted.
2. **Smaller batches give more updates per epoch, so the network fits and overfits sooner.** Adam with batch 32 has its lowest validation loss at epoch 5, then rises to 0.41 by epoch 20, the most overfitting in E4.
3. **Momentum with batch 512 learns slowest per epoch**, because it makes 4× fewer updates than batch 128. Its validation loss is still falling at epoch 20, but that's because **it has trained less**, not because it generalises better. Its training loss is 0.11 vs 0.038.
4. **Surprise: batch 512 is slower per epoch than batch 128** (1.73 s vs 1.46 s). This was re-checked and is reproducible, with cuDNN's deterministic and autotune settings both on and off.
   - *Hypothesis (not proven):* at batch 512 the first layer's output alone is about 51 MB, which no longer fits in the GPU's fast on-chip (L2) cache, so the GPU waits on memory.

### Is it logical? Yes, with the caveats above.

---

## 6. E5: Long training (50 epochs), Momentum vs Adam

**What changed:** epochs = 50.
**Runs:** Momentum (lr 0.01) and Adam (lr 0.001), seed 0, 2 runs. Test accuracy was measured **at epoch 50**, not at the best epoch.
*Check:* the first 20 epochs exactly match the E2 seed-0 runs, so reproducibility is confirmed again.

| | lowest val loss (epoch) | val loss at epoch 50 | train loss at epoch 50 | mean val acc, epochs 21–50 | test acc |
|---|---|---|---|---|---|
| momentum | 0.223 (10) | 0.481 | 0.004 | 0.9252 | 0.9210 |
| adam | 0.230 (8) | 0.521 | 0.005 | 0.9225 | 0.9222 |

Figure: `figures/e5_long.png`

### What it shows
1. **Both overfit heavily.** The training loss goes almost to 0, while the validation loss **doubles** after epoch 8–10. Accuracy stays at about 92%, for the over-confidence reason explained in E2.
2. **Adam is not better than Momentum here.** On validation, Momentum is slightly ahead late in training (0.9252 vs 0.9225). On test it's the other way round (0.9210 vs 0.9222). **The two measures disagree, which is the best evidence that the gap is just noise.** They are equivalent.
3. Adam reaches its best point a little earlier (epoch 8 vs 10) and overfits a little more (0.521 vs 0.481).
4. **Practical lesson:** the best model is around epoch 8–10. Training longer only hurts, and *early stopping* (keeping the epoch with the lowest validation loss) would be the fix.

### Is it logical? Yes.

---

## 7. E6: Computational cost

**First attempt:** epoch times taken from the E2 runs. **The TA reviewer rejected this**, because those 21 runs happened one after another over about 15 minutes. The times crept upwards in run order as the laptop warmed up, so the differences between optimizers were mixed up with drift.

**Fix:** a new script, `benchmark_time.py`, times **one epoch per optimizer in turn (round-robin), 5 rounds**, so any drift affects all optimizers equally. It also measures each optimizer's memory exactly. The results are in `results/e6_timing.csv`.

| optimizer | extra buffers per weight | extra memory | time/epoch, bs 128 | vs SGD | time/epoch, bs 32 | vs SGD |
|---|---|---|---|---|---|---|
| sgd | 0 | 0 MB | 1.383 s ± 0.003 | – | 1.782 s ± 0.003 | – |
| momentum | 1 (velocity) | 1.78 MB | 1.401 s | +1.3% | 1.830 s | +2.7% |
| nesterov | 1 (velocity) | 1.78 MB | 1.406 s | +1.7% | 1.887 s | +5.9% |
| adagrad | 1 (Σg²) | 1.78 MB | 1.412 s | +2.1% | 1.980 s ± 0.13 | +11.1%* |
| rmsprop | 1 (avg g²) | 1.78 MB | 1.405 s | +1.6% | 1.899 s | +6.6% |
| adam | 2 (m and v) | 3.57 MB | 1.422 s | +2.9% | 1.914 s | +7.4% |
| adamw | 2 (m and v) | 3.57 MB | 1.425 s | +3.1% | 1.950 s | +9.4% |

\*Adagrad's batch-32 time was noisy (std 0.13 s), so treat it with care.
Figure: `figures/e6_time.png`

### What it shows
1. **The ranking matches the amount of maths per step:** SGD is cheapest, one-buffer methods come next, and Adam/AdamW are the most expensive.
2. **At batch 128 the difference is small (at most 3%)**, because the forward and backward passes through the network dominate the time. The optimizer update is a tiny part of it.
3. **At batch 32 the difference is larger (up to about 9%)**, because there are 4× more optimizer steps per epoch.
4. **Memory:** each buffer is the size of the model (467,818 weights × 4 bytes = 1.78 MB). That is tiny for this network but would matter for a model with billions of weights.

### Is it logical? Yes.

---

## 8. Draft answers to the 6 required questions (with your evidence)

1. **Why does vanilla SGD converge differently from adaptive methods?**
   SGD uses one global step size for every weight. The step has to be small enough for the steepest direction, which makes it slow in flat directions. It needs a large learning rate (best was 0.1, E1), is the noisiest (seed spread 0.018 vs about 0.005, E2) and the slowest to reach 88% (3.7 epochs vs about 1.3). Adaptive methods scale each weight's step by its own gradient history.
2. **How does momentum improve optimization?**
   It keeps a running average of the gradients. Noise that changes direction cancels out, while consistent directions build up speed. At the same effective step size, Momentum beat SGD in accuracy, speed and stability (E2: 0.9197 vs 0.9145 test; 2 vs 3.7 epochs; spread 0.005 vs 0.018). Too much momentum (β = 0.99) makes training stall (E3).
3. **Why can adaptive learning rates speed up training?**
   Each weight gets its own step size, so rarely-updated or flat directions still move. They reached 88% in about 1.3 epochs (E2) and worked even at lr 0.0001, where SGD only got 78% (E1).
4. **Why is Adam so widely used?**
   It combines momentum (the m buffer) with RMSProp-style scaling (the v buffer), plus bias correction for the first steps. It works over a wide range of learning rates (91.8–92.5% at both 0.0001 and 0.001, E1), and its default lr of 0.001 just works. It also makes fast early progress. *But* it breaks at large learning rates (E1), overfits early (E2/E5), and its final accuracy is no better than Momentum's (E2/E5).
5. **Are adaptive methods always better than SGD with momentum?**
   **No.** Final test accuracy is the same within the noise (E2: Adam 0.9195, Momentum 0.9197; E5: 0.9222 vs 0.9210, with validation pointing the other way). Adaptive methods overfit earlier and use more memory and time (E6). Their advantage is speed early in training and robustness to the choice of learning rate.
6. **How does the learning rate affect convergence and generalization?**
   Too large: divergence to NaN (Momentum/Nesterov) or collapse to chance (the adaptive methods, E1). Too small: very slow progress (SGD at 0.0001 reached 78% after 15 epochs). In between, a larger effective step converges faster but also reaches the overfitting phase sooner (E2: the faster optimizers had their best validation loss earlier). Our runs don't show a strong *final* generalization difference between learning rates, so don't claim one.

---

## 9. TA-reviewer verdicts and what was done about them

The `ta-reviewer` agent checked the work twice.

**Review 1 (pipeline, after Step 1): estimated 8/10.** All four must-fix items were fixed:
- Run names wrongly included "m0.9" for optimizers that don't use momentum.
- `summary.csv` collected duplicate rows when a run was repeated.
- The test set was evaluated in every run, including the learning-rate sweep. That risked choosing settings on test data, so it's now only used with `--test`.
- Relative file paths could silently create a second set of starting weights if run from another folder.

**Review 2 (these experiments): estimated 8/10.** It also ran its own checks: it confirmed that E5's first 20 epochs exactly match E2, and computed RMSProp's first step by hand.

| reviewer finding | what was done |
|---|---|
| E1: the explanation was wrong for RMSProp (its first step is 10 × lr, not 1 × lr) | Fixed in section 2. It now explains why RMSProp breaks 10× earlier |
| E1: Adagrad isn't "good at small lr" | Fixed in section 2 |
| E1: loss ln 10 means a near-uniform output; dead ReLUs not verified | Reworded, and marked as a hypothesis |
| E2: claimed equivalence using best_val_acc (biased, since it also chose the lr) | Now uses **test** accuracy |
| E2: overfitting starts at a different epoch for each optimizer | Per-seed epochs added |
| E3: mixes up momentum with effective step size | Caveat added. The fair comparison (E2: SGD@0.1 vs Momentum@0.01) is used instead |
| E4: "batch 512 overfits less" is really "has trained less" | Reworded. The L2-cache explanation is marked as a hypothesis |
| E5: validation and test disagree on Momentum vs Adam | Stated explicitly as evidence of noise |
| E6: the "Adam 3% slower" number was within drift noise | **New round-robin benchmark** (`benchmark_time.py`) and exact memory measurement |
| Plots: collapsed vs NaN runs looked the same; lines hidden; similar colours | `plot.py` updated: chance line, ✗ vs ▢ markers, dashed Nesterov/AdamW, clearly different colours, zoomed E6 axes |
| AdamW ≈ Adam: why? | With wd = 0.01 and lr = 0.001, the weights shrink by only (1 − 1e-5)^7820 ≈ 7.5% over 20 epochs, too little to matter here |

**Not done (optional):**
- Measuring validation accuracy more often than once per epoch (finer "epochs to 88%").
- Extra seeds for E3/E4/E5.
- Checking for dead ReLUs in the collapsed runs.
- Testing an SGD learning rate above 0.1.

None of these are required. They could go in the report under "limitations".

---

## 10. Questions the TA is likely to ask (practise these)

1. Why does RMSProp collapse at lr 0.01 when Adam survives it? Work out each one's first step. *(Section 2)*
2. Your best Momentum lr is 10× smaller than SGD's. What is the effective step, and does E3 really isolate momentum? *(Section 4)*
3. Why is the collapsed loss exactly ln 10, and why doesn't the network recover?
4. Validation says Momentum beats Adam in E5, but test says the opposite. Which do you believe? *(Section 6)*
5. Validation loss doubles after epoch 10, yet accuracy stays flat. How can both be true? *(Section 3)*
6. Why is Adam's extra cost larger at batch 32 than at batch 128? *(Section 7)*
7. Why does AdamW look the same as Adam here? *(Section 9)*
8. Why load `init_weights/seed0.pt` instead of just calling `manual_seed(0)`? How did you show the runs are reproducible?
9. Why is the epoch-0 loss about 3.0 instead of ln 10 = 2.30? *(He initialisation on the last layer makes the starting scores large: confident but random.)*
10. The last batch has 80 images, not 128. Does it matter? *(Barely: it's 1 of 391 steps, and the same for every optimizer.)*

---

## 11. Problems hit along the way (none affected the results)

1. The first E1 launch didn't start, because the `results/` folder had been deleted and my command checked for it first. It was simply restarted.
2. The automatic "start E2 after E1" waiter never fired, because it searched for its own command text and kept waiting for itself. E2–E5 were started by hand instead.
3. E3 crashed on Nesterov with β = 0, which PyTorch refuses. That run was removed (it's identical to SGD) and the queue resumed. Finished runs are skipped automatically, so nothing was lost.

---

## 12. Files: what exists now

| file | what it is | changed in this session |
|---|---|---|
| `requirements.txt` | Pinned packages (PyTorch cu128). scikit-learn and tqdm removed as unused | new |
| `model.py` | The CNN | new |
| `train.py` | One training run: data, training loop, evaluation, CSV logging. Options: `--optimizer --lr --momentum --batch-size --epochs --seed --test` | new |
| `run_experiments.py` | Runs E1–E5 (`python run_experiments.py all`), skipping finished runs | new |
| `plot.py` | Makes every figure in `figures/` and prints every table | new |
| `benchmark_time.py` | E6 round-robin timing and memory | new |
| `init_weights/seed0-2.pt` | Shared starting weights (should be committed) | new |
| `results/*.csv` | One CSV per run, plus `summary.csv`, `e2_table.csv`, `e6_timing.csv`, and the run logs (`e1.log`, `all.log`, `all2.log`) | new |
| `figures/*.png` | 7 figures (E1 ×2, E2, E3, E4, E5, E6) | new |
| `PLAN.md` | Updated: network design, seed files, `torch.optim` decision, test only with `--test` | edited |
| `.gitignore` | Now keeps `init_weights/*.pt` | edited |

**To reproduce everything from scratch:**
```bash
python run_experiments.py all    # ~35 min of training on the RTX 5070
python benchmark_time.py         # ~3 min
python plot.py                   # figures + tables
```

## 13. What's next
1. **Commit** (locally is fine): `git add -A && git commit -m "Run experiments E1-E6"`
2. **Report:** the material is in sections 2–8 above. The structure the spec requires is problem definition (1 page), methods (2–3 pages, one update rule and intuition per optimizer), results and discussion (use the figures and tables), and an appendix with the code.
3. **Optional:** write your own optimizers in `optimizers.py` and check them against `torch.optim`. The results stay valid if they match.
4. **Presentation slides**, then a final TA-reviewer pass on the report.
