# CSE473 Milestone 1: Experiment Log, SiLU version
## All of Phase One again with SiLU instead of ReLU, plus a ReLU vs SiLU comparison

Branch: `SiLU_Version`. The ReLU version stays unchanged on `main` (its report: `report/EXPERIMENT_LOG.md` and `v2/report/EXPERIMENT_LOG_V2.md`).

---

## 0. Summary

**Why this version exists.** ReLU outputs 0 for every negative input, so it also passes **zero gradient** back through that unit for that image. A unit whose input is negative for *every* image learns nothing at all (a "dead" unit). In the ReLU version, 3.5–18% of units were dead at the end of the good E2 runs, and 68–90% in runs where the learning rate was too high. SiLU(x) = x·sigmoid(x) is smooth and passes a (small) gradient back for negative inputs too, so we tested whether it helps.

**What was done.** Every Phase One experiment (E1–E6) was run again with SiLU, using exactly the same pipeline as the ReLU version. That means 85 training runs, the same figures and tables, and the same starting weights. The only change is the activation function. Then `compare_activations.py` compared the two versions experiment by experiment.

**Main results:**

1. **SiLU does not improve final accuracy.** For the 6 optimizers that trained normally, the SiLU−ReLU test-accuracy difference in E2 is between −0.0015 and +0.0016. That is inside the seed-to-seed noise for every optimizer. Both versions reach about **92.0 ± 0.2% test accuracy**.
2. **SiLU learns faster at the start, consistently.** This may be partly due to the initialisation side effect in §1.2. It reaches 88% validation accuracy sooner for every optimizer:
   - Momentum: 1.51 → 0.92 epochs
   - Nesterov: 1.31 → 0.82
   - Adam and AdamW: 1.00 → 0.61
   - RMSProp: 1.00 → 0.92
   - Adagrad: 1.10 → 1.00

   The same holds for all 10 settings in E3–E4 that are not repeats of E2 (E5's first 20 epochs repeat E2). For the two β=0.99 rows this is measured on the 2 seeds that did not diverge.
3. **The zero-gradient concern was real, and SiLU removes it.** Count the units whose input is negative for every validation image, which are the units that are or would be "dead". In the ReLU E2 runs this is 3.5–18% of all units at the end; in the SiLU runs it is **0–0.5%**.
4. **The price is stability at large learning rates.** With SiLU:
   - plain SGD diverged (NaN) at lr 0.2 for 2 of 3 seeds, and at lr 0.1 for 1 of 3 seeds. ReLU never diverged at lr 0.1.
   - Momentum and Nesterov with β=0.99 diverged for 1 of 3 seeds.
   - Adam and AdamW at lr 0.01 peaked and then collapsed.

   On the other side, Adagrad at lr 0.1 partly survived with SiLU (67.7%) but collapsed with ReLU. So SiLU *moves* the "too large" edge of the learning-rate range rather than simply widening it:
   - it moved down for SGD (E2, 3 seeds), and for Adam and AdamW (E1, one seed only);
   - it moved up for Adagrad;
   - it is unchanged on this grid for Momentum and Nesterov (lr 0.1 gives NaN in both versions) and for RMSProp (lr 0.01 collapses in both).
5. **Cost:** at batch 128, SiLU is about 2–2.5% slower per epoch, measured in the same session and interleaved with ReLU. At batch 32 the difference is within the timing noise.

**Bottom line for the design decision:** I tried SiLU to fix ReLU's zero-gradient problem. It does remove almost all dead units and gets to 88% faster. But it does not give higher accuracy, it is slightly slower, and plain SGD becomes less stable at large learning rates. So both are defensible. ReLU is the safer default for an optimizer comparison, because SGD's results are cleaner with it.

---

## 1. What exactly changed (and what did not)

| file | change |
|---|---|
| `model.py` | The 5 `nn.ReLU()` became `nn.SiLU()`. Kaiming initialisation is kept with the "relu" setting (see 1.2). |
| `train.py` | The dead-ReLU measurement became `negative_input_fractions` (see 1.3). Summary columns were renamed to `neg_input_*`. |
| `plot.py` | Same figures. The dead-ReLU figure became `e1_negative_input.png`, and diverged seeds are labelled in the legends. |
| `run_experiments.py`, `benchmark_time.py` | Only the first comment line changed. The experiments are identical. |
| `compare_activations.py` (new) | All ReLU vs SiLU tables and the 2 comparison figures. |
| `benchmark_activation.py` (new) | ReLU vs SiLU timing, interleaved in one session. |
| `results_relu/`, `figures_relu/` | A copy of main's ReLU results, used only by the comparison. |
| `v2/` | Untouched. It is still the ReLU version with my own optimizers. |

**Network (SiLU version):**
```
Input 1×28×28
→ Conv 32 → SiLU → Conv 32 → SiLU → MaxPool        (32×14×14)
→ Conv 64 → SiLU → Conv 64 → SiLU → MaxPool        (64×7×7)
→ Flatten (3136) → Linear 128 → SiLU → Dropout 0.3 → Linear 10 (logits)
Loss: nn.CrossEntropyLoss (includes the softmax). 467,818 weights, the same as ReLU.
```

### 1.1 Why the comparison is fair
Most of these come from the ReLU version:
- **Same starting weights:** the weights have the same shapes, so `init_weights/seed{0,1,2}.pt` load unchanged.
- **Same data:** the seed-0 50k/10k/10k split, normalised with training-set statistics only.
- **Same randomness:** the seeds, shuffle order and dropout masks are the same.
- **Same experimental setup:** the same lr grid, lr-choice rule (validation only), epochs and test-set rule (only with `--test`).

So for a given seed, a ReLU run and a SiLU run differ only in the activation function. That is also why the E2 comparison is done **seed by seed** (paired).

### 1.2 Initialisation: why Kaiming's "relu" setting was kept
PyTorch's `kaiming_normal_` has no "silu" option. The two choices were:
- **Keep the "relu" setting (chosen):** both versions start from *identical* weights, which is the cleanest control.
- **Re-scale the weights for SiLU:** this would give each version a different start, so two things would change at once.

The side effect, measured on seed 0 with 1000 validation images (`results/relu_vs_silu_start_signal.csv`), is the RMS size of the input to each activation:

| version | conv1 | conv2 | conv3 | conv4 | fc | output (logits) |
|---|---|---|---|---|---|---|
| ReLU | 1.35 | 1.22 | 1.26 | 1.19 | 1.74 | 1.46 |
| SiLU | 1.35 | 1.07 | 1.01 | 0.81 | 1.01 | 0.75 |

The SiLU network starts with a smaller signal: about half the size at the output. Its starting loss is also lower on every seed (2.58 / 3.12 / 4.62 vs ReLU's 3.00 / 4.46 / 5.54). Nothing vanishes or explodes, so training starts normally. But "activation" and "starting signal size" change together, and this is a stated limitation.

### 1.3 The "always-negative input" measurement
For each of the 5 activation layers, this is the fraction of units (conv channels or FC neurons) whose **input is ≤ 0 for every validation image**:
- **Under ReLU** this is exactly the dead-unit number, because a ReLU's output is > 0 exactly when its input is > 0. So the two versions are measured the same way.
- **Under SiLU** such a unit still passes back a small gradient, so it isn't cut off completely. The number shows units that *would* be dead under ReLU; it does not prove they learn. For inputs below about −5, SiLU's gradient is also close to 0.

---

## 2. How to reproduce
```bash
git checkout SiLU_Version
source ~/venvs/cse473/bin/activate
python run_experiments.py all          # E1–E5, 85 runs, ~92 min on the RTX 5070 laptop
python benchmark_time.py               # E6 (SiLU), round-robin
python benchmark_activation.py         # ReLU vs SiLU timing, same session
for s in 0 1 2; do python train.py --optimizer sgd --lr 0.1 --epochs 20 --seed $s --test; done   # supplementary, see 4.2
python plot.py                         # SiLU figures -> figures/, results/e2_table.csv
python compare_activations.py          # ReLU vs SiLU -> results/relu_vs_silu_*.csv, figures/relu_vs_silu_*.png
```
The printed tables are saved in `results/plot_output.txt` and `results/compare_output.txt`.

---

## 3. SiLU version: results (standalone)

### 3.1 E1: learning-rate sweep (31 runs, 15 epochs, seed 0), `figures/e1_lr_sensitivity.png`, `e1_curves.png`

Best validation accuracy:

| optimizer | 0.0001 | 0.001 | 0.01 | 0.1 | 0.2 | 0.5 | 1.0 |
|---|---|---|---|---|---|---|---|
| sgd | 0.7782 | 0.8707 | 0.9097 | 0.9226 | **0.9258** | NaN | NaN |
| momentum | 0.8723 | 0.9130 | **0.9247** | NaN | | | |
| nesterov | 0.8723 | 0.9135 | **0.9269** | NaN | | | |
| adagrad | 0.8459 | 0.9058 | **0.9258** | 0.6767 | | | |
| rmsprop | 0.9209 | **0.9254** | 0.2645 (collapsed) | collapsed | | | |
| adam | 0.9204 | **0.9267** | 0.8899 (collapsed) | collapsed | | | |
| adamw | 0.9197 | **0.9276** | 0.8987 (collapsed) | collapsed | | | |

- **Chosen learning rates** (bold): SGD 0.2, Momentum 0.01, Nesterov 0.01, Adagrad 0.01, RMSProp 0.001, Adam 0.001, AdamW 0.001. They are the same as for ReLU except SGD, where ReLU chose 0.1.
- "Collapsed" means the run peaked and then fell to chance level (10%) with a finite loss. Adam at 0.01 peaked at epoch 2 (0.8899) and AdamW at epoch 5 (0.8987). Both then declined gradually to chance level.

### 3.2 E2: main comparison (7 optimizers × 3 seeds, 20 epochs, test set), `figures/e2_curves.png`, `e2_early.png`, `results/e2_table.csv`

| optimizer | lr | test acc (mean ± std) | best val acc | epochs to 88% (median) | best val-loss epoch (each seed) | diverged |
|---|---|---|---|---|---|---|
| sgd | 0.2 | 0.3748 ± 0.4759 (**seed 0: 0.9243**) | (seed 0: 0.9258) | 0.82 (seed 0 only) | 5 | **2/3** |
| momentum | 0.01 | 0.9210 ± 0.0011 | 0.9245 | 0.92 | 4 8 8 | 0 |
| nesterov | 0.01 | 0.9205 ± 0.0038 | 0.9255 | 0.82 | 6 6 9 | 0 |
| adagrad | 0.01 | 0.9206 ± 0.0012 | 0.9248 | 1.00 | 8 10 9 | 0 |
| rmsprop | 0.001 | 0.9208 ± 0.0005 | 0.9257 | 0.92 | 5 4 4 | 0 |
| adam | 0.001 | 0.9211 ± 0.0033 | 0.9261 | 0.61 | 4 5 4 | 0 |
| adamw | 0.001 | 0.9193 ± 0.0054 | 0.9271 | 0.61 | 4 4 4 | 0 |

- All 6 optimizers that trained normally reach **92.0 ± 0.2% test accuracy**. The differences between them are smaller than the seed noise, so **no ranking** among them is claimed.
- Adam and AdamW are the fastest to 88%, at 0.61 epochs.
- Every optimizer reaches its lowest validation loss early (epochs 4–10). After that the validation loss rises while accuracy stays flat, which is overfitting of confidence, as in the ReLU version.
- In `results/e2_table.csv`, the SGD row's test mean includes the two diverged seeds (0.10 each). Its losses, min-val-loss and curve numbers come from seed 0 only.
- **SGD at its chosen lr (0.2) diverged on seeds 1 and 2 in the very first epoch.** E1 tested only seed 0, which happened to survive. lr 0.2 is right at SGD's stability edge with SiLU. See 4.2 for an SGD comparison at the same lr.

### 3.3 E3: momentum β (lr 0.01, 20 epochs, 3 seeds), `figures/e3_momentum.png`

| setting | best val acc | epochs to 88% (each seed) | diverged |
|---|---|---|---|
| momentum β=0 (= SGD at lr 0.01) | 0.9115 ± 0.0008 | 3.31 4.31 3.31 | 0/3 |
| momentum β=0.5 | 0.9190 ± 0.0024 | 2.00 2.41 2.31 | 0/3 |
| momentum β=0.9 | 0.9245 ± 0.0006 | 0.82 0.92 1.10 | 0/3 |
| momentum β=0.99 | 0.8808 ± 0.0553 | 1.20 3.41 – | **1/3** |
| nesterov β=0.5 | 0.9181 ± 0.0012 | 1.92 2.41 2.41 | 0/3 |
| nesterov β=0.9 | 0.9255 ± 0.0014 | 0.82 1.00 0.82 | 0/3 |
| nesterov β=0.99 | 0.8903 ± 0.0488 | 0.61 0.92 – | **1/3** |

- More momentum is better up to β=0.9: it is faster and more accurate.
- β=0.99 gives an effective step of lr/(1−β) = 1.0, which is too large. Seed 2 diverged in epoch 3 for both momentum types.
- At β=0.99, Nesterov is faster on the seeds that survived (median 0.77 vs 2.31 epochs), as in the ReLU version.

### 3.4 E4: batch size (lr not rescaled, 20 epochs, 3 seeds), `figures/e4_batch.png`

| setting | best val acc | lowest val loss at epochs |
|---|---|---|
| momentum bs 32 / 128 / 512 | 0.9253 / 0.9245 / 0.9202 | [3,3,5] / [4,8,8] / [18,17,18] |
| adam bs 32 / 128 / 512 | 0.9248 / 0.9261 / 0.9256 | [3,3,5] / [4,5,4] / [4,8,8] |

- Smaller batches mean more updates per epoch, so they reach the lowest validation loss sooner.
- Momentum at batch 512 takes 4 times fewer steps and has not finished converging after 20 epochs.
- Adam is much less sensitive to the batch size, because its per-weight scaling makes up for it.

### 3.5 E5: 50 epochs (3 seeds, test set), `figures/e5_long.png`

| optimizer | lowest val loss at epochs | mean val acc, epochs 21–50 | test acc at epoch 50 |
|---|---|---|---|
| momentum (0.01) | [4, 8, 8] | 0.9247 | 0.9239 ± 0.0006 |
| adam (0.001) | [4, 5, 4] | 0.9238 | 0.9205 ± 0.0022 |

Both overfit in loss after about epoch 5, but accuracy stays flat. With SiLU, Momentum ends slightly ahead on test. With ReLU it was Adam (see 4.4). The gap is about 1–2 standard deviations in both versions, so neither version supports a winner.

### 3.6 E6: cost per epoch (round-robin, 5 rounds), `figures/e6_time.png`

| optimizer | bs 128 | bs 32 | optimizer memory |
|---|---|---|---|
| sgd | 1.431 s | 1.907 s | 0 MB |
| momentum / nesterov | 1.447 / 1.451 s | 1.928 / 1.948 s | 1.78 MB |
| adagrad / rmsprop | 1.452 / 1.456 s | 2.044 / 2.002 s | 1.78 MB |
| adam / adamw | 1.468 / 1.473 s | 2.082 / 2.124 s | 3.57 MB |

At batch 128 the ranking is the same as with ReLU. At batch 32 the order of the middle optimizers is within the timing noise (std 0.02–0.09 s). Adam and AdamW cost about 3% more than SGD at batch 128 and 9–11% more at batch 32, because more steps mean more optimizer updates.

### 3.7 Always-negative-input units (`figures/e1_negative_input.png`)

| | at start | end of good E1/E2 runs | end of collapsed E1 runs |
|---|---|---|---|
| SiLU | 0.3–0.6% (fc layer only) | **0–2.2%** (E2: 0–0.5%) | 41–80% (conv4 and fc mostly) |
| ReLU (same measure) | same weights, same value | 0.3–18% (E2: 3.5–18%) | 68–90% |

One run sits in between: Adagrad at lr 0.1 reached 67.7% with 17.8% always-negative units, including 82.8% of conv4, which is a partial collapse. SiLU keeps almost every unit "alive" in the good runs. When a run collapses because the lr is too large, most units end up with negative input either way. **SiLU does not prevent collapse**: a too-large learning rate breaks the network with either activation.

---

## 4. ReLU vs SiLU comparison (`compare_activations.py`)

### 4.1 E1: learning-rate sensitivity (`results/relu_vs_silu_e1.csv`, `figures/relu_vs_silu_e1.png`)
- **Where both versions train normally:** SiLU's best validation accuracy is equal or slightly higher, with differences of −0.005 to +0.012. Most are within +0.004, which is single-seed noise.
- **At the "too large" edge the two differ:**

  | run | ReLU | SiLU |
  |---|---|---|
  | SGD lr 0.2 | NaN | 0.9258 (seed 0) |
  | Adagrad lr 0.1 | collapsed | 0.6767 |
  | Adam lr 0.01 | 0.8994 ok | collapsed |
  | AdamW lr 0.01 | 0.9023 ok | collapsed |
  | RMSProp lr 0.01 | collapsed | collapsed |

  E1 has only one seed. Section 4.2 shows that SiLU's "SGD survives lr 0.2" result was luck of seed 0.
- **Chosen lrs:** identical except SGD (ReLU 0.1, SiLU 0.2).

### 4.2 E2: main comparison (`results/relu_vs_silu_e2.csv`, `figures/relu_vs_silu_e2.png`)
Test accuracy, each version at its own best lr, compared **seed by seed** (same start, same data order):

| optimizer | ReLU | SiLU | SiLU − ReLU per seed | mean diff | rough noise (2·SE) |
|---|---|---|---|---|---|
| momentum | 0.9197 | 0.9210 | +0.0002 −0.0015 +0.0051 | +0.0013 | 0.0040 |
| nesterov | 0.9206 | 0.9205 | −0.0074 +0.0038 +0.0032 | −0.0001 | 0.0073 |
| adagrad | 0.9220 | 0.9206 | −0.0049 +0.0004 +0.0004 | −0.0014 | 0.0035 |
| rmsprop | 0.9195 | 0.9208 | +0.0052 −0.0007 −0.0006 | +0.0013 | 0.0039 |
| adam | 0.9195 | 0.9211 | +0.0014 −0.0007 +0.0040 | +0.0016 | 0.0027 |
| adamw | 0.9208 | 0.9193 | +0.0064 −0.0016 −0.0093 | −0.0015 | 0.0091 |

- No optimizer shows a difference beyond the noise, and the signs are mixed: 3 positive, 3 negative.
- With only 3 seeds this is a rough check, not a significance test. But it is clear there is no accuracy gain.

**Convergence speed** is where SiLU clearly differs. Median epochs to 88% validation:

| | sgd | momentum | nesterov | adagrad | rmsprop | adam | adamw |
|---|---|---|---|---|---|---|---|
| ReLU | 1.92 | 1.51 | 1.31 | 1.10 | 1.00 | 1.00 | 1.00 |
| SiLU | 0.82* | 0.92 | 0.82 | 1.00 | 0.92 | 0.61 | 0.61 |

\*SGD: only 1 seed, at a different lr.

**Dead / always-negative units at the end of E2:** ReLU 3.5–18%, SiLU 0–0.5%.

**SGD at the same lr (supplementary, outside the protocol)** (`results/relu_vs_silu_sgd_lr0.1.csv`). SiLU chose lr 0.2 for SGD and 2 of its 3 seeds diverged, so I also ran SiLU SGD at ReLU's lr of 0.1:

| seed | ReLU test acc | SiLU test acc | ReLU epochs to 88% | SiLU epochs to 88% |
|---|---|---|---|---|
| 0 | 0.9170 | 0.9184 | 1.72 | 0.92 |
| 1 | 0.9141 | 0.9209 | 1.92 | 0.92 |
| 2 | 0.9123 | **diverged in epoch 1** | 4.31 | – |

On the 2 seeds where SiLU-SGD survives, it is slightly better (+0.0014 and +0.0068) and about twice as fast to 88%. But it diverged on one seed even at lr 0.1, where ReLU-SGD was always stable. The failures always happen in the first epoch.

These failures are **not** caused by a worse start: SiLU's starting loss is lower on every seed (1.2). Seed 2, the seed that diverged most often, also starts with the highest loss in both versions. I have not tested *why* SiLU makes the first SGD steps less stable, so I don't claim a cause. One plausible factor is that SiLU's slope can exceed 1 (up to about 1.1), while ReLU's slope is never above 1.

### 4.3 E3–E5 (`results/relu_vs_silu_e3_e4_e5.csv`, `results/relu_vs_silu_e5_test.csv`)
- **Accuracy:** best validation accuracy is the same within ±0.004 for every momentum and batch setting, except β=0.99, where SiLU is lower because one seed diverged.
- **Speed:** SiLU reaches 88% sooner in **all 10** E3–E4 settings that are not repeats of E2. Momentum β=0.9 and the bs-128 rows reproduce the E2 runs, and E5's first 20 epochs repeat E2. For the two β=0.99 rows, this uses the medians of the 2 surviving seeds.
- **Batch size:** the effect is the same in both versions. Momentum with large batches benefits slightly from SiLU (bs 512: 0.9202 vs 0.9172).
- **E5, test at epoch 50:**
  - Momentum: ReLU 0.9198, SiLU 0.9239.
  - Adam: ReLU 0.9231, SiLU 0.9205.
  - The winner flips between versions. That is consistent with the Momentum vs Adam gap being noise, although an activation × optimizer interaction can't be ruled out.

### 4.4 Cost (`results/relu_vs_silu_e6.csv`, `benchmark_activation.py`)
ReLU and SiLU were timed **interleaved in the same session**. The old ReLU timing is from another day and is not comparable.

| | ReLU | SiLU | extra |
|---|---|---|---|
| sgd bs 128 | 1.387 s | 1.417 s | +2.2% |
| adam bs 128 | 1.424 s | 1.460 s | +2.5% |
| sgd bs 32 | 1.832 s | 1.867 s | +1.9% |
| adam bs 32 | 2.048 s | 2.080 s | +1.6% |

The batch-128 gap is clear (std 0.008–0.012 s over 5 rounds). The batch-32 gaps (+0.03 s) are within the noise, because Adam-ReLU at bs 32 has a std of 0.126 s. SiLU needs a sigmoid per value, ReLU only a comparison. On a GPU this is a small cost next to the convolutions.

### 4.5 Which activation to present?
- **For the optimizer comparison (the point of Phase One), ReLU is the cleaner main result.** Every optimizer, including plain SGD, was stable at its chosen lr on all 3 seeds. That makes the E2 table complete.
- **SiLU is the stronger answer to the design question "why not ReLU?".** I measured ReLU's weakness (up to 18% dead units), tried the fix, and found:
  - the dead units are gone and early training is faster;
  - final accuracy is the same;
  - the cost is +2% time and less stability for SGD at large learning rates.

---

## 5. The 6 required questions, with the SiLU evidence

1. **Why does vanilla SGD converge differently from adaptive methods?** SGD uses one global step size, so it needs a large lr and is the most sensitive to it. With SiLU this is even clearer: the best single-seed lr (0.2) diverged on 2 of 3 seeds, and even lr 0.1 failed once. Adaptive methods scale every weight's step by its own gradient history and were stable on all seeds at their chosen lr.
2. **How does momentum improve optimization?** β=0 → 0.5 → 0.9 raised best validation accuracy from 0.9115 to 0.9190 to 0.9245, and cut the epochs to 88% from 3.3 to 2.3 to 0.9. β=0.99 makes the effective step too large: one seed diverged for both Momentum and Nesterov. For Momentum the surviving seeds also got slower (1.20 and 3.41 epochs, vs 0.92 at β=0.9). Nesterov's survivors were not slower (0.61 and 0.92). Nesterov's look-ahead helps most at high β.
3. **Why can adaptive learning rates speed up training?** Adam and AdamW reached 88% in 0.61 epochs, against 0.92 for Momentum. At lr 0.0001 Adam still reached 92.0%, while SGD reached only 77.8% (E1).
4. **Why is Adam so widely used?** It combines momentum with per-weight scaling and works well at its default lr of 0.001 with either activation. It is the fastest early, and the least sensitive to batch size (E4). But its final accuracy is no better than Momentum's (E2, E5), and it collapses at lr 0.01 with SiLU.
5. **Are adaptive methods always better than SGD with momentum?** No. Final test accuracy is the same within noise in both versions, and the E5 "winner" flips between ReLU and SiLU. Adaptive methods cost more memory (3.57 vs 1.78 MB) and time (+1.5–3% at batch 128). Their advantage is early speed and lr robustness.
6. **How does the learning rate affect convergence and generalization?** Too large: NaN (SGD, Momentum, Nesterov) or collapse to chance (the adaptive methods). The collapse leaves most units with always-negative input under both activations. Too small: slow progress. In between, larger effective steps converge faster and reach the overfitting phase sooner. The activation function shifts where "too large" begins, so **the best lr must be re-tuned when the architecture changes**.

---

## 6. TA-reviewer verdicts (this round)

**Review 1 (code, before the runs): no must-fix items; the runs could start.** It confirmed:
- identical starting weights;
- the correct `best_lr` redirect;
- the correct hook;
- that the always-negative measure equals dead-ReLU for ReLU.

| reviewer "should fix" | what was done |
|---|---|
| E6 compared timings from two different days | Replaced by `benchmark_activation.py` (interleaved, same session) |
| E3–E5 table had no lr column; Adam rows showed β=0.9 | Added `lr_relu`/`lr_silu` and per-version diverged counts; β is blank for non-momentum optimizers |
| Unpaired 2·SE test | Changed to paired, seed by seed, and labelled "rough check" |
| "SiLU rescues units" overclaims | Reworded: units that *would* be dead under ReLU; SiLU passes a small gradient (also small below about −5) |
| Report must state the init side effect | Section 1.2, with the start-signal table |

**Found by me after the runs:**
- The SGD E2 divergence. I added labels to the figures and the supplementary lr-0.1 runs.
- A mislabelled column (best-accuracy epoch vs min-loss epoch), now fixed.

**Review 2 (results and report):** see section 9, added after the review.

---

## 7. Limitations
- **Init caveat:** the activation and the starting signal size change together (1.2).
- **E1 uses one seed.** This was enough to choose lrs for ReLU, but for SiLU-SGD it picked an unstable lr. The protocol was kept identical to ReLU's for a fair comparison. In a real study I would pick the lr by the mean over 3 seeds, or take the largest lr that is stable on all seeds, i.e. one step below the edge. Under that rule SiLU-SGD would have needed lr ≤ 0.01–0.05, since 0.1 also failed once. This was not run.
- **3 seeds** give rough noise estimates only.
- **Divergence is seed- and hardware-sensitive.** Which seed blows up can change with tiny numerical differences. The stable finding is "SiLU-SGD at lr ≥ 0.1 is near the edge"; which particular seed fails is not reliable.
- **The cause of SiLU-SGD's first-epoch instability was not tested** (4.2).
- **Only one other activation (SiLU) was tried**, not Leaky ReLU, ELU or GELU.

## 8. Questions the TA may ask (practise these)
1. Why did you switch from ReLU? *(ReLU passes zero gradient for negative inputs. I measured 3.5–18% dead units in E2.)* Did SiLU fix that? *(Yes: 0–0.5%.)* Did it improve accuracy? *(No, within ±0.0016.)*
2. For SiLU, a unit with always-negative input isn't dead. So what does your number mean? *(Units that would be dead under ReLU. SiLU still passes a small gradient, but it is tiny below about −5.)*
3. Why keep Kaiming "relu" initialisation for SiLU, and what does it do to the starting signal? *(Section 1.2.)*
4. Your SGD lr for SiLU diverged on 2 of 3 seeds. Is your lr-selection rule wrong? *(E1 uses one seed. The rule picked the edge of stability. I kept the protocol identical to ReLU's and added a same-lr check.)*
5. Why compare ReLU and SiLU seed by seed? *(Same start, same data order, same dropout masks, so pairing removes most of the seed noise.)*
6. Why is SiLU faster to 88% but not more accurate at the end? *(Not tested. Dead units are not the reason: both versions start from the same weights with under 1% always-negative units. Candidates are SiLU's smoother gradient, and the smaller starting signal and lower starting loss (§1.2), and these two are confounded. The final accuracy seems limited by the network and the data, not by the activation.)*
7. Why is SiLU 2% slower? *(It needs a sigmoid; ReLU only needs a comparison.)*

---

## 9. Final TA review (results and report): estimated 8/10

It checked every table against the data files. Apart from the items below, all numbers matched.

| reviewer finding | what was done |
|---|---|
| Q6 answer "every unit learns from the first steps" contradicted the data (both versions start with <1% always-negative units) | Rewritten as "not tested". The init side effect is named as a confound, and §0.2 is softened |
| Adam/AdamW lr 0.01 "peaked at epoch 1" was wrong (epochs 2 and 5) | Fixed (§3.1) |
| "β=0.99 survivors got slower" is true only for Momentum | Fixed (§5 Q2) |
| `e2_early.png` SGD line averaged diverged seeds | Diverged rows are now dropped from all curves (plot.py `load`); legends and titles say so |
| `e2_table.csv` SGD min-val-loss came from epoch 0 of diverged seeds | Diverged seeds excluded from per-curve numbers; documented in §3.2 |
| `relu_vs_silu_e2.csv` SGD "beyond_noise" was meaningless | Set to NaN when any seed diverged |
| `relu_vs_silu_e2.png` hid that SGD's lr differs | Added to the title |
| "Edge moved down for most optimizers", "all 15 settings", "confirms noise", "SGD better", timing at bs 32 | All reworded to what the data supports (§0, §3.6, §3.7, §4.2–4.4) |
| One sentence on a better lr rule | Added to §7 |
| Not yet the formal report (problem, optimizer maths, code appendix) | Correct: this file is the experiment log. The formal Milestone 1 report is a separate step and should drop §6, §8 and §9 |
