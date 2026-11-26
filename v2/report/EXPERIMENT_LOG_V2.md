# CSE473 Milestone 1: Experiment Log, part 2
## Version 1 with the extras, Version 2 (my own optimizers), and the comparison

*Written 26 Nov 2026. This continues `report/EXPERIMENT_LOG.md`, which covers the first round of experiments. Read this file for the final state of the project.*

---

## 0. Summary

| | Version 1 (repo root) | Version 2 (`v2/` folder) |
|---|---|---|
| Optimizers | PyTorch's built-in `torch.optim` | **written from scratch** in `v2/optimizers.py` |
| Experiments | E1–E6, now with 4 extras (below) | the same E1–E6 with the same extras |
| Training runs | 85 (93 min of GPU time) | 85 (95 min of GPU time) |
| Results | `results/`, `figures/` | `v2/results/`, `v2/figures/` |

**Main findings:**
1. **My optimizers are algebraically equivalent to PyTorch's.** After 50 training steps in float64, the weights agree to within 5 × 10⁻¹⁴ (section 3).
2. **Both versions reach the same conclusions in every experiment.** Out of 85 shared runs, 84 end the same way (healthy, collapsed or NaN). Healthy runs differ by only 0.13 percentage points on average, with no direction. That is *smaller* than the difference between two seeds (0.19 points). The same learning rate is chosen for all 7 optimizers (section 6).
3. **My optimizers are slower:** about +7% for Adam at batch 128 and +29–39% for Adam/AdamW at batch 32. The reason is how the code runs on the GPU, not the maths, and this was **tested** (section 6.4).
4. **The 4 extras improved the analysis** (section 4):
   - **Dead ReLUs explain the collapses.** 68–90% of all units are dead in every collapsed run.
   - **SGD's learning rate:** 0.2, 0.5 and 1.0 all diverge, so 0.1 really is SGD's best.
   - **3 seeds** now back up the momentum, batch-size and long-training results.
   - **"Epochs to 88%"** is now measured to about 0.1 epoch instead of whole epochs.
5. **Version 1 reproduced itself exactly.** All 60 original runs gave identical numbers when re-run with the extras.

---

## 1. What was done, in order

| # | Step | Result |
|---|---|---|
| 1 | Created `v2/` with its own copies of the model and the **byte-identical** starting weights (checked with SHA-256) | v1 and v2 start from exactly the same point |
| 2 | Wrote the 7 optimizers in `v2/optimizers.py` | about 150 lines including comments |
| 3 | Wrote `v2/check_optimizers.py` to prove they match `torch.optim` | all 7 MATCH (section 3) |
| 4 | **TA review: optimizers.** 9/10, no must-fix items | per-parameter step counter added, Nesterov comment improved, check made stronger |
| 5 | Added the 4 extras to **v1** (`train.py`, `run_experiments.py`) and, as separate copies, to **v2** | v1 still uses only `torch.optim` |
| 6 | Moved the old v1 results to `results_before_extras/` (kept, not deleted) | |
| 7 | **TA review: code, before the long run** | learning-rate picker fixed (runs that peak and then collapse can no longer be chosen), plus small fixes |
| 8 | **Ran everything unattended, one after another:** v1 experiments → v1 timing → v2 experiments → v2 timing (PyTorch vs mine) | no crashes; ~3.3 h of GPU time in total |
| 9 | Checked reproducibility: re-run v1 vs old v1 | **60 / 60 runs identical** |
| 10 | **TA review: v1 results with the extras.** 8.5/10 | dead-unit % now weighted by layer size, wording corrected, starting-weight baseline measured |
| 11 | v2 figures plus `v2/compare_versions.py` (v1 vs v2) | section 6 |
| 12 | **TA review: final** (v2 and the comparison) | section 8 |

**One lesson along the way:** a test run once took 2.9 s per epoch instead of 1.5 s, because a TA-reviewer check was using the GPU at the same moment. From then on, reviewers were told not to run anything on the GPU while experiments were running. So no experiment timing was affected.

---

## 2. How the two versions are organised

```
cse473-ci-project/
├── model.py  train.py  run_experiments.py  plot.py  benchmark_time.py    ← VERSION 1 (torch.optim)
├── init_weights/seed0-2.pt
├── results/   figures/                                                  ← v1 results (with extras)
├── results_before_extras/                                               ← the original v1 results (kept)
├── report/EXPERIMENT_LOG.md                                             ← log, part 1
└── v2/                                                                  ← VERSION 2 (my own optimizers)
    ├── optimizers.py          ← the 7 optimizers, from scratch
    ├── check_optimizers.py    ← proof they match torch.optim
    ├── model.py  train.py  run_experiments.py  plot.py  benchmark_time.py
    ├── compare_versions.py    ← v1 vs v2
    ├── init_weights/          ← identical copies of v1's
    ├── results/   figures/
    └── report/EXPERIMENT_LOG_V2.md   ← this file
```
- **v1 never imports anything from `v2/`.** Its `get_optimizer()` returns only `torch.optim` objects.
- **v2 shares only the downloaded dataset** (`../data`, read-only).
- `v2/train.py --impl torch` also exists, but only so the check and benchmark scripts can compare against PyTorch. Every v2 experiment used `--impl scratch`.

**To reproduce everything:**
```bash
python run_experiments.py all && python benchmark_time.py && python plot.py           # v1, ~1.6 h
python v2/check_optimizers.py                                                         # ~1 min
python v2/run_experiments.py all && python v2/benchmark_time.py && python v2/plot.py  # v2, ~1.7 h
python v2/compare_versions.py                                                         # v1 vs v2
python v2/benchmark_foreach.py                                                        # why v2 is slower, ~3 min
```

---

## 3. The from-scratch optimizers (`v2/optimizers.py`)

Each optimizer is a small class with `zero_grad()` and `step()`, the same interface as PyTorch's, so the training loop didn't change. A shared base class keeps the list of weights and one "state" dictionary per weight for its buffers.

| optimizer | update rule for each weight w with gradient g | buffers |
|---|---|---|
| SGD | w ← w − lr·g | none |
| Momentum | v ← βv + g;  w ← w − lr·v | v |
| Nesterov | v ← βv + g;  w ← w − lr·(g + βv) | v |
| Adagrad | s ← s + g²;  w ← w − lr·g / (√s + ε) | s |
| RMSProp | s ← αs + (1−α)g²;  w ← w − lr·g / (√s + ε) | s |
| Adam | m ← β₁m + (1−β₁)g;  v ← β₂v + (1−β₂)g²;  m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ);  w ← w − lr·m̂ / (√v̂ + ε) | m, v, t |
| AdamW | w ← w − lr·λ·w, then the Adam step | m, v, t |

Defaults are identical to PyTorch's: β = 0.9, α = 0.99, (β₁, β₂) = (0.9, 0.999), ε = 1e-10 (Adagrad) or 1e-8, λ = 0.01.
- Nesterov uses the rewritten form g + βv (Sutskever et al., 2013). It's equivalent to taking the gradient at the look-ahead point, and it's the form PyTorch uses.
- Adam's step counter `t` is kept per weight, as in PyTorch.

### Proof that they match `torch.optim` (`v2/results/optimizer_check.csv`)

**Method:** two identical copies of the network. One is trained with my optimizer, the other with PyTorch's, on the same 50 batches of real training images, with dropout off and the GPU set to deterministic mode. Then every weight is compared.

| optimizer | float64, CPU, 50 steps | float32, GPU, 1 step | float32, GPU, 50 steps | **control**: PyTorch vs PyTorch with ONE weight × (1 + 10⁻⁷) | loss after 50 steps (mine / PyTorch) |
|---|---|---|---|---|---|
| sgd | 1.3e-14 | 3.0e-08 | 1.8e-01 | 1.7e-01 | 0.824 / 0.869 |
| momentum | 2.2e-16 | 1.5e-08 | 1.5e-02 | 2.2e-02 | 0.645 / 0.640 |
| nesterov | 1.1e-15 | 1.5e-08 | 1.1e-01 | 7.0e-02 | 0.662 / 0.652 |
| adagrad | 5.1e-14 | 0.0 | 8.0e-02 | 1.1e-01 | 0.621 / 0.613 |
| rmsprop | 6.9e-15 | 3.0e-08 | 8.0e-02 | 1.1e-01 | 0.615 / 0.618 |
| adam | 2.0e-14 | 1.5e-08 | 1.7e-02 | 2.4e-02 | 0.590 / 0.596 |
| adamw | 3.3e-14 | 1.2e-07 | 2.3e-02 | 2.4e-02 | 0.601 / 0.591 |

**How to read this table:**
- **Column 1 proves the maths is the same.** In float64, rounding errors are tiny, and after 50 steps the weights agree to the 14th decimal place.
- **Column 2:** in float32 on the GPU, one step agrees to the last digit float32 can hold (about 10⁻⁸).
- **Column 3:** after 50 float32 steps the difference grows to about 0.02–0.18. That's not a bug. Training *amplifies* tiny differences, a bit like the "butterfly effect".
  - **The control (column 4) proves it:** PyTorch against itself, with one single weight changed by 0.00001%, drifts apart by the *same* amount.
  - The two versions also reach almost the same loss (column 5).
- **What this means for the experiments:** v2 can't give identical numbers to v1, only numbers that differ about as much as a different seed would. That's exactly what happened (section 6).

---

## 4. Version 1 (PyTorch) with the 4 extras: results

**The extras:**
1. Validation measured about 10× per epoch, so convergence speed is measured to roughly 0.1 epoch.
2. Dead-ReLU measurement at the start and end of each run.
3. SGD learning rates 0.2, 0.5 and 1.0.
4. 3 seeds for E3, E4 and E5.

The measuring time was subtracted from the epoch timing. Measuring uses no randomness, so **it doesn't change the training at all**: all 60 old runs were reproduced exactly.

### 4.1 E1: learning-rate sweep (31 runs)
| optimizer | 0.0001 | 0.001 | 0.01 | 0.1 | 0.2 | 0.5 | 1.0 | chosen |
|---|---|---|---|---|---|---|---|---|
| sgd | 0.783 | 0.869 | 0.908 | **0.921** | NaN | NaN | NaN | 0.1 |
| momentum | 0.868 | 0.910 | **0.925** | NaN | | | | 0.01 |
| nesterov | 0.869 | 0.911 | **0.926** | NaN | | | | 0.01 |
| adagrad | 0.834 | 0.901 | **0.925** | stuck (10%) | | | | 0.01 |
| rmsprop | 0.918 | **0.923** | stuck | stuck | | | | 0.001 |
| adam | 0.919 | **0.925** | 0.899 | stuck | | | | 0.001 |
| adamw | 0.918 | **0.926** | 0.902 | stuck | | | | 0.001 |

**New: SGD above 0.1.** All three larger learning rates diverge to NaN. So SGD's best learning rate lies somewhere in [0.1, 0.2), right below the point where it breaks. The old "best lr is at the edge of the grid" limitation is resolved, to within a factor of 2. Even 0.1 is already borderline: in E2, seed 2 needed 4.3 epochs to reach 88%.

**New: dead ReLUs** (`figures/e1_dead_relu.png`). A unit is "dead" if it outputs 0 for every one of the 10,000 validation images.

| run | conv1 | conv2 | conv3 | conv4 | fc | % of all 320 units | final val acc |
|---|---|---|---|---|---|---|---|
| starting weights (seeds 0 / 1 / 2) | 0 | 0 | 0 | 0 | 0.05 / 0.13 / 0.07 | 1.9 / 5.0 / 2.8% | – |
| adamw lr 0.1 (collapsed) | 0 | 1.00 | 0.97 | **1.00** | **1.00** | 89.4% | 0.101 |
| adam lr 0.1 (collapsed) | 0 | 0.97 | 0.19 | **1.00** | **1.00** | 73.5% | 0.101 |
| rmsprop lr 0.1 (collapsed) | 0.03 | 0.66 | 0.28 | **1.00** | **1.00** | 72.5% | 0.101 |
| adagrad lr 0.1 (collapsed) | 0 | 0.53 | 0.17 | **1.00** | **1.00** | 68.8% | 0.095 |
| rmsprop lr 0.01 (collapsed) | 0 | 0.53 | 0.16 | **1.00** | **1.00** | 68.4% | 0.101 |
| adamw lr 0.01 (damaged) | 0 | 0.72 | 0.63 | 0.63 | 0.32 | 45.0% | 0.890 |
| adam lr 0.01 (damaged) | 0.06 | 0.44 | 0.44 | 0.42 | 0.40 | 38.1% | 0.895 |
| healthy runs | 0 | ~0 | ~0 | ~0 | 0.01–0.41 | 0.6–16% | 0.78–0.93 |

**What it shows:**
- **Every collapsed run has 100% dead units in conv4 and the FC layer.** This explains why the network never recovers. With conv4 entirely dead, no gradient flows back to any earlier layer. The only thing still learning is the final layer's bias, which can only learn "how common is each class": 10% each, which gives exactly loss ln 10 ≈ 2.30.
- *Caveat:* dead units were measured only at the *end*, not at the moment of collapse. So this explains why the network *stays* collapsed; it's consistent with, but doesn't prove, the "first step too large" cause from part 1.
- **Adam and AdamW at lr 0.01 are a halfway case:** 38–45% of units died, and accuracy dropped to about 0.89–0.90 instead of 0.925.
- Units *can* come back: SGD at lr 0.01 ended with fewer dead units than it started with. That happens when earlier layers change the input a dead unit receives.
- *Observation, not explained:* healthy adaptive runs end with more dead FC units (0.23–0.53 in E2) than SGD/Momentum (0.01–0.15), and this doesn't affect accuracy. Momentum also reaches 0.20–0.38 at β = 0.99 or batch 512. One hypothesis: adaptive methods take steps of similar size whatever the gradient size. It's only a hypothesis, and Adam at batch 32 (more steps, fewer dead units) doesn't fit it neatly.

### 4.2 E2: main comparison (7 optimizers × 3 seeds, 20 epochs)
| optimizer | lr | **test acc** | final train loss | final val loss | lowest val loss (epoch per seed) | **epochs to 88%** (each seed → median) | seed spread |
|---|---|---|---|---|---|---|---|
| sgd | 0.1 | 0.9145 ± 0.0024 | 0.081 | 0.267 | 0.234 (8, 12, 14) | 1.72, 1.92, 4.31 → **1.92** | **0.018** |
| momentum | 0.01 | 0.9197 ± 0.0024 | 0.044 | 0.282 | 0.224 (10, 12, 12) | 1.20, 1.51, 1.61 → **1.51** | 0.005 |
| nesterov | 0.01 | 0.9206 ± 0.0028 | 0.048 | 0.280 | 0.220 (8, 7, 11) | 1.10, 1.31, 1.51 → **1.31** | 0.006 |
| adagrad | 0.01 | 0.9220 ± 0.0020 | 0.065 | **0.229** | 0.217 (12, 17, 16) | 0.72, 1.10, 1.20 → **1.10** | 0.006 |
| rmsprop | 0.001 | 0.9195 ± 0.0038 | **0.018** | 0.371 | 0.226 (5, 4, 6) | 0.82, 1.10, 1.00 → **1.00** | 0.006 |
| adam | 0.001 | 0.9195 ± 0.0019 | 0.030 | 0.334 | 0.223 (8, 6, 9) | 0.82, 1.00, 1.31 → **1.00** | 0.004 |
| adamw | 0.001 | 0.9208 ± 0.0027 | 0.025 | 0.340 | 0.222 (7, 6, 8) | 0.82, 1.00, 1.31 → **1.00** | 0.006 |

New figure: `figures/e2_early.png` shows the first 4 epochs in detail.

**What changed from part 1:**
- **The adaptive methods, including Adagrad, are the fastest group** (median about 1.0–1.1 epochs to 88%). The old whole-epoch measure made Adagrad look slower (1.67). That was a rounding artefact.
- **The order within the fast group isn't meaningful.** RMSProp, Adam and AdamW differ by less than one measuring interval (0.1 epoch), and their seed ranges overlap. The same goes for Nesterov vs Momentum (1.31 vs 1.51).
- **SGD is clearly slower.** Its median is 1.92, and its mean of 2.65 is pulled up by seed 2.
- Everything else in part 1's E2 analysis still holds: final accuracy equal within noise, adaptive methods overfit earlier, SGD the least stable.

### 4.3 E3: momentum (now 3 seeds, lr 0.01)
| run | best val acc | final val acc | epochs to 88% (each seed → median) |
|---|---|---|---|
| momentum β=0 (= SGD) | 0.9114 ± 0.0013 | 0.9109 | 3.61, 5.10, 4.72 → 4.72 |
| momentum β=0.5 | 0.9186 ± 0.0030 | 0.9177 | 2.10, 3.20, 3.10 → 3.10 |
| momentum β=0.9 | 0.9251 ± 0.0010 | 0.9224 | 1.20, 1.51, 1.61 → 1.51 |
| momentum β=0.99 | 0.8954 ± 0.0014 | 0.8932 | 2.72, 4.51, 8.00 → 4.51 |
| nesterov β=0.5 | 0.9182 ± 0.0015 | 0.9169 | 2.10, 3.20, 2.92 → 2.92 |
| nesterov β=0.9 | 0.9254 ± 0.0012 | 0.9220 | 1.10, 1.31, 1.51 → 1.31 |
| nesterov β=0.99 | 0.9022 ± 0.0014 | 0.8964 | 1.61, 2.41, 2.10 → 2.10 |

- With 3 seeds, the pattern holds: β from 0 to 0.9 is better, and 0.99 is worse. As in part 1, this partly reflects the effective step size lr/(1−β).
- **Nesterov vs Momentum at β = 0.99 is now supported for *speed*.** All 3 Nesterov seeds reach 88% before all 3 Momentum seeds (median 2.10 vs 4.51 epochs).
- **For *accuracy* the evidence is weak.** Final val acc is 0.8964 vs 0.8932, and the seeds overlap. At β = 0.5 and 0.9, the two are tied.

### 4.4 E4: batch size (now 3 seeds; learning rate not rescaled)
| run | best val acc | lowest val loss at epoch (per seed) | final train loss |
|---|---|---|---|
| momentum bs 32 | 0.9216 ± 0.0002 | 7, 6, 8 | 0.055 |
| momentum bs 128 | 0.9251 ± 0.0010 | 10, 12, 12 | 0.044 |
| momentum bs 512 | 0.9172 ± 0.0036 | 16, 17, 19 | 0.143 |
| adam bs 32 | 0.9254 ± 0.0009 | 5, 6, 6 | 0.029 |
| adam bs 128 | 0.9268 ± 0.0009 | 8, 6, 9 | 0.030 |
| adam bs 512 | 0.9241 ± 0.0022 | 11, 9, 11 | 0.051 |

- **Smaller batches reach their best validation loss (and start overfitting) earlier, in every seed.** It isn't simply "a fixed number of updates", though: for Momentum, the minimum comes after about 10.9k steps at batch 32, 4.4k at 128, and 1.7k at 512.
- **Two effects are mixed together:** more updates per epoch, and more gradient noise (the learning rate wasn't rescaled with the batch size).
- **The minimum values are about equal** (0.22–0.23), and the curves are flat around their minimum, so the exact epoch is a bit noisy.
- Batch 512 with Momentum **has trained less** (train loss 0.143); it doesn't generalise better.

### 4.5 E5: 50 epochs (now 3 seeds)
| | lowest val loss at epoch | val loss at epoch 50 | train loss at epoch 50 | mean val acc, epochs 21–50 | test acc (epoch 50) |
|---|---|---|---|---|---|
| momentum | 10, 12, 12 | 0.454 | 0.008 | 0.9236 | 0.9198 ± 0.0037 |
| adam | 8, 6, 9 | 0.514 | 0.006 | 0.9232 | 0.9231 ± 0.0013 |

**Adam and Momentum are indistinguishable.**
- On test, Adam is slightly ahead (+0.0033). It's also ahead in v2 (+0.0019), so the direction is consistent, but the gap is within about one standard deviation and not significant with 3 seeds (Welch t ≈ 1.5).
- Validation accuracy over epochs 21–50 is a tie (0.9236 vs 0.9232).
- *This replaces part 1's single-seed argument* that "validation and test point in opposite directions".
- Both are heavily overfit at epoch 50: validation loss is 0.45–0.51, against a minimum of about 0.22.

### 4.6 E6: cost (v1, round-robin timing)
| | sgd | momentum | nesterov | adagrad | rmsprop | adam | adamw |
|---|---|---|---|---|---|---|---|
| bs 128, vs SGD | – | +1.4% | +1.6% | +2.0% | +1.6% | **+2.8%** | +3.0% |
| bs 32, vs SGD | – | +1.2% | +4.3% | +5.6% | +5.7% | **+8.0%** | +12.2% |
| extra memory | 0 | 1.78 MB | 1.78 MB | 1.78 MB | 1.78 MB | 3.57 MB | 3.57 MB |

This is the same picture as part 1 (Adam +2.9% / +7.4% then). Among the middle optimizers, the order at batch 32 isn't stable from one benchmark to the next.

---

## 5. Version 2 (my own optimizers): results

v2 ran exactly the same experiments. **Every conclusion in section 4 also holds for v2.** The key numbers:

**E1:** same chosen learning rates for all 7. SGD diverges above 0.1. The adaptive methods collapse at the same learning rates. The one difference is Momentum at lr 0.1: it collapsed to 10% with finite loss (73% of units dead) instead of going to NaN.
- **This corrects part 1.** "Momentum/Nesterov go to NaN, adaptive methods collapse" is *not* a reliable rule. **A learning rate that's too large makes training fail, but whether it fails as NaN or as a dead network stuck at chance depends on tiny rounding differences, so it isn't reproducible.**
- Dead-ReLU picture: identical pattern (collapsed runs 68–90% dead, with conv4 and fc at 100%).

**E2:**
| optimizer | lr | test acc | epochs to 88% (median) | final val loss | seed spread |
|---|---|---|---|---|---|
| sgd | 0.1 | 0.9156 ± 0.0019 | 1.92 | 0.260 | 0.021 |
| momentum | 0.01 | 0.9203 ± 0.0004 | 1.61 | 0.278 | 0.006 |
| nesterov | 0.01 | 0.9203 ± 0.0024 | 1.31 | 0.268 | 0.006 |
| adagrad | 0.01 | 0.9208 ± 0.0009 | 1.20 | 0.233 | 0.006 |
| rmsprop | 0.001 | 0.9212 ± 0.0019 | 1.00 | 0.382 | 0.006 |
| adam | 0.001 | 0.9212 ± 0.0028 | 1.00 | 0.331 | 0.006 |
| adamw | 0.001 | 0.9213 ± 0.0036 | 1.00 | 0.324 | 0.006 |

**E3:** β 0.9 best (0.9249 / 0.9240), β 0.99 worst. Nesterov reaches 88% faster than Momentum at β = 0.99 (median 2.31 vs 5.20 epochs).
**E4:** smaller batch means an earlier validation-loss minimum. Momentum at batch 32/128/512: epochs 5–7 / 8–14 / 18–19. Adam: 4–6 / 4–7 / 10–11.
**E5:** Momentum test 0.9193 ± 0.0024 vs Adam 0.9212 ± 0.0022. Mean val acc over epochs 21–50: 0.9235 vs 0.9236. Indistinguishable again.

Figures: `v2/figures/` (the same 9 figures as v1).

---

## 6. Comparison: PyTorch (v1) vs from scratch (v2)

### 6.1 Correctness
- **Maths: identical** (section 3, float64 column).
- **Learning rates chosen in E1: identical** for all 7 optimizers.

### 6.2 Results, run by run (`v2/results/v1_vs_v2_runs.csv`, `v2/figures/v1_vs_v2_scatter.png`)
| measure | value |
|---|---|
| runs that exist in both versions | 85 |
| same outcome type (healthy / collapsed / NaN) | **84 / 85** (only Momentum lr 0.1: NaN vs collapsed) |
| healthy runs: mean \|v2 − v1\| best val acc | **0.0013** (0.13 points) |
| healthy runs: largest \|v2 − v1\| | 0.0058 |
| healthy runs: mean signed v2 − v1 | **−0.0002**, so no systematic advantage either way |
| healthy runs: mean \|v2 − v1\| *final* val acc (max) | 0.0021 (0.0107, Momentum β 0.99, seed 2) |
| test acc: mean \|v2 − v1\| (max), 27 runs | 0.0026 (0.0065) |
| dead units at the end | same pattern; individual runs differ by up to 11 points (Adam lr 0.01: 38% vs 48%) |
| **baseline: same settings, different seed (v1)** | mean \|Δ best val acc\| **0.0019** (max 0.0071, 54 pairs) |

**So v1 and v2 differ by *less* than two seeds of the same version do**, which is what section 3 predicted.

**One consequence: no ranking among the six non-SGD optimizers.** In v1 the best test accuracy is Adagrad's (0.9220) and Adam/RMSProp are lowest (0.9195). In v2 AdamW/Adam/RMSProp are on top (0.921). The order flips between two implementations of the same maths, so it's noise. Only "SGD is lower and slower" is a real ranking.

### 6.3 The main comparison (E2), test accuracy (`v2/results/v1_vs_v2_e2.csv`, `v2/figures/v1_vs_v2_e2.png`)
| optimizer | v1 PyTorch | v2 mine | difference | noise level (2·SE) | within noise? |
|---|---|---|---|---|---|
| sgd | 0.9145 | 0.9156 | +0.0011 | 0.0035 | yes |
| momentum | 0.9197 | 0.9203 | +0.0006 | 0.0028 | yes |
| nesterov | 0.9206 | 0.9203 | −0.0003 | 0.0043 | yes |
| adagrad | 0.9220 | 0.9208 | −0.0011 | 0.0025 | yes |
| rmsprop | 0.9195 | 0.9212 | +0.0017 | 0.0049 | yes |
| adam | 0.9195 | 0.9212 | +0.0017 | 0.0039 | yes |
| adamw | 0.9208 | 0.9213 | +0.0005 | 0.0052 | yes |

In the figure, the v1 and v2 curves overlap almost completely for every optimizer.

### 6.4 Speed (`v2/results/e6_timing.csv`, PyTorch and mine timed alternately)
| optimizer | bs 128: PyTorch → mine | extra | bs 32: PyTorch → mine | extra |
|---|---|---|---|---|
| sgd | 1.403 → 1.421 s | +1.3% | 1.834 → 1.853 s | +1.0% |
| momentum | 1.423 → 1.452 s | +2.0% | 1.879 → 1.947 s | +3.6% |
| nesterov | 1.419 → 1.471 s | +3.7% | 1.902 → 2.041 s | +7.3% |
| adagrad | 1.436 → 1.485 s | +3.4% | 1.957 → 2.151 s | +9.9% |
| rmsprop | 1.416 → 1.491 s | +5.3% | 1.997 → 2.216 s | +11.0% |
| adam | 1.435 → 1.529 s | **+6.6%** | 1.994 → 2.567 s | **+28.7%** |
| adamw | 1.439 → 1.538 s | +6.9% | 1.988 → 2.772 s | **+39.4%** |

*(At batch 32, PyTorch's timings vary by 0.06–0.14 s, about as much as the SGD and Momentum gaps. So at batch 32 only the Adagrad, RMSProp, Adam and AdamW gaps are clearly real.)* Memory is identical apart from PyTorch's small step counters: the same buffers, 1.78 MB each.

**Why mine is slower, even though the maths is the same: tested with `v2/benchmark_foreach.py`** (`v2/results/foreach_timing.csv`). PyTorch normally updates all 10 weight tensors with a few combined ("foreach") GPU operations. It also has a slow path, `foreach=False`, that loops over the tensors one by one like my code does. Timing all three in rotation:

| Adam, time per epoch | bs 128 | bs 32 |
|---|---|---|
| PyTorch, combined operations (default) | 1.420 s | 2.155 s |
| PyTorch, one tensor at a time (`foreach=False`) | 1.454 s | 2.668 s |
| mine (one tensor at a time) | 1.518 s | 2.979 s |

1. **Looping over tensors explains part of the gap:** about 35% of my Adam overhead at batch 128 and about 60% at batch 32.
2. **The rest comes from my code doing more separate GPU operations per tensor.** I compute `g*g`, `m_hat`, `v_hat`, `sqrt` and the division as separate steps, each creating a temporary result. PyTorch combines these into fewer in-place operations.
3. **SGD has just one operation per tensor,** so all three variants take essentially the same time (1.384 / 1.396 / 1.407 s at batch 128).
4. **The overhead grows faster than the step count for Adam/AdamW:** 6–8× more extra time at batch 32 than at batch 128, for 4× more steps. At batch 32 the GPU has less work per step, so the Python and launch overhead is no longer hidden behind the GPU's computation.

### 6.5 Which to use in the report
| | PyTorch (v1) | mine (v2) |
|---|---|---|
| correctness | reference | proven algebraically equivalent (section 3; tested at the E2 learning rates and β = 0.9) |
| conclusions | | the same in all 6 experiments |
| speed | faster | +1–7% at bs 128, up to +39% at bs 32 |
| what it shows the TA | that you can use a library correctly | **that you understand every formula** |
| explainability | the formula is hidden inside the library | every line is yours to explain |

**Recommendation:** present the **v1 numbers as the main results**, since `torch.optim` is the standard reference. Present **v2 as a separate section**: "I implemented all 7 optimizers myself, proved they match PyTorch, and re-ran every experiment with the same conclusions." Use v2 for the cost comparison only as "a from-scratch implementation pays a launch-overhead price", not as a property of the algorithms themselves.

---

## 7. Updated answers to the 6 required questions (new evidence in **bold**)
1. **Vanilla SGD vs adaptive methods.** One global step size. SGD needs lr 0.1, which sits **right below its divergence point (0.2 → NaN)**. It is slowest to 88% (**median 1.92 vs about 1.0 epochs**) and least stable (seed spread 0.018 vs about 0.005).
2. **Momentum.** At the same effective step, Momentum beats SGD (test 0.9197 vs 0.9145, spread 0.005 vs 0.018). **With 3 seeds: β 0 → 0.5 → 0.9 takes 4.72 → 3.10 → 1.51 epochs to reach 88%.** At β = 0.99 training stalls, and **Nesterov's correction helps there (2.10 vs 4.51 epochs)**.
3. **Adaptive learning rates.** Per-weight step sizes give the fastest start (**about 1.0 epoch to 88%, measured to 0.1 epoch**) and robustness at small learning rates. The flip side is a fixed-size first step that **kills ReLU units at large learning rates (68–90% dead in collapsed runs)**.
4. **Adam.** Momentum plus RMSProp scaling plus bias correction. It works at both 0.0001 and 0.001 and is fast early. But it is no better at the end (**E5 with 3 seeds: slightly ahead on test in both versions, but within about one standard deviation**), and it overfits earlier.
5. **Always better than SGD+momentum? No.** Final test accuracy is the same within noise in E2 and E5 (**now 3 seeds**), in **both implementations**. Even the order among the adaptive methods flips between v1 and v2.
6. **Learning rate.** Too large: training fails, **either as NaN or as a dead network stuck at chance, and which one happens isn't reproducible** (Momentum at lr 0.1: NaN in v1, collapse in v2). Too small: slow. A larger effective step reaches the overfitting phase sooner (E2, E4). No strong *final* generalisation difference was found.

---

## 8. TA-reviewer verdicts in this round

| review | estimated grade | main findings → what was done |
|---|---|---|
| 1. From-scratch optimizers | **9/10**, no must-fix | Confirmed all 7 rules against PyTorch's source, with its own extra controls. → per-weight step counter `t`; Nesterov comment explains the rewritten form; check now has a perturbation control for every optimizer, reports the losses, and states that only columns 1–2 decide MATCH |
| 2. Code before the long run | (no grade) | **Must fix:** the learning-rate picker could choose a run that peaked and then collapsed. → collapsed runs excluded. Also: no fake "100% dead" after NaN runs; failure-proof job chaining with separate logs; stale comments fixed |
| 3. v1 results with extras | **8.5/10** | Dead-unit % was an unweighted layer average → now weighted by unit count. "Dead units can never revive" contradicted the data → reworded. Baseline at initialisation → measured. Hidden NaN markers, medians, missing min-val-loss column → fixed. Several claims toned down (see sections 4.1–4.5) |
| 4. Final: v2 and comparison | **9/10 for the whole Milestone 1 experimental work** | Re-ran the comparison and got the same numbers. **Must fix:** (a) part 1's "Momentum → NaN, adaptive → collapse" is contradicted by v2 → reworded: the failure type isn't reproducible; (b) "overhead scales 4× with steps" didn't match the data, and (c) the "foreach" cause was untested → **tested with `benchmark_foreach.py`**: it explains 35–60% of the gap, and the rest is extra temporary operations. **Should fix:** add final-acc, test-acc and seed-baseline comparisons → added (v1–v2 difference is *smaller* than seed-to-seed); state no ranking among the 6 non-SGD methods → added; update the E5 argument to 3 seeds → done; "algebraically equivalent"; memory "apart from step counters" |

Grades over the project: part 1 pipeline 8/10, part 1 experiments 8/10; this round: optimizers **9/10**, v1 extras **8.5/10**, final **9/10**. Every must-fix item was fixed. No experiment had to be re-run because of a review.

---

## 9. Limitations that remain
- SGD's best learning rate is only pinned down to within a factor of 2 ([0.1, 0.2)), with one seed in E1.
- E1 itself uses one seed.
- "Epochs to 88%" is measured at intervals of about 0.1 epoch; differences smaller than that aren't meaningful.
- Dead units are measured at the start and end of a run, not during it.
- E4 doesn't rescale the learning rate with the batch size, so batch size and gradient noise are mixed together.
- One small dataset (Fashion-MNIST) and one network. The conclusions may differ on harder data.

---

## 10. Questions the TA may ask about this round (practise these)
1. Your float32 weights differ by 0.18 after 50 steps. How do you know that isn't a bug? *(The float64 column, plus the perturbation control.)*
2. Derive g + βv from the textbook Nesterov look-ahead rule.
3. What would go wrong on Adam's first step without bias correction? Why does RMSProp get away without it?
4. What happens if you delete `@torch.no_grad()` from `step()`?
5. Your optimizers are 29–39% slower for Adam at batch 32 but only about 7% at batch 128. Why, if the maths is the same?
6. If conv4 is 100% dead, what is the gradient on conv1, and which parameter is still learning? Why does that give exactly loss ln 10?
7. Your dead-unit number: what percentage of the 320 units is dead in Adam at lr 0.01? *(38.1%)*
8. Why does SGD at lr 0.01 end with fewer dead units than it started with?
9. Validation favours Momentum in E5, while test favours Adam. Which do you believe?
10. Your Nesterov β = 0.99 advantage: does it hold for final accuracy, or only for speed?

---

## 11. Files changed or created in this round
| file | status |
|---|---|
| `train.py` (v1) | **edited**: 10× validation per epoch, dead-ReLU measurement, new summary columns. Optimizers unchanged (`torch.optim` only) |
| `run_experiments.py` (v1) | **edited**: SGD lr 0.2/0.5/1.0, 3 seeds for E3–E5, safer learning-rate picker |
| `plot.py` (v1) | **rewritten**: seed bands, dead-ReLU figure, early-epochs figure, weighted dead %, medians; works for both versions |
| `benchmark_time.py` (v1) | **edited** (1 line) to fit the updated training function |
| `results/`, `figures/` (v1) | **regenerated** (the old results are kept in `results_before_extras/`) |
| `v2/optimizers.py` | **new**: the 7 optimizers |
| `v2/check_optimizers.py` | **new**: proof of correctness |
| `v2/train.py`, `v2/run_experiments.py`, `v2/plot.py`, `v2/benchmark_time.py` | **new**: v2 copies (from-scratch optimizers, PyTorch-vs-mine benchmark) |
| `v2/compare_versions.py` | **new**: v1 vs v2 |
| `v2/benchmark_foreach.py` | **new**: tests why mine is slower (PyTorch combined vs looped vs mine) |
| `v2/model.py`, `v2/init_weights/` | **new**: identical copies |
| `v2/results/`, `v2/figures/`, `v2/report/` | **new** |

## 12. What's next
1. **Commit** (locally is fine): `git add -A && git commit -m "Version 2: own optimizers, extras, v1 vs v2 comparison"`
2. **Write the report.** Main results from v1 (sections 4.1–4.6). Methods: the update-rule table in section 3. A short section on your own implementation and the comparison (section 6). Answers to the questions from section 7.
3. **Make the presentation slides.**
