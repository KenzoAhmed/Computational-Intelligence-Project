# CSE473 Milestone 1: Plan

**Goal:** Train one small neural network with 7 different optimizers under identical conditions, then measure and explain how they differ.

## Main decisions (kept simple so you can explain them)

| Decision | Choice | Why |
|---|---|---|
| Dataset | **Fashion-MNIST** (70k 28×28 grayscale clothing images, 10 classes) | Small, downloads automatically through torchvision, and harder than MNIST, so the optimizers actually look different |
| Split | 50k train / 10k validation / 10k test | Validation is used for curves and tuning; test is used once at the end |
| Network | VGG-style CNN: [conv3×3(32)→ReLU]×2 → pool → [conv3×3(64)→ReLU]×2 → pool → FC(128)→ReLU→Dropout(0.3) → FC(10) logits. He init, no BatchNorm | ~468k parameters, trains in seconds per epoch. ReLU avoids vanishing gradients; softmax lives inside the cross-entropy loss; no BatchNorm so optimizer differences stay visible |
| Loss | Cross-entropy | Standard for multi-class classification |
| Optimizers | SGD, Momentum, Nesterov, Adagrad, RMSProp, Adam, AdamW | All 6 required ones plus 1 "other adaptive" method |
| Implementation | **`torch.optim`** (allowed by the spec) for all experiments. Optional later: own versions in `optimizers.py`, checked against `torch.optim` | Gets results first; if own versions match `torch.optim`, no rerun is needed. The report must explain every update rule either way |
| Fairness | Fixed seed + **saved starting weights `init_weights/seed{N}.pt`** that every run with that seed loads (seeds 0, 1, 2) | Every optimizer starts from exactly the same point |
| Hardware | Your RTX 5070 laptop GPU | Each run takes about 1–3 min; the full set of experiments is roughly 2–4 hours of compute |

## Files we will build

```
Project/
├── requirements.txt
├── model.py            # the CNN (~20 lines)
├── optimizers.py       # the 7 optimizers from scratch
├── train.py            # data, training loop, logging → results/*.csv
├── run_experiments.py  # runs every experiment below in one go
├── plot.py             # results/*.csv → figures/*.png + a summary table
├── benchmark_time.py  # E6: round-robin timing + optimizer memory → results/e6_timing.csv
├── results/            # one CSV per run (epoch, train_loss, val_loss, val_acc, time)
├── figures/
└── report/
```

## Steps

### Step 0: Setup (~1 h)
- Create a new venv. On the RTX 5070 you need a PyTorch build for CUDA 12.8 or newer (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`).
- `requirements.txt`, `git init`, push to a private GitHub repo (this is how your teammate gets the exact same code).

### Step 1: Training pipeline (~3–4 h) ← the "shared script"
- `model.py`, `train.py` with the command-line options `--optimizer --lr --momentum --batch-size --epochs --seed`.
- Save `init_weights/seed{N}.pt` once per seed; every run loads it. Test set only with `--test` (final runs).
- Test: SGD for 3 epochs, so the loss goes down and a CSV appears.

### Step 2: Own optimizers (OPTIONAL, only if time allows before submission)
- Write the 7 update rules in `optimizers.py`.
- A small test checks that each one gives the same weights as its `torch.optim` version after a few steps. This is proof that your math is right, and a good thing to show the TA.

### Step 3: Experiments (~2–4 h compute, mostly unattended)

| # | Experiment | Runs | Answers |
|---|---|---|---|
| E1 | **Learning-rate sweep**: every optimizer × lr ∈ {0.1, 0.01, 0.001, 0.0001}, 15 epochs | 28 | Sensitivity to learning rate; best lr for each optimizer |
| E2 | **Main comparison**: every optimizer at its best lr, 20 epochs, 3 seeds | 21 | Convergence speed, losses, accuracy, stability (spread across seeds) |
| E3 | **Momentum**: SGD with β ∈ {0, 0.5, 0.9, 0.99}, plus Nesterov vs plain momentum | ~6 | How momentum helps |
| E4 | **Batch size**: {32, 128, 512} for SGD+Momentum and Adam | 6 | Effect of batch size |
| E5 | **Epochs**: best SGD+Momentum vs best Adam for 50 epochs | 2 | Overfitting and generalization (is Adam always better?) |
| E6 | **Cost**: time per epoch for every optimizer, measured round-robin (`benchmark_time.py`), plus optimizer memory | benchmark | Computational cost |

### Step 4: Plots and table (~3 h)
- Train and validation loss curves for each experiment, all optimizers on shared axes.
- Learning-rate sensitivity plot (final val accuracy vs lr, one line per optimizer).
- Summary table: best val acc, final train/val loss, epochs to reach 88% val acc, time per epoch, test accuracy.

### Step 5: Report (~6–8 h)
- Problem definition and importance (1 page).
- Methods: update rule and intuition for each optimizer (2–3 pages).
- Results, plus answers to the 6 required questions using *your* plots as evidence.
- Appendix: code.

### Step 6: TA review and presentation prep (~2–3 h)
- Run the `ta-reviewer` agent, fix what it flags, and practise its discussion questions.
- Short slide deck: setup, key plots, conclusions.

## Time estimate

| | Alone, no help | With Claude helping |
|---|---|---|
| Your hands-on time | ~25–35 h (mostly debugging, plotting and report writing) | ~10–15 h (understanding the code, running it, writing your analysis) |
| Calendar | 2–3 weeks part-time | about 1 week part-time |

The time with help is not shorter because you skip understanding. Make sure you can explain every file, because the TA will ask.

## Team split (if your teammate joins)
- **You:** Steps 1–2 (pipeline + SGD / Momentum / Nesterov), experiments E3, report on momentum methods.
- **Teammate:** `plot.py`, Adagrad / RMSProp / Adam / AdamW, experiment E4, report on adaptive methods.
- **Together:** E1, E2, E5 (split the runs), conclusions, presentation. Run E6 timing on one machine only.
