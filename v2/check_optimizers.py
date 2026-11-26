"""Proof that our optimizers (optimizers.py) do the same maths as torch.optim.

For each optimizer: make two identical copies of the network, train copy A
with OUR optimizer and copy B with PyTorch's on the same real training batches,
then compare every weight.

  1. float64 on the CPU, 50 steps: rounding errors are tiny, so if the formulas
     are the same the weights must agree to ~1e-12. THIS PROVES THE MATHS.
  2. float32 on the GPU, 1 step: agrees to ~1e-8 (one rounding step).
  3. float32 on the GPU, 50 steps: the difference GROWS (to ~1e-2). Training
     amplifies tiny rounding differences. CONTROL: torch vs torch where ONE
     weight was changed by a factor 1e-7 drifts apart by the same amount, so
     this is normal floating-point behaviour, not a mistake in our formulas.
     Consequence: version 2 results will differ from version 1 about as much
     as two different seeds do, so small v1-vs-v2 differences mean nothing.

Usage:   python v2/check_optimizers.py     -> also writes results/optimizer_check.csv
"""

import copy
import csv
import os

import torch
import torch.nn as nn

import train
from model import FashionCNN

# The learning rates used in the experiments (E2), so the check is realistic.
LR = {"sgd": 0.1, "momentum": 0.01, "nesterov": 0.01, "adagrad": 0.01,
      "rmsprop": 0.001, "adam": 0.001, "adamw": 0.001}


def max_difference(dtype, device, make_a, make_b, X, y, steps, perturb=False):
    """Train two identical networks, one with make_a(params), one with
    make_b(params). Returns (largest weight difference, loss A, loss B) after
    the last step. perturb=True changes ONE weight of B by a factor 1e-7 first."""
    train.set_seed(0)                                    # also makes the GPU deterministic
    model_a = FashionCNN().to(device=device, dtype=dtype)
    model_b = copy.deepcopy(model_a)                     # identical starting weights
    if perturb:
        with torch.no_grad():
            first_weight = next(model_b.parameters())
            first_weight.view(-1)[0] *= 1 + 1e-7
    model_a.eval()                                       # dropout off, so both copies
    model_b.eval()                                       # see exactly the same thing
    opt_a, opt_b = make_a(model_a.parameters()), make_b(model_b.parameters())
    loss_fn = nn.CrossEntropyLoss()

    for step in range(steps):
        # the same batch of 128 real training images for both copies
        x = X[step * 128:(step + 1) * 128].to(device=device, dtype=dtype)
        labels = y[step * 128:(step + 1) * 128].to(device)
        losses = []
        for model, opt in [(model_a, opt_a), (model_b, opt_b)]:
            loss = loss_fn(model(x), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

    diff = max((pa - pb).abs().max().item()
               for pa, pb in zip(model_a.parameters(), model_b.parameters()))
    return diff, losses[0], losses[1]


def main():
    X, y = train.load_data()["train"]
    gpu = train.DEVICE
    rows = []
    print("largest |weight A - weight B|.  MATCH is decided by the first two columns only;")
    print("the f32 50-step columns show normal float32 drift (ours-vs-torch vs the control).\n")
    print(f"{'optimizer':10s} {'f64 CPU':>9s} {'f32 GPU':>9s} | {'f32 GPU 50 steps':>16s} "
          f"{'CONTROL':>9s} | {'loss ours / torch':>18s}  verdict")
    print(f"{'':10s} {'50 steps':>9s} {'1 step':>9s} | {'ours vs torch':>16s} "
          f"{'torch vs':>9s} |")
    print(f"{'':10s} {'':>9s} {'':>9s} | {'':>16s} {'torch+1e-7':>9s} |")
    for name in train.OPTIMIZERS:
        ours = lambda p: train.get_optimizer(name, p, LR[name], 0.9, "scratch")
        theirs = lambda p: train.get_optimizer(name, p, LR[name], 0.9, "torch")
        d64, _, _ = max_difference(torch.float64, "cpu", ours, theirs, X, y, 50)
        d32_1, _, _ = max_difference(torch.float32, gpu, ours, theirs, X, y, 1)
        d32_50, loss_ours, loss_torch = max_difference(torch.float32, gpu, ours, theirs,
                                                       X, y, 50)
        control, _, _ = max_difference(torch.float32, gpu, theirs, theirs, X, y, 50,
                                       perturb=True)
        ok = d64 < 1e-10 and d32_1 < 1e-6
        print(f"{name:10s} {d64:9.1e} {d32_1:9.1e} | {d32_50:16.1e} {control:9.1e} | "
              f"{loss_ours:8.3f} / {loss_torch:.3f}  {'MATCH' if ok else 'DIFFERENT'}")
        rows.append({"optimizer": name, "lr": LR[name],
                     "f64_cpu_50_steps": d64, "f32_gpu_1_step": d32_1,
                     "f32_gpu_50_steps": d32_50, "control_torch_vs_perturbed_torch": control,
                     "loss_ours_after_50": loss_ours, "loss_torch_after_50": loss_torch,
                     "match": ok})

    os.makedirs(train.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(train.RESULTS_DIR, "optimizer_check.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
