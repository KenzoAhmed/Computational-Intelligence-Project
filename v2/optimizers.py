"""The 7 optimizers, written from scratch (no torch.optim).

Every optimizer has the same two methods as PyTorch's:
    zero_grad()  clear the gradients before the next backward pass
    step()       update every weight using its gradient

Notation used in the comments, for ONE weight tensor w:
    g   = its gradient (w.grad)
    lr  = learning rate
    t   = how many updates this weight has had (1, 2, 3, ...), kept per weight
          like PyTorch does

The default hyperparameters are the same as PyTorch's, so that
check_optimizers.py can prove each formula matches torch.optim.
"""

import torch


class Optimizer:
    """Shared code: keeps the list of weights and a 'state' dict per weight
    (for buffers like momentum's velocity or Adam's m and v)."""

    def __init__(self, params, lr):
        self.params = list(params)        # model.parameters() can only be read once
        self.lr = lr
        self.state = {p: {} for p in self.params}

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()                      # updating weights must not be recorded for backprop
    def step(self):
        for p in self.params:
            if p.grad is not None:
                self.update(p, p.grad, self.state[p])

    def update(self, w, g, state):
        raise NotImplementedError         # each optimizer below writes its own rule


class SGD(Optimizer):
    """w = w - lr * g"""

    def update(self, w, g, state):
        w -= self.lr * g


class Momentum(Optimizer):
    """v = beta * v + g        (running sum of past gradients: the 'velocity')
       w = w - lr * v"""

    def __init__(self, params, lr, beta=0.9):
        super().__init__(params, lr)
        self.beta = beta

    def update(self, w, g, state):
        if "v" not in state:
            state["v"] = torch.zeros_like(w)
        v = state["v"]
        v.mul_(self.beta).add_(g)         # v = beta * v + g   (in place)
        w -= self.lr * v


class Nesterov(Optimizer):
    """v = beta * v + g
       w = w - lr * (g + beta * v)

    The textbook version takes the gradient at the look-ahead point w - lr*beta*v.
    This is the equivalent rewritten form (Sutskever et al. 2013) that PyTorch
    uses: it only needs the gradient at the current w."""

    def __init__(self, params, lr, beta=0.9):
        super().__init__(params, lr)
        self.beta = beta

    def update(self, w, g, state):
        if "v" not in state:
            state["v"] = torch.zeros_like(w)
        v = state["v"]
        v.mul_(self.beta).add_(g)
        w -= self.lr * (g + self.beta * v)


class Adagrad(Optimizer):
    """s = s + g^2                       (sum of ALL past squared gradients)
       w = w - lr * g / (sqrt(s) + eps)  (big past gradients -> smaller steps)"""

    def __init__(self, params, lr, eps=1e-10):
        super().__init__(params, lr)
        self.eps = eps

    def update(self, w, g, state):
        if "s" not in state:
            state["s"] = torch.zeros_like(w)
        s = state["s"]
        s += g * g
        w -= self.lr * g / (s.sqrt() + self.eps)


class RMSProp(Optimizer):
    """s = alpha * s + (1 - alpha) * g^2   (moving AVERAGE of squared gradients)
       w = w - lr * g / (sqrt(s) + eps)"""

    def __init__(self, params, lr, alpha=0.99, eps=1e-8):
        super().__init__(params, lr)
        self.alpha, self.eps = alpha, eps

    def update(self, w, g, state):
        if "s" not in state:
            state["s"] = torch.zeros_like(w)
        s = state["s"]
        s.mul_(self.alpha).add_((1 - self.alpha) * g * g)
        w -= self.lr * g / (s.sqrt() + self.eps)


class Adam(Optimizer):
    """m = beta1 * m + (1 - beta1) * g       (average gradient: momentum)
       v = beta2 * v + (1 - beta2) * g^2     (average squared gradient: like RMSProp)
       m_hat = m / (1 - beta1^t)             (bias correction: m and v start at 0,
       v_hat = v / (1 - beta2^t)              so early averages are too small)
       w = w - lr * m_hat / (sqrt(v_hat) + eps)"""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps

    def update(self, w, g, state):
        if "m" not in state:
            state["m"] = torch.zeros_like(w)
            state["v"] = torch.zeros_like(w)
            state["t"] = 0
        state["t"] += 1
        m, v, t = state["m"], state["v"], state["t"]
        m.mul_(self.beta1).add_((1 - self.beta1) * g)
        v.mul_(self.beta2).add_((1 - self.beta2) * g * g)
        m_hat = m / (1 - self.beta1 ** t)
        v_hat = v / (1 - self.beta2 ** t)
        w -= self.lr * m_hat / (v_hat.sqrt() + self.eps)


class AdamW(Adam):
    """Adam + DECOUPLED weight decay:
       w = w - lr * weight_decay * w     (shrink the weight directly, separately
       then the normal Adam step          from the gradient)"""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr, betas, eps)
        self.weight_decay = weight_decay

    def update(self, w, g, state):
        w -= self.lr * self.weight_decay * w
        super().update(w, g, state)
