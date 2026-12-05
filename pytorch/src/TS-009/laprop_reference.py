import torch

# The reference of the LaProp cases of TS-009 (see README.md). Not a use case: the file name
# does not start with "UC-", so the gt runner does not load it.
#
# torch.optim has no LaProp, so the reference is the algorithm as published:
#
#   Ziyin, L., Wang, Z. T., Ueda, M. (2020). LaProp: Separating Momentum and Adaptivity in
#   Adam. arXiv:2002.04839. Algorithm 1, with the bias corrections of its Proposition 1.
#
#   n_t = nu * n_{t-1} + (1 - nu) * g_t^2
#   m_t = mu * m_{t-1} + (1 - mu) * g_t / (sqrt(n_t / (1 - nu^t)) + eps)
#   theta_{t+1} = theta_t - lr * m_t / (1 - mu^t)
#
# Adam divides the momentum by the root of the second moment; LaProp divides the gradient
# first and takes the momentum of the result.
#
# The authors' own code (github.com/Z-T-WANG/LaProp-Optimizer, laprop.py) writes the same rule
# with the learning rate inside the momentum buffer and the bias corrections as running
# averages. For a learning rate that does not change the two are the same numbers;
# `authors_form` below is that form, and every case asserts the two against each other.
#
# Weight decay is not part of Algorithm 1. The cases have it in the two forms an optimizer of
# this suite can have: decoupled, `theta -= lr * weight_decay * theta` before the step (the
# rule of torch.optim.AdamW), and added to the gradient (the rule of torch.optim.Adam).


class LaProp(torch.optim.Optimizer):
    """Algorithm 1 of the paper, written for one value at a time."""

    def __init__(self, params, lr=4e-4, betas=(0.9, 0.999), eps=1e-15, weight_decay=0.0,
                 decoupled_weight_decay=True):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        decoupled_weight_decay=decoupled_weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            mu, nu = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["n"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                grad = p.grad
                decay = group["weight_decay"]
                if decay != 0 and not group["decoupled_weight_decay"]:
                    grad = grad + decay * p
                state["n"] = nu * state["n"] + (1 - nu) * grad * grad
                normalised = grad / ((state["n"] / (1 - nu ** t)).sqrt() + group["eps"])
                state["m"] = mu * state["m"] + (1 - mu) * normalised
                if decay != 0 and group["decoupled_weight_decay"]:
                    p.mul_(1 - group["lr"] * decay)
                p.sub_(group["lr"] * state["m"] / (1 - mu ** t))


def authors_form(start, gradients, lr, betas=(0.9, 0.999), eps=1e-15):
    """The rule as the authors' code writes it, without weight decay: the learning rate inside
    the buffer, the bias corrections as running averages. Returns the value after every step."""
    beta1, beta2 = betas
    value = start.clone()
    exp_avg = torch.zeros_like(value)
    exp_avg_sq = torch.zeros_like(value)
    exp_avg_lr_1 = 0.0
    exp_avg_lr_2 = 0.0
    after = []
    for grad in gradients:
        exp_avg_sq = exp_avg_sq * beta2 + (1 - beta2) * grad * grad
        exp_avg_lr_1 = exp_avg_lr_1 * beta1 + (1 - beta1) * lr
        exp_avg_lr_2 = exp_avg_lr_2 * beta2 + (1 - beta2)
        step_size = 1 / (exp_avg_lr_1 / lr)
        denom = (exp_avg_sq / exp_avg_lr_2).sqrt() + eps
        exp_avg = exp_avg * beta1 + (1 - beta1) * lr * (grad / denom)
        value = value - step_size * exp_avg
        after.append(value.clone())
    return torch.stack(after)


def assert_matches_authors_form(inputs, params):
    """In float64, Algorithm 1 and the authors' form give the same trajectory to rounding."""
    start = inputs[0].double()
    gradients = [g.double() for g in inputs[1:]]
    betas = (params.get("beta1", 0.9), params.get("beta2", 0.999))
    eps = params.get("eps", 1e-15)

    value = torch.nn.Parameter(start.clone())
    optimizer = LaProp([value], lr=params["lr"], betas=betas, eps=eps)
    ours = []
    for gradient in gradients:
        value.grad = gradient.clone()
        optimizer.step()
        ours.append(value.detach().clone())
    theirs = authors_form(start, gradients, params["lr"], betas, eps)
    assert torch.allclose(torch.stack(ours), theirs, rtol=1e-12, atol=1e-14), (torch.stack(ours), theirs)
