import mpmath
import torch

# Shared by the UC files of TS-022 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.
#
# The reference is not torch.nn.functional.kl_div or cross_entropy with probabilities: both
# form q - p from two probabilities (see README.md). The function below is the form of Barron
# et al. (2026) in float64, and every case is asserted against 50-digit arithmetic.

mpmath.mp.dps = 50


def distillation(student, teacher, temperature):
    """Per row, class dimension last: (T² · KL(p ‖ q), T · (q − p)) from the logits.

    p = softmax(teacher / T), q = softmax(student / T), δ = (student − teacher) / T:
    d = δ − Σ p δ;  KL = log1p(Σ p · expm1(d));  s = d − KL = log(q / p);
    u = p · expm1(s), and q − p where |s| ≥ 1;  q − p = u − q · Σ u.
    """
    p = torch.softmax(teacher / temperature, dim=-1)
    q = torch.softmax(student / temperature, dim=-1)
    delta = (student - teacher) / temperature
    d = delta - (p * delta).sum(dim=-1, keepdim=True)
    kl = torch.log1p((p * torch.expm1(d)).sum(dim=-1, keepdim=True))
    s = d - kl
    u = torch.where(s.abs() < 1, p * torch.expm1(s.clamp(-1, 1)), q - p)
    difference = u - q * u.sum(dim=-1, keepdim=True)
    return temperature ** 2 * kl.squeeze(-1), temperature * difference


def _mp_softmax(row, temperature):
    scaled = [v / temperature for v in row]
    top = max(scaled)
    e = [mpmath.exp(v - top) for v in scaled]
    total = mpmath.fsum(e)
    return [v / total for v in e]


def distillation_case(student, teacher, temperature=1.0, reduction="mean"):
    """A distillation case: ([student, teacher], loss, seed of the backward pass).

    Both inputs are float32 values; everything is computed from those values in float64. Only
    the student gets a gradient. The seed is all ones, so the stored gradient is the gradient
    of the loss: T · (q − p) · weight, with weight 1/N for the mean.
    """
    student = student.float().double().requires_grad_()
    teacher = teacher.float().double()
    value, gradient = distillation(student, teacher, temperature)

    rows_s = [[mpmath.mpf(float(v)) for v in row] for row in student.detach().tolist()]
    rows_t = [[mpmath.mpf(float(v)) for v in row] for row in teacher.tolist()]
    t = mpmath.mpf(temperature)
    exact_values, exact_gradients = [], []
    for zs, zt in zip(rows_s, rows_t):
        p = _mp_softmax(zt, t)
        q = _mp_softmax(zs, t)
        exact_values.append(t * t * mpmath.fsum(p[k] * (mpmath.log(p[k]) - mpmath.log(q[k])) for k in range(len(p))))
        exact_gradients.append([t * (q[k] - p[k]) for k in range(len(p))])

    def as_tensor(rows):
        return torch.tensor([[float(v) for v in row] for row in rows], dtype=torch.float64)

    # The gradient has no cancellation left, so it agrees to nearly every digit. The value of a
    # near-zero divergence is a sum that cancels; float64 keeps about 1e-17 of it.
    # An entry that is zero next to entries of ordinary size is exact only to the rounding of the
    # row, hence an absolute part in units of the largest entry.
    scale = float(gradient.abs().max())
    assert torch.allclose(gradient, as_tensor(exact_gradients), rtol=1e-10, atol=1e-13 * scale), ("gradient", gradient, exact_gradients)
    assert torch.allclose(value, torch.tensor([float(v) for v in exact_values], dtype=torch.float64), rtol=1e-9, atol=1e-16), ("value", value, exact_values)
    row_sums = gradient.sum(dim=-1).abs()
    assert bool((row_sums <= 1e-13 * gradient.abs().sum(dim=-1)).all()), ("gradients sum to zero", row_sums)

    # The stored value is the exact one (clamped at 0 from below by nature of a divergence); the
    # gradient that gt records is the one above: the value is detached and the gradient attached.
    exact = torch.tensor([float(v) for v in exact_values], dtype=torch.float64)
    weight = 1.0 / len(rows_s) if reduction == "mean" else 1.0
    out = {"mean": exact.mean, "sum": exact.sum, "none": lambda: exact}[reduction]()
    linear = (gradient.detach() * student).sum(dim=-1)
    carrier = linear - linear.detach()  # exactly 0, gradient T · (q − p)
    out = out + {"mean": carrier.mean, "sum": carrier.sum, "none": lambda: carrier}[reduction]()
    d_out = torch.ones_like(out)
    (stored,) = torch.autograd.grad((out * d_out).sum(), student, retain_graph=True)
    assert torch.allclose(stored, gradient.detach() * weight, rtol=1e-15, atol=0.0)
    return [student, teacher], out, d_out


def library_note():
    """What torch returns for the worked example, in float32. Not a check, see TS-021."""
    teacher = torch.tensor([[2.0, 1.0, 0.0]])
    student = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
    loss = torch.nn.functional.cross_entropy(student, torch.softmax(teacher, dim=-1))
    (grad,) = torch.autograd.grad(loss, student)
    zero = bool((grad == 0).all())
    print(f"TS-022: torch {torch.__version__} gradient of cross_entropy(z, softmax(z)) at equal logits = "
          f"{grad.tolist()} ({'zero: NOT the defect, update README.md' if zero else 'softmax cancellation, as README.md says'})")
    return not zero
