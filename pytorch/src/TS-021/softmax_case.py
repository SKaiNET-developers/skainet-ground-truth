import mpmath
import torch

# Shared by the UC files of TS-021 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.
#
# The reference is not torch.softmax. In float64 it has the same defect as in float32, only at
# a larger margin (see README.md). The functions below are the forms of Barron et al. (2026),
# computed in float64, and every case is asserted against 50-digit arithmetic before it is
# stored.

mpmath.mp.dps = 50


def library_note():
    """What torch returns for the worked example, in float32. Not a check: the suite does not
    depend on it. It is printed when the cases are generated, so a version of PyTorch that has
    fixed the defect is noticed (README.md then needs an update)."""
    z = torch.tensor([[9.0, -9.0, -9.0]], requires_grad=True)
    loss = torch.nn.functional.cross_entropy(z, torch.tensor([0]))
    (grad,) = torch.autograd.grad(loss, z)
    top = float(torch.log_softmax(z.detach(), dim=-1)[0, 0])
    has_defect = top == 0.0 and float(grad[0, 0]) == 0.0
    print(f"TS-021: torch {torch.__version__} log_softmax([9,-9,-9])[0] = {top!r}, "
          f"d cross_entropy / d z_0 = {float(grad[0, 0])!r} "
          f"({'softmax collapse, as README.md says' if has_defect else 'NOT the defect: update README.md'})")
    return has_defect


def log_softmax(z, dim=-1):
    """z - z_max - log1p(sum of exp(z_j - z_max) over the other entries); exactly that at the maximum."""
    i_max = z.argmax(dim=dim, keepdim=True)
    is_max = torch.zeros_like(z, dtype=torch.bool).scatter(dim, i_max, True)
    shifted = torch.where(is_max, torch.zeros_like(z), z - z.gather(dim, i_max))
    others = torch.where(is_max, torch.zeros_like(z), shifted.exp()).sum(dim=dim, keepdim=True)
    return shifted - torch.log1p(others)


def softmax(z, dim=-1):
    return log_softmax(z, dim).exp()


def cross_entropy(z, target):
    """Per sample, class dimension last: log1p(sum of exp(z_j - z_t) over j != t)."""
    t = target.long().unsqueeze(-1)
    is_target = torch.zeros_like(z, dtype=torch.bool).scatter(-1, t, True)
    others = torch.where(is_target, torch.zeros_like(z), (z - z.gather(-1, t)).exp()).sum(dim=-1)
    return torch.log1p(others)


def _mp_rows(z, dim):
    """The 1-D slices of z along dim, as lists of mpmath numbers, in the order of movedim."""
    moved = z.detach().movedim(dim, -1)
    return [[mpmath.mpf(float(v)) for v in row] for row in moved.reshape(-1, moved.shape[-1]).tolist()], moved.shape


def _assert_close(name, actual, expected_rows, shape, dim):
    expected = torch.tensor([[float(v) for v in row] for row in expected_rows], dtype=torch.float64)
    expected = expected.reshape(shape).movedim(-1, dim)
    assert torch.allclose(actual.detach(), expected, rtol=1e-12, atol=0.0), (name, actual, expected)


def _mp_log_softmax(row):
    lse = mpmath.log(mpmath.fsum(mpmath.exp(v) for v in row))
    return [v - lse for v in row]


def operation_case(op, z, d_out, dim=-1):
    """A softmax or log_softmax case with gradients: ([z], output, seed of the backward pass).

    The gradient that gt stores comes from autograd on the float64 graph above. It is asserted
    here against the closed form in 50-digit arithmetic:
    log_softmax: g_k = d_k - q_k * sum(d);  softmax: g_k = q_k * (d_k - sum(q * d)).
    """
    z = z.double().requires_grad_()
    d_out = d_out.double()
    out = {"log_softmax": log_softmax, "softmax": softmax}[op](z, dim)
    (grad,) = torch.autograd.grad((out * d_out).sum(), z, retain_graph=True)

    rows, shape = _mp_rows(z, dim)
    seeds, _ = _mp_rows(d_out, dim)
    values, grads = [], []
    for row, d in zip(rows, seeds):
        log_q = _mp_log_softmax(row)
        q = [mpmath.exp(v) for v in log_q]
        if op == "log_softmax":
            values.append(log_q)
            grads.append([d[k] - q[k] * mpmath.fsum(d) for k in range(len(row))])
        else:
            values.append(q)
            qd = mpmath.fsum(q[k] * d[k] for k in range(len(row)))
            grads.append([q[k] * (d[k] - qd) for k in range(len(row))])
    _assert_close(op + " value", out, values, shape, dim)
    _assert_close(op + " gradient", grad, grads, shape, dim)
    return [z], out, d_out


def cross_entropy_case(z, target, reduction="mean"):
    """A cross-entropy case with class indices: ([z, target], loss, seed of the backward pass).

    z is [N, C], target is [N] with the class index as a float. Only z gets a gradient. The
    seed is all ones, so the stored gradient is the gradient of the loss itself:
    g_k = (q_k - 1[k = t]) * weight, with weight 1/N for the mean. Its entries sum to zero in
    every row, and the case asserts that.
    """
    z = z.double().requires_grad_()
    target = target.double()
    per_sample = cross_entropy(z, target)
    out = {"mean": per_sample.mean, "sum": per_sample.sum, "none": lambda: per_sample}[reduction]()
    d_out = torch.ones_like(out)
    (grad,) = torch.autograd.grad((out * d_out).sum(), z, retain_graph=True)

    rows, shape = _mp_rows(z, -1)
    weight = mpmath.mpf(1) / len(rows) if reduction == "mean" else mpmath.mpf(1)
    losses, grads = [], []
    for row, t in zip(rows, target.long().tolist()):
        log_q = _mp_log_softmax(row)
        losses.append(-log_q[t])
        # q_t - 1 is formed from the other entries: -(sum of q_j, j != t).
        others = [mpmath.exp(log_q[k]) if k != t else mpmath.mpf(0) for k in range(len(row))]
        grads.append([(others[k] if k != t else -mpmath.fsum(others)) * weight for k in range(len(row))])
    expected = {"mean": lambda: [mpmath.fsum(losses) / len(losses)], "sum": lambda: [mpmath.fsum(losses)],
                "none": lambda: losses}[reduction]()
    assert torch.allclose(out.detach().reshape(-1), torch.tensor([float(v) for v in expected], dtype=torch.float64),
                          rtol=1e-12, atol=0.0), ("cross_entropy value", out, expected)
    _assert_close("cross_entropy gradient", grad, grads, shape, -1)
    row_sums = grad.sum(dim=-1).abs()
    assert bool((row_sums <= 1e-15 * grad.abs().sum(dim=-1)).all()), ("gradients sum to zero", row_sums)
    return [z, target], out, d_out


def margin_logits(margin, classes=3, winner=0):
    """One row whose margin z_w - log(sum of exp(z_j), j != w) is `margin`, in exact halves.

    The other entries are equal, so the margin is z_w - z_other - log(classes - 1); the row is
    centred so that its values stay small.
    """
    gap = margin + float(torch.log(torch.tensor(float(classes - 1))))
    gap = round(gap * 2) / 2  # exact in float32; the true margin differs by less than 0.25
    row = torch.full((classes,), -gap / 2)
    row[winner] = gap / 2
    return row
