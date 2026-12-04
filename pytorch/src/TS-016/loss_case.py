import numpy as np
import torch
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_log_error

# Shared by the UC files of TS-016 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.

MAPE_EPSILON = 1e-7


def msle(pred, target):
    """Per element: (log(1 + max(pred, 0)) - log(1 + max(target, 0)))^2."""
    return (torch.log1p(pred.clamp(min=0)) - torch.log1p(target.clamp(min=0))) ** 2


def mape(pred, target):
    """Per element, in percent: 100 * |target - pred| / max(|target|, 1e-7)."""
    return 100.0 * (target - pred).abs() / target.abs().clamp(min=MAPE_EPSILON)


ELEMENTWISE = {"msle_loss": msle, "mape_loss": mape}

# The same quantity from scikit-learn, as the mean over all elements. It checks the formula
# above, which is the reference because it also gives the gradient.
SKLEARN = {
    "msle_loss": lambda p, t: mean_squared_log_error(t, p),
    "mape_loss": lambda p, t: 100.0 * mean_absolute_percentage_error(t, p),
}


def reduce(values, reduction):
    return {"mean": values.mean, "sum": values.sum, "none": lambda: values}[reduction]()


def loss_case(name, params, pred, target, check_with_sklearn=True):
    """A loss case with gradients: ([pred, target], loss, seed of the backward pass).

    Only the predictions get a gradient. The data is float32 values computed on in float64.
    """
    pred = pred.double().requires_grad_()
    target = target.double()
    elementwise = ELEMENTWISE[name](pred, target)
    if check_with_sklearn:
        ours = float(elementwise.mean())
        theirs = float(SKLEARN[name](pred.detach().numpy().ravel(), target.numpy().ravel()))
        assert np.isclose(ours, theirs, rtol=1e-12, atol=0.0), (name, ours, theirs)
    out = reduce(elementwise, params["reduction"])
    g = torch.Generator().manual_seed(int(pred.detach().abs().sum() * 1000) % 100000)
    d_out = torch.randn(out.shape, generator=g).double()  # loss = sum(output * d_out)
    return [pred, target], out, d_out


def positive(generator, shape):
    """Values in [0.05, 5.05)."""
    return torch.rand(*shape, generator=generator) * 5.0 + 0.05


def away_from_zero(generator, shape):
    """Values with a magnitude in [0.5, 2.5) and a random sign."""
    magnitude = torch.rand(*shape, generator=generator) * 2.0 + 0.5
    sign = torch.where(torch.rand(*shape, generator=generator) < 0.5, -1.0, 1.0)
    return magnitude * sign
