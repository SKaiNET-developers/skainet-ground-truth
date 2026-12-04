import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimizer_case import trajectory  # noqa: E402

# UC-007: gradient clipping before the step (optimizer cases, see TS-009/README.md)

NORM = {"lr": 0.1, "clip_grad_norm": 2.5}
NORM_MOMENTUM = {"lr": 0.1, "momentum": 0.9, "clip_grad_norm": 2.5}
NORM_ADAM = {"lr": 0.01, "clip_grad_norm": 2.5}
VALUE = {"lr": 0.1, "clip_grad_value": 0.5}
VALUE_RMSPROP = {"lr": 0.01, "clip_grad_value": 0.5}


def clipped_by_norm(optimizer_class, params, seed):
    """A case where the norm bound changes some steps and leaves others as they are."""
    inputs, result = trajectory(optimizer_class, params, seed)
    norms = [float(gradient.norm()) for gradient in inputs[1:]]
    assert any(norm > params["clip_grad_norm"] for norm in norms), norms
    assert any(norm <= params["clip_grad_norm"] for norm in norms), norms
    return inputs, result


def clipped_by_value(optimizer_class, params, seed):
    """A case where the value bound changes some elements and leaves others as they are."""
    inputs, result = trajectory(optimizer_class, params, seed)
    gradients = torch.stack(inputs[1:]).abs()
    assert bool((gradients > params["clip_grad_value"]).any())
    assert bool((gradients <= params["clip_grad_value"]).any())
    return inputs, result


@Executable("SGD, gradient norm clipped to 2.5", op_type="optimizer.sgd", op_params=NORM)
def sgd_clip_norm():
    return clipped_by_norm(torch.optim.SGD, NORM, seed=9701)


@Executable("SGD with momentum 0.9, gradient norm clipped to 2.5", op_type="optimizer.sgd", op_params=NORM_MOMENTUM)
def sgd_momentum_clip_norm():
    return clipped_by_norm(torch.optim.SGD, NORM_MOMENTUM, seed=9702)


@Executable("Adam, gradient norm clipped to 2.5", op_type="optimizer.adam", op_params=NORM_ADAM)
def adam_clip_norm():
    return clipped_by_norm(torch.optim.Adam, NORM_ADAM, seed=9703)


@Executable("SGD, gradient values clipped to 0.5", op_type="optimizer.sgd", op_params=VALUE)
def sgd_clip_value():
    return clipped_by_value(torch.optim.SGD, VALUE, seed=9704)


@Executable("RMSprop, gradient values clipped to 0.5", op_type="optimizer.rmsprop", op_params=VALUE_RMSPROP)
def rmsprop_clip_value():
    return clipped_by_value(torch.optim.RMSprop, VALUE_RMSPROP, seed=9705)
