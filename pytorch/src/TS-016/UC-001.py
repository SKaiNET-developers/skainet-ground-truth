import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loss_case import loss_case, positive  # noqa: E402

# UC-001: mean squared logarithmic error (see TS-016/README.md)

MEAN = {"reduction": "mean"}
SUM = {"reduction": "sum"}
NONE = {"reduction": "none"}


def _data(seed, shape=(4, 3)):
    g = torch.Generator().manual_seed(seed)
    return positive(g, shape), positive(g, shape)


@Executable("MSLE, mean", op_type="msle_loss", op_params=MEAN, gradients=True)
def msle_mean():
    return loss_case("msle_loss", MEAN, *_data(16101))


@Executable("MSLE, sum", op_type="msle_loss", op_params=SUM, gradients=True)
def msle_sum():
    return loss_case("msle_loss", SUM, *_data(16102))


@Executable("MSLE, no reduction", op_type="msle_loss", op_params=NONE, gradients=True)
def msle_none():
    return loss_case("msle_loss", NONE, *_data(16103))


@Executable("MSLE, one value per sample", op_type="msle_loss", op_params=MEAN, gradients=True)
def msle_vector():
    return loss_case("msle_loss", MEAN, *_data(16104, shape=(16, 1)))


@Executable("MSLE, predictions below zero count as zero", op_type="msle_loss", op_params=MEAN, gradients=True)
def msle_negative_predictions():
    g = torch.Generator().manual_seed(16105)
    pred = torch.randn(4, 3, generator=g) * 2.0
    assert bool((pred < 0).any()) and bool((pred > 0).any())
    # scikit-learn rejects a negative value, so this case has the formula alone.
    return loss_case("msle_loss", MEAN, pred, positive(g, (4, 3)), check_with_sklearn=False)
