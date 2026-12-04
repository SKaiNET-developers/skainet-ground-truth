import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loss_case import away_from_zero, loss_case  # noqa: E402

# UC-002: mean absolute percentage error, in percent (see TS-016/README.md)

MEAN = {"reduction": "mean"}
SUM = {"reduction": "sum"}
NONE = {"reduction": "none"}


def _data(seed, shape=(4, 3)):
    g = torch.Generator().manual_seed(seed)
    target = away_from_zero(g, shape)
    pred = target + torch.randn(*shape, generator=g) * 0.5
    return pred, target


@Executable("MAPE, mean", op_type="mape_loss", op_params=MEAN, gradients=True)
def mape_mean():
    return loss_case("mape_loss", MEAN, *_data(16201))


@Executable("MAPE, sum", op_type="mape_loss", op_params=SUM, gradients=True)
def mape_sum():
    return loss_case("mape_loss", SUM, *_data(16202))


@Executable("MAPE, no reduction", op_type="mape_loss", op_params=NONE, gradients=True)
def mape_none():
    return loss_case("mape_loss", NONE, *_data(16203))


@Executable("MAPE, one value per sample", op_type="mape_loss", op_params=MEAN, gradients=True)
def mape_vector():
    return loss_case("mape_loss", MEAN, *_data(16204, shape=(16, 1)))
