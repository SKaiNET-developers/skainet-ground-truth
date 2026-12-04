import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimizer_case import trajectory  # noqa: E402

# UC-005: Adadelta (optimizer cases, see TS-009/README.md)

PLAIN = {"lr": 1.0}
RHO = {"lr": 0.5, "rho": 0.5}
WEIGHT_DECAY = {"lr": 1.0, "weight_decay": 0.1}


@Executable("Adadelta", op_type="optimizer.adadelta", op_params=PLAIN)
def adadelta_plain():
    return trajectory(torch.optim.Adadelta, PLAIN, seed=9501)


@Executable("Adadelta, rho 0.5 and learning rate 0.5", op_type="optimizer.adadelta", op_params=RHO)
def adadelta_rho():
    return trajectory(torch.optim.Adadelta, RHO, seed=9502)


@Executable("Adadelta, weight decay 0.1", op_type="optimizer.adadelta", op_params=WEIGHT_DECAY)
def adadelta_weight_decay():
    return trajectory(torch.optim.Adadelta, WEIGHT_DECAY, seed=9503)
