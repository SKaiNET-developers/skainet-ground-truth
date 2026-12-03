import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimizer_case import trajectory  # noqa: E402

# UC-001: SGD (optimizer cases, see TS-009/README.md)

PLAIN = {"lr": 0.1}
MOMENTUM = {"lr": 0.1, "momentum": 0.9}
WEIGHT_DECAY = {"lr": 0.1, "weight_decay": 0.1}
MOMENTUM_WEIGHT_DECAY = {"lr": 0.1, "momentum": 0.9, "weight_decay": 0.1}


@Executable("SGD", op_type="optimizer.sgd", op_params=PLAIN)
def sgd_plain():
    return trajectory(torch.optim.SGD, PLAIN, seed=9101)


@Executable("SGD, momentum 0.9", op_type="optimizer.sgd", op_params=MOMENTUM)
def sgd_momentum():
    return trajectory(torch.optim.SGD, MOMENTUM, seed=9102)


@Executable("SGD, weight decay 0.1", op_type="optimizer.sgd", op_params=WEIGHT_DECAY)
def sgd_weight_decay():
    return trajectory(torch.optim.SGD, WEIGHT_DECAY, seed=9103)


@Executable("SGD, momentum 0.9 and weight decay 0.1", op_type="optimizer.sgd", op_params=MOMENTUM_WEIGHT_DECAY)
def sgd_momentum_weight_decay():
    return trajectory(torch.optim.SGD, MOMENTUM_WEIGHT_DECAY, seed=9104)
