import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimizer_case import trajectory  # noqa: E402

# UC-004: Adagrad (optimizer cases, see TS-009/README.md)

PLAIN = {"lr": 0.1}
LR_DECAY = {"lr": 0.1, "lr_decay": 0.5}
INITIAL_ACCUMULATOR = {"lr": 0.1, "initial_accumulator_value": 1.0}
WEIGHT_DECAY = {"lr": 0.1, "weight_decay": 0.1}


@Executable("Adagrad", op_type="optimizer.adagrad", op_params=PLAIN)
def adagrad_plain():
    return trajectory(torch.optim.Adagrad, PLAIN, seed=9401)


@Executable("Adagrad, learning-rate decay 0.5", op_type="optimizer.adagrad", op_params=LR_DECAY)
def adagrad_lr_decay():
    return trajectory(torch.optim.Adagrad, LR_DECAY, seed=9402)


@Executable("Adagrad, initial accumulator value 1.0", op_type="optimizer.adagrad", op_params=INITIAL_ACCUMULATOR)
def adagrad_initial_accumulator():
    return trajectory(torch.optim.Adagrad, INITIAL_ACCUMULATOR, seed=9403)


@Executable("Adagrad, weight decay 0.1", op_type="optimizer.adagrad", op_params=WEIGHT_DECAY)
def adagrad_weight_decay():
    return trajectory(torch.optim.Adagrad, WEIGHT_DECAY, seed=9404)
