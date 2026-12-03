import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimizer_case import trajectory  # noqa: E402

# UC-003: RMSprop (optimizer cases, see TS-009/README.md)

PLAIN = {"lr": 0.01}
ALPHA = {"lr": 0.01, "alpha": 0.9}
MOMENTUM = {"lr": 0.01, "alpha": 0.9, "momentum": 0.9}
WEIGHT_DECAY = {"lr": 0.01, "weight_decay": 0.1}


@Executable("RMSprop", op_type="optimizer.rmsprop", op_params=PLAIN)
def rmsprop_plain():
    return trajectory(torch.optim.RMSprop, PLAIN, seed=9301)


@Executable("RMSprop, alpha 0.9", op_type="optimizer.rmsprop", op_params=ALPHA)
def rmsprop_alpha():
    return trajectory(torch.optim.RMSprop, ALPHA, seed=9302)


@Executable("RMSprop, alpha 0.9 and momentum 0.9", op_type="optimizer.rmsprop", op_params=MOMENTUM)
def rmsprop_momentum():
    return trajectory(torch.optim.RMSprop, MOMENTUM, seed=9303)


@Executable("RMSprop, weight decay 0.1", op_type="optimizer.rmsprop", op_params=WEIGHT_DECAY)
def rmsprop_weight_decay():
    return trajectory(torch.optim.RMSprop, WEIGHT_DECAY, seed=9304)
