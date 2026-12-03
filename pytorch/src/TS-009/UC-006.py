import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimizer_case import trajectory  # noqa: E402

# UC-006: Adamax (optimizer cases, see TS-009/README.md)

PLAIN = {"lr": 0.01}
BETAS = {"lr": 0.01, "beta1": 0.8, "beta2": 0.9}
WEIGHT_DECAY = {"lr": 0.01, "weight_decay": 0.1}


@Executable("Adamax", op_type="optimizer.adamax", op_params=PLAIN)
def adamax_plain():
    return trajectory(torch.optim.Adamax, PLAIN, seed=9601)


@Executable("Adamax, beta1 0.8 and beta2 0.9", op_type="optimizer.adamax", op_params=BETAS)
def adamax_betas():
    return trajectory(torch.optim.Adamax, BETAS, seed=9602)


@Executable("Adamax, weight decay 0.1", op_type="optimizer.adamax", op_params=WEIGHT_DECAY)
def adamax_weight_decay():
    return trajectory(torch.optim.Adamax, WEIGHT_DECAY, seed=9603)
