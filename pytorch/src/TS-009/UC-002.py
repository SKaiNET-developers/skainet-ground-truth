import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimizer_case import trajectory  # noqa: E402

# UC-002: Adam and AdamW (optimizer cases, see TS-009/README.md)
#
# torch.optim.Adam adds the weight decay to the gradient; torch.optim.AdamW applies it to the
# value directly (decoupled) and has a default of 0.01.

PLAIN = {"lr": 0.01}
BETAS = {"lr": 0.01, "beta1": 0.8, "beta2": 0.9}
WEIGHT_DECAY = {"lr": 0.01, "weight_decay": 0.1}
AMSGRAD = {"lr": 0.01, "amsgrad": 1}


@Executable("Adam", op_type="optimizer.adam", op_params=PLAIN)
def adam_plain():
    return trajectory(torch.optim.Adam, PLAIN, seed=9201)


@Executable("Adam, beta1 0.8 and beta2 0.9", op_type="optimizer.adam", op_params=BETAS)
def adam_betas():
    return trajectory(torch.optim.Adam, BETAS, seed=9202)


@Executable("Adam, weight decay 0.1 (added to the gradient)", op_type="optimizer.adam", op_params=WEIGHT_DECAY)
def adam_weight_decay():
    return trajectory(torch.optim.Adam, WEIGHT_DECAY, seed=9203)


@Executable("Adam, AMSGrad", op_type="optimizer.adam", op_params=AMSGRAD)
def adam_amsgrad():
    return trajectory(torch.optim.Adam, AMSGRAD, seed=9204)


@Executable("AdamW, default weight decay", op_type="optimizer.adamw", op_params=PLAIN)
def adamw_default_weight_decay():
    return trajectory(torch.optim.AdamW, PLAIN, seed=9205)


@Executable("AdamW, weight decay 0.1 (decoupled)", op_type="optimizer.adamw", op_params=WEIGHT_DECAY)
def adamw_weight_decay():
    return trajectory(torch.optim.AdamW, WEIGHT_DECAY, seed=9206)
