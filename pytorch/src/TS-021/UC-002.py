import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from softmax_case import cross_entropy_case, margin_logits  # noqa: E402

# UC-002: cross-entropy with class indices where the target logit dominates (see TS-021/README.md)

MEAN = {"reduction": "mean", "target_encoding": "index"}
SUM = {"reduction": "sum", "target_encoding": "index"}
NONE = {"reduction": "none", "target_encoding": "index"}


@Executable("cross-entropy, example of the paper", op_type="cross_entropy", op_params=MEAN, gradients=True)
def cross_entropy_paper():
    return cross_entropy_case(torch.tensor([[9.0, -9.0, -9.0]]), torch.tensor([0.0]))


def _batch(margins, classes=4):
    winners = [i % classes for i in range(len(margins))]
    z = torch.stack([margin_logits(m, classes=classes, winner=w) for m, w in zip(margins, winners)])
    return z, torch.tensor([float(w) for w in winners])


@Executable("cross-entropy, the target dominates with margins from 2 to 60, no reduction", op_type="cross_entropy", op_params=NONE, gradients=True)
def cross_entropy_margins():
    return cross_entropy_case(*_batch([2.0, 10.0, 16.0, 17.0, 20.0, 30.0, 45.0, 60.0]), reduction="none")


@Executable("cross-entropy, margins above the float32 cliff, mean", op_type="cross_entropy", op_params=MEAN, gradients=True)
def cross_entropy_above_cliff_mean():
    return cross_entropy_case(*_batch([17.0, 18.5, 22.0, 35.0]))


@Executable("cross-entropy, margins above the float32 cliff, sum", op_type="cross_entropy", op_params=SUM, gradients=True)
def cross_entropy_above_cliff_sum():
    return cross_entropy_case(*_batch([17.0, 18.5, 22.0, 35.0]), reduction="sum")


@Executable("cross-entropy, another class dominates", op_type="cross_entropy", op_params=NONE, gradients=True)
def cross_entropy_wrong_class():
    z, winners = _batch([10.0, 20.0, 40.0])
    return cross_entropy_case(z, (winners + 1.0) % 4, reduction="none")


@Executable("cross-entropy, ordinary values, mean", op_type="cross_entropy", op_params=MEAN, gradients=True)
def cross_entropy_ordinary():
    g = torch.Generator().manual_seed(21201)
    z = torch.randn(8, 5, generator=g) * 2.0
    return cross_entropy_case(z, torch.randint(0, 5, (8,), generator=g).float())
