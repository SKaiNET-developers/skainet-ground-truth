import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from softmax_case import library_note, margin_logits, operation_case  # noqa: E402

library_note()

# UC-001: softmax and log_softmax where one logit dominates (see TS-021/README.md)

LAST = {"dim": -1}
PAPER = torch.tensor([[9.0, -9.0, -9.0]])  # the worked example of Barron et al. (2026), margin 17.3


def _one_hot(row, index, value=1.0):
    d = torch.zeros_like(row)
    d[..., index] = value
    return d


@Executable("log_softmax, example of the paper, seed on the largest entry", op_type="log_softmax", op_params=LAST, gradients=True)
def log_softmax_paper():
    return operation_case("log_softmax", PAPER, _one_hot(PAPER, 0))


@Executable("softmax, example of the paper, seed on the largest entry", op_type="softmax", op_params=LAST, gradients=True)
def softmax_paper():
    return operation_case("softmax", PAPER, _one_hot(PAPER, 0))


@Executable("softmax, example of the paper, seed on a small entry", op_type="softmax", op_params=LAST, gradients=True)
def softmax_paper_small_entry():
    return operation_case("softmax", PAPER, _one_hot(PAPER, 1))


def _margins(margins):
    return torch.stack([margin_logits(m, classes=4, winner=i % 4) for i, m in enumerate(margins)])


# Below the float32 cliff (16.6), around it, and far above it; 60 is still far from underflow (88).
MARGINS = [2.0, 10.0, 16.0, 17.0, 20.0, 30.0, 45.0, 60.0]


@Executable("log_softmax, margins from 2 to 60, seed on the largest entry", op_type="log_softmax", op_params=LAST, gradients=True)
def log_softmax_margins():
    z = _margins(MARGINS)
    d = torch.zeros_like(z)
    for i in range(len(MARGINS)):
        d[i, i % 4] = 1.0
    return operation_case("log_softmax", z, d)


@Executable("softmax, margins from 2 to 60, seed on the largest entry", op_type="softmax", op_params=LAST, gradients=True)
def softmax_margins():
    z = _margins(MARGINS)
    d = torch.zeros_like(z)
    for i in range(len(MARGINS)):
        d[i, i % 4] = 1.0
    return operation_case("softmax", z, d)


@Executable("log_softmax, two equal largest entries", op_type="log_softmax", op_params=LAST, gradients=True)
def log_softmax_tie():
    z = torch.tensor([[5.0, 5.0, -20.0], [-3.0, 12.0, 12.0]])
    return operation_case("log_softmax", z, torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))


@Executable("log_softmax, ordinary values, random seed", op_type="log_softmax", op_params=LAST, gradients=True)
def log_softmax_ordinary():
    g = torch.Generator().manual_seed(21101)
    return operation_case("log_softmax", torch.randn(4, 6, generator=g) * 2.0, torch.randn(4, 6, generator=g))


@Executable("softmax, ordinary values, random seed", op_type="softmax", op_params=LAST, gradients=True)
def softmax_ordinary():
    g = torch.Generator().manual_seed(21102)
    return operation_case("softmax", torch.randn(4, 6, generator=g) * 2.0, torch.randn(4, 6, generator=g))


@Executable("log_softmax over dimension 1 of a rank-3 input, large margins", op_type="log_softmax", op_params={"dim": 1}, gradients=True)
def log_softmax_dim1():
    rows = _margins([18.0, 25.0, 3.0, 40.0, 17.5, 55.0])  # [6, 4]
    z = rows.reshape(2, 3, 4).movedim(-1, 1).contiguous()  # [2, 4, 3], classes on dimension 1
    d = torch.zeros_like(z)
    d[:, 0, :] = 1.0
    return operation_case("log_softmax", z, d, dim=1)
