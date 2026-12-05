import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from distillation_case import distillation_case  # noqa: E402

# UC-002: ordinary distillation, the student is away from the teacher (see TS-022/README.md)


def _apart(seed, shape=(6, 5), spread=2.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g) * spread, torch.randn(*shape, generator=g) * spread


def _params(temperature, reduction):
    return {"temperature": temperature, "reduction": reduction}


@Executable("temperature 1, mean", op_type="distillation", op_params=_params(1.0, "mean"), gradients=True)
def apart_mean():
    return distillation_case(*_apart(22201), reduction="mean")


@Executable("temperature 1, sum", op_type="distillation", op_params=_params(1.0, "sum"), gradients=True)
def apart_sum():
    return distillation_case(*_apart(22202), reduction="sum")


@Executable("temperature 1, no reduction", op_type="distillation", op_params=_params(1.0, "none"), gradients=True)
def apart_none():
    return distillation_case(*_apart(22203), reduction="none")


@Executable("temperature 2, mean", op_type="distillation", op_params=_params(2.0, "mean"), gradients=True)
def apart_temperature_2():
    return distillation_case(*_apart(22204), temperature=2.0, reduction="mean")


@Executable("temperature 4, mean", op_type="distillation", op_params=_params(4.0, "mean"), gradients=True)
def apart_temperature_4():
    return distillation_case(*_apart(22205), temperature=4.0, reduction="mean")


@Executable("student far from the teacher: log(q / p) beyond 1 in both directions", op_type="distillation", op_params=_params(1.0, "none"), gradients=True)
def far_apart():
    return distillation_case(*_apart(22206, spread=6.0), reduction="none")


@Executable("the student is sure of another class than the teacher", op_type="distillation", op_params=_params(1.0, "none"), gradients=True)
def opposite_classes():
    teacher = torch.tensor([[8.0, -8.0, -8.0], [-6.0, 7.0, -6.5]])
    student = torch.tensor([[-8.0, 8.0, -8.0], [7.5, -6.0, -6.0]])
    return distillation_case(student, teacher, reduction="none")
