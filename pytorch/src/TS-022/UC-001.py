import os
import sys

import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from distillation_case import distillation_case, library_note  # noqa: E402

library_note()

# UC-001: the student is at, or very close to, the teacher (see TS-022/README.md)

T1_SUM = {"temperature": 1.0, "reduction": "sum"}
T1_NONE = {"temperature": 1.0, "reduction": "none"}
T4_MEAN = {"temperature": 4.0, "reduction": "mean"}

TEACHER = torch.tensor([[2.0, 1.0, 0.0]])


@Executable("example of the paper: student = teacher + (-1e-7, 1e-7, 0)", op_type="distillation", op_params=T1_SUM, gradients=True)
def paper():
    return distillation_case(TEACHER + torch.tensor([[-1e-7, 1e-7, 0.0]]), TEACHER, reduction="sum")


@Executable("equal logits: the gradient is exactly zero", op_type="distillation", op_params=T1_NONE, gradients=True)
def equal_logits():
    g = torch.Generator().manual_seed(22101)
    teacher = torch.randn(4, 6, generator=g) * 3.0
    return distillation_case(teacher.clone(), teacher, reduction="none")


def _near(seed, scale, shape=(4, 5)):
    g = torch.Generator().manual_seed(seed)
    teacher = torch.randn(*shape, generator=g) * 2.0
    return teacher + torch.randn(*shape, generator=g) * scale, teacher


@Executable("student within 1e-6 of the teacher", op_type="distillation", op_params=T1_NONE, gradients=True)
def near_1e6():
    return distillation_case(*_near(22102, 1e-6), reduction="none")


@Executable("student within 1e-4 of the teacher", op_type="distillation", op_params=T1_NONE, gradients=True)
def near_1e4():
    return distillation_case(*_near(22103, 1e-4), reduction="none")


@Executable("student within 1e-2 of the teacher", op_type="distillation", op_params=T1_NONE, gradients=True)
def near_1e2():
    return distillation_case(*_near(22104, 1e-2), reduction="none")


@Executable("student within 1e-5 of the teacher, temperature 4, mean", op_type="distillation", op_params=T4_MEAN, gradients=True)
def near_temperature():
    return distillation_case(*_near(22105, 1e-5), temperature=4.0, reduction="mean")


@Executable("a confident teacher (margin 20), student within 1e-5", op_type="distillation", op_params=T1_NONE, gradients=True)
def near_confident_teacher():
    g = torch.Generator().manual_seed(22106)
    teacher = torch.tensor([[10.0, -10.0, -10.5, -11.0], [-12.0, 9.5, -11.0, -10.0]])
    return distillation_case(teacher + torch.randn(2, 4, generator=g) * 1e-5, teacher, reduction="none")
