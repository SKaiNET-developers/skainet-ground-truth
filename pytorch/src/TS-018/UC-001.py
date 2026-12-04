import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from activation_case import at_kinks  # noqa: E402

# UC-001: forward at the points where a formula changes, and far out (see TS-018/README.md)

NONE = {}
BETA_2 = {"beta": 2.0}


@Executable("ReLU6 at its kinks and far out", op_type="relu6", op_params=NONE)
def relu6_kinks():
    return at_kinks("relu6", NONE)


@Executable("Hard sigmoid at its kinks and far out", op_type="hardsigmoid", op_params=NONE)
def hard_sigmoid_kinks():
    return at_kinks("hardsigmoid", NONE)


@Executable("Hard swish at its kinks and far out", op_type="hardswish", op_params=NONE)
def hard_swish_kinks():
    return at_kinks("hardswish", NONE)


@Executable("Softplus at its kinks and far out", op_type="softplus", op_params=NONE)
def softplus_kinks():
    return at_kinks("softplus", NONE)


@Executable("Mish at its kinks and far out", op_type="mish", op_params=NONE)
def mish_kinks():
    return at_kinks("mish", NONE)


@Executable("SELU at its kinks and far out", op_type="selu", op_params=NONE)
def selu_kinks():
    return at_kinks("selu", NONE)


@Executable("Softplus with beta 2 at its kinks and far out", op_type="softplus", op_params=BETA_2)
def softplus_beta2_kinks():
    return at_kinks("softplus", BETA_2)
