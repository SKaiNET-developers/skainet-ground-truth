import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from activation_case import with_gradients  # noqa: E402

# UC-002: forward and backward on random values (see TS-014/README.md)

NONE = {}
BETA_2 = {"beta": 2.0}


@Executable("ReLU6, forward and backward", op_type="relu6", op_params=NONE, gradients=True)
def relu6():
    return with_gradients("relu6", NONE, seed=14201)


@Executable("Hard sigmoid, forward and backward", op_type="hardsigmoid", op_params=NONE, gradients=True)
def hard_sigmoid():
    return with_gradients("hardsigmoid", NONE, seed=14202)


@Executable("Hard swish, forward and backward", op_type="hardswish", op_params=NONE, gradients=True)
def hard_swish():
    return with_gradients("hardswish", NONE, seed=14203)


@Executable("Softplus, forward and backward", op_type="softplus", op_params=NONE, gradients=True)
def softplus():
    return with_gradients("softplus", NONE, seed=14204)


@Executable("Mish, forward and backward", op_type="mish", op_params=NONE, gradients=True)
def mish():
    return with_gradients("mish", NONE, seed=14205)


@Executable("SELU, forward and backward", op_type="selu", op_params=NONE, gradients=True)
def selu():
    return with_gradients("selu", NONE, seed=14206)


@Executable("Softplus with beta 2, forward and backward", op_type="softplus", op_params=BETA_2, gradients=True)
def softplus_beta2():
    return with_gradients("softplus", BETA_2, seed=14207)
