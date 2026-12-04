import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from activation_case import prelu  # noqa: E402

# UC-003: PReLU, forward and backward, with the gradient of the slope (see TS-014/README.md)

OP = "prelu"


@Executable("PReLU, one slope for all channels", op_type=OP, gradients=True)
def one_slope():
    return prelu(14301, shape=(2, 3, 4, 5), slopes=[0.25])


@Executable("PReLU, one slope per channel, input [N, C, H, W]", op_type=OP, gradients=True)
def slope_per_channel():
    return prelu(14302, shape=(2, 3, 4, 5), slopes=[0.25, 0.1, -0.5])


@Executable("PReLU, one slope per channel, input [N, C]", op_type=OP, gradients=True)
def slope_per_channel_rank2():
    return prelu(14303, shape=(4, 3), slopes=[0.25, 0.1, 0.0])


@Executable("PReLU, one slope per channel, input [N, C, L]", op_type=OP, gradients=True)
def slope_per_channel_rank3():
    return prelu(14304, shape=(2, 3, 6), slopes=[1.0, 0.1, 0.7])
