import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from permute_case import permute  # noqa: E402

# UC-001: permute (see TS-020/README.md)

OP = "permute"

SWAP_2D = {"dims": [1, 0]}
SWAP_LAST_3D = {"dims": [0, 2, 1]}
ROTATE_3D = {"dims": [2, 0, 1]}
NCHW_TO_NHWC = {"dims": [0, 2, 3, 1]}
HEADS_4D = {"dims": [0, 2, 1, 3]}
REVERSE_4D = {"dims": [3, 2, 1, 0]}
SWAP_LAST_5D = {"dims": [0, 1, 2, 4, 3]}
IDENTITY = {"dims": [0, 1, 2]}
SIZE_ONE = {"dims": [2, 0, 1, 3]}


@Executable("Permute, transpose of a matrix: [3, 5] with dims (1, 0)", op_type=OP, op_params=SWAP_2D, gradients=True)
def swap_2d():
    return permute(20101, (3, 5), SWAP_2D["dims"])


@Executable("Permute, swap the last two of three: [2, 3, 4] with dims (0, 2, 1)", op_type=OP, op_params=SWAP_LAST_3D,
            gradients=True)
def swap_last_3d():
    return permute(20102, (2, 3, 4), SWAP_LAST_3D["dims"])


@Executable("Permute, rotate three dimensions: [2, 3, 4] with dims (2, 0, 1)", op_type=OP, op_params=ROTATE_3D,
            gradients=True)
def rotate_3d():
    return permute(20103, (2, 3, 4), ROTATE_3D["dims"])


@Executable("Permute, NCHW to NHWC: [2, 3, 4, 5] with dims (0, 2, 3, 1)", op_type=OP, op_params=NCHW_TO_NHWC,
            gradients=True)
def nchw_to_nhwc():
    return permute(20104, (2, 3, 4, 5), NCHW_TO_NHWC["dims"])


@Executable("Permute, split heads: [2, 5, 3, 4] with dims (0, 2, 1, 3)", op_type=OP, op_params=HEADS_4D,
            gradients=True)
def heads_4d():
    # [batch, seq, heads, headDim] to [batch, heads, seq, headDim]: the last dimension stays.
    return permute(20105, (2, 5, 3, 4), HEADS_4D["dims"])


@Executable("Permute, reverse four dimensions: [2, 3, 4, 5] with dims (3, 2, 1, 0)", op_type=OP, op_params=REVERSE_4D,
            gradients=True)
def reverse_4d():
    return permute(20106, (2, 3, 4, 5), REVERSE_4D["dims"])


@Executable("Permute, swap the last two of five: [2, 3, 1, 4, 6] with dims (0, 1, 2, 4, 3)", op_type=OP,
            op_params=SWAP_LAST_5D, gradients=True)
def swap_last_5d():
    # The transpose of the key and of the attention weights in the attention backward pass.
    return permute(20107, (2, 3, 1, 4, 6), SWAP_LAST_5D["dims"])


@Executable("Permute, identity: [2, 3, 4] with dims (0, 1, 2)", op_type=OP, op_params=IDENTITY, gradients=True)
def identity():
    return permute(20108, (2, 3, 4), IDENTITY["dims"])


@Executable("Permute with dimensions of size 1: [1, 3, 1, 4] with dims (2, 0, 1, 3)", op_type=OP, op_params=SIZE_ONE,
            gradients=True)
def size_one():
    return permute(20109, (1, 3, 1, 4), SIZE_ONE["dims"])
