import os
import sys

import torch
from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bool_case import INF, mask, where_with_gradients  # noqa: E402

# UC-004: where, forward and backward (see TS-024/README.md)

OP = "where"


def values(seed, shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


@Executable("Where, three tensors of one shape", op_type=OP, gradients=True)
def same_shape():
    condition = mask([1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1], (3, 4))
    return where_with_gradients(condition, values(24401, (3, 4)), values(24402, (3, 4)), seed=24403)


@Executable("Where, condition [2, 1], branches [1, 3] and one value", op_type=OP, gradients=True)
def all_three_broadcast():
    condition = mask([1, 0], (2, 1))
    return where_with_gradients(condition, values(24404, (1, 3)), values(24405, (1,)), seed=24406)


@Executable("Where, condition [4] against branches [2, 3, 4]", op_type=OP, gradients=True)
def condition_broadcasts():
    condition = mask([0, 1, 1, 0])
    return where_with_gradients(condition, values(24407, (2, 3, 4)), values(24408, (2, 3, 4)), seed=24409)


@Executable("Where, the condition is true everywhere", op_type=OP, gradients=True)
def all_true():
    condition = mask([1, 1, 1, 1, 1, 1], (2, 3))
    return where_with_gradients(condition, values(24410, (2, 3)), values(24411, (2, 3)), seed=24412)


@Executable("Where, minus infinity where the condition is false", op_type=OP, gradients=True)
def minus_infinity():
    # How a mask is applied before a softmax. The result holds minus infinity and no NaN, and
    # the gradient of the kept values is the seed.
    a = values(24413, (2, 5))
    return where_with_gradients(a > 0, a, torch.tensor([-INF]), seed=24414)
