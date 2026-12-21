import os
import sys

import torch
from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from int_case import EXACT, as_number, longs, random_longs  # noqa: E402

# UC-004: where and sum on int64 (see TS-025/README.md)


@Executable("Where, branches of large integers", op_type="where", integers=True)
def where_large():
    condition = torch.tensor([1, 0, 0, 1, 1, 0, 1, 0, 0, 1], dtype=torch.bool)
    a, b = longs(EXACT), longs(list(reversed(EXACT)))
    return [as_number(condition), a, b], torch.where(condition, a, b)


@Executable("Where, condition [2, 1], branches [1, 3] and one value", op_type="where", integers=True)
def where_broadcast():
    condition = torch.tensor([[True], [False]])
    a, b = random_longs(25401, (1, 3)), longs([-9_007_199_254_740_993])
    return [as_number(condition), a, b], torch.where(condition, a, b)


@Executable("Sum of every element", op_type="sum", integers=True)
def sum_all():
    x = random_longs(25402, (3, 4, 5), -(2 ** 55), 2 ** 55)
    return [x], x.sum()


@Executable("Sum along axis 1", op_type="sum", op_params={"dim": 1}, integers=True)
def sum_axis():
    x = random_longs(25403, (3, 4, 5), -(2 ** 55), 2 ** 55)
    return [x], x.sum(dim=1)


@Executable("Sum along the last axis, keeping it", op_type="sum", op_params={"dim": -1, "keepdim": 1},
            integers=True)
def sum_last_axis_kept():
    x = random_longs(25404, (2, 6), -(2 ** 55), 2 ** 55)
    return [x], x.sum(dim=-1, keepdim=True)
