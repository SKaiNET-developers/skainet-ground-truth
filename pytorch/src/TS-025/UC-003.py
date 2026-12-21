import os
import sys

import torch
from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from int_case import MAX, MIN, as_number, longs, random_longs  # noqa: E402

# UC-003: comparisons of int64 (see TS-025/README.md)

COMPARISONS = {
    "greater": torch.gt,
    "greater_equal": torch.ge,
    "less": torch.lt,
    "less_equal": torch.le,
    "equal": torch.eq,
    "not_equal": torch.ne,
}

# Neighbours that are the same number as float32, and as float64.
LEFT = [16_777_217, 16_777_216, 9_007_199_254_740_993, 9_007_199_254_740_992, MAX, MIN, -1, 0, 5, MAX - 1]
RIGHT = [16_777_216, 16_777_217, 9_007_199_254_740_992, 9_007_199_254_740_993, MAX - 1, MIN + 1, -1, 0, -5, MAX]


def neighbours(name):
    a, b = longs(LEFT), longs(RIGHT)
    return [a, b], as_number(COMPARISONS[name](a, b))


@Executable("Greater than, neighbours a float cannot tell apart", op_type="greater", integers=True)
def greater_neighbours():
    return neighbours("greater")


@Executable("Greater than or equal, neighbours a float cannot tell apart", op_type="greater_equal", integers=True)
def greater_equal_neighbours():
    return neighbours("greater_equal")


@Executable("Less than, neighbours a float cannot tell apart", op_type="less", integers=True)
def less_neighbours():
    return neighbours("less")


@Executable("Less than or equal, neighbours a float cannot tell apart", op_type="less_equal", integers=True)
def less_equal_neighbours():
    return neighbours("less_equal")


@Executable("Equal, neighbours a float cannot tell apart", op_type="equal", integers=True)
def equal_neighbours():
    return neighbours("equal")


@Executable("Not equal, neighbours a float cannot tell apart", op_type="not_equal", integers=True)
def not_equal_neighbours():
    return neighbours("not_equal")


@Executable("Less than, [3, 1, 4] against [2, 1], broadcast", op_type="less", integers=True)
def less_broadcast():
    a, b = random_longs(25301, (3, 1, 4), -3, 4), random_longs(25302, (2, 1), -3, 4)
    return [a, b], as_number(torch.lt(a, b))


@Executable("Equal, [2, 5] against one value", op_type="equal", integers=True)
def equal_one_value():
    a, b = random_longs(25303, (2, 5), -2, 3), longs([0])
    return [a, b], as_number(torch.eq(a, b))
