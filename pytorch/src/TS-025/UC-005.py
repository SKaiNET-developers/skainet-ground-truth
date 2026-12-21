import os
import sys

import torch
from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from int_case import longs, random_longs  # noqa: E402

# UC-005: int64 as an index, and int64 values moved by an index (see TS-025/README.md)


def table(seed, shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


@Executable("Rows of a float table chosen by int64 indices", op_type="index_select", op_params={"dim": 0},
            integers=True)
def rows_by_int64():
    x, index = table(25501, (6, 4)), longs([5, 0, 0, 3, 2])
    return [x, index], torch.index_select(x, 0, index)


@Executable("Columns of an int64 table chosen by int64 indices", op_type="index_select", op_params={"dim": 1},
            integers=True)
def int64_columns_by_int64():
    x, index = random_longs(25502, (3, 5)), longs([4, 1, 1])
    return [x, index], torch.index_select(x, 1, index)


# `gather` is a lookup of rows, as an embedding does it: the result has the shape of the indices
# followed by the shape of a row. It is not torch.gather, which picks single elements.
@Executable("Rows of a float table looked up by a grid of int64 indices", op_type="gather",
            op_params={"dim": 0}, integers=True)
def gather_by_int64():
    x, index = table(25503, (5, 3)), longs([[0, 4], [2, 2], [3, 1]])
    return [x, index], x[index]


@Executable("Rows of an int64 table looked up by int64 indices", op_type="gather", op_params={"dim": 0},
            integers=True)
def gather_int64_rows():
    x, index = random_longs(25505, (4, 3)), longs([3, 0, 3])
    return [x, index], x[index]


@Executable("Position of the largest value along the last axis, as int64", op_type="argmax",
            op_params={"dim": -1}, integers=True)
def argmax_last_axis():
    x = table(25504, (4, 7))
    return [x], torch.argmax(x, dim=-1)
