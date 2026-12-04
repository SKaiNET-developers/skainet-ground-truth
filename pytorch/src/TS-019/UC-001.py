import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from broadcast_case import elementwise  # noqa: E402

# UC-001: one operand broadcasts (see TS-019/README.md)


@Executable("Subtract a column from each row: [2, 3, 5, 5] - [2, 3, 5, 1]", op_type="subtract", gradients=True)
def subtract_last_dim_of_one():
    # The softmax gradient subtracts a per-row sum from every element of the row.
    return elementwise("subtract", 19101, (2, 3, 5, 5), (2, 3, 5, 1))


@Executable("Add with the last dimension of 1 on the left: [4, 1] + [4, 6]", op_type="add", gradients=True)
def add_left_last_dim_of_one():
    return elementwise("add", 19102, (4, 1), (4, 6))


@Executable("Multiply with a dimension of 1 in the middle: [2, 3, 4, 5] * [2, 1, 4, 5]", op_type="multiply",
            gradients=True)
def multiply_middle_dim_of_one():
    return elementwise("multiply", 19103, (2, 3, 4, 5), (2, 1, 4, 5))


@Executable("Divide with two dimensions of 1: [2, 3, 4, 5] / [1, 3, 1, 5]", op_type="divide", gradients=True)
def divide_two_dims_of_one():
    return elementwise("divide", 19104, (2, 3, 4, 5), (1, 3, 1, 5))


@Executable("Add an operand of lower rank: [2, 3, 4, 5] + [4, 1]", op_type="add", gradients=True)
def add_lower_rank():
    return elementwise("add", 19105, (2, 3, 4, 5), (4, 1))


@Executable("Multiply five dimensions by a per-row factor: [2, 3, 1, 6, 6] * [2, 1, 1, 6, 1]", op_type="multiply",
            gradients=True)
def multiply_rank5():
    return elementwise("multiply", 19106, (2, 3, 1, 6, 6), (2, 1, 1, 6, 1))
