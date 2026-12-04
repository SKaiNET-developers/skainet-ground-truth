import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from broadcast_case import elementwise  # noqa: E402

# UC-002: both operands broadcast (see TS-019/README.md)


@Executable("Add a column and a row: [4, 1] + [1, 5]", op_type="add", gradients=True)
def add_column_row():
    return elementwise("add", 19201, (4, 1), (1, 5))


@Executable("Subtract, each operand broadcasting two dimensions: [2, 1, 4, 1] - [1, 3, 1, 5]", op_type="subtract",
            gradients=True)
def subtract_both():
    return elementwise("subtract", 19202, (2, 1, 4, 1), (1, 3, 1, 5))


@Executable("Multiply operands of unequal rank that both broadcast: [3, 1, 5] * [2, 1, 4, 1]", op_type="multiply",
            gradients=True)
def multiply_unequal_rank():
    return elementwise("multiply", 19203, (3, 1, 5), (2, 1, 4, 1))


@Executable("Divide a row by a column: [1, 6] / [3, 1]", op_type="divide", gradients=True)
def divide_row_by_column():
    return elementwise("divide", 19204, (1, 6), (3, 1))
