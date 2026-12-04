import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matmul_case import matmul  # noqa: E402

# UC-001: two matrices (see TS-014/README.md)

OP = "matmul"


@Executable("Matrix product, [3, 4] x [4, 5]", op_type=OP, gradients=True)
def matrix_matrix():
    return matmul(14101, (3, 4), (4, 5))


@Executable("Matrix product, one row: [1, 6] x [6, 4]", op_type=OP, gradients=True)
def row_matrix():
    return matmul(14102, (1, 6), (6, 4))


@Executable("Matrix product, one column: [5, 3] x [3, 1]", op_type=OP, gradients=True)
def matrix_column():
    return matmul(14103, (5, 3), (3, 1))
