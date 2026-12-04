import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matmul_case import matmul  # noqa: E402

# UC-002: the same leading dimensions on both sides, or on one side only (see TS-014/README.md)

OP = "matmul"


@Executable("Matrix product, one batch dimension: [2, 3, 4] x [2, 4, 5]", op_type=OP, gradients=True)
def batch_batch():
    return matmul(14201, (2, 3, 4), (2, 4, 5))


@Executable("Matrix product, two batch dimensions: [2, 3, 4, 5] x [2, 3, 5, 2]", op_type=OP, gradients=True)
def batch2_batch2():
    return matmul(14202, (2, 3, 4, 5), (2, 3, 5, 2))


@Executable("Matrix product, a batch of activations and one weight: [2, 6, 4] x [4, 3]", op_type=OP, gradients=True)
def batch_matrix():
    # The gradient of the weight is the sum over the batch.
    return matmul(14203, (2, 6, 4), (4, 3))


@Executable("Matrix product, one matrix and a batch: [3, 4] x [2, 4, 5]", op_type=OP, gradients=True)
def matrix_batch():
    return matmul(14204, (3, 4), (2, 4, 5))


@Executable("Matrix product, a batch of one: [1, 3, 4] x [1, 4, 5]", op_type=OP, gradients=True)
def batch_of_one():
    return matmul(14205, (1, 3, 4), (1, 4, 5))


@Executable("Matrix product, two large matrices: [2, 168, 160] x [2, 160, 152]", op_type=OP, gradients=True)
def large_batch():
    # About 4.1 million multiply-adds per matrix: enough for an implementation to leave its
    # small-matrix path for a blocked or vectorized kernel.
    return matmul(14206, (2, 168, 160), (2, 160, 152))
