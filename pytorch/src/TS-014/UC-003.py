import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matmul_case import matmul  # noqa: E402

# UC-003: leading dimensions that broadcast (see TS-014/README.md)

OP = "matmul"


@Executable("Matrix product, broadcast on the right: [2, 3, 4, 5] x [2, 1, 5, 2]", op_type=OP, gradients=True)
def broadcast_right():
    return matmul(14301, (2, 3, 4, 5), (2, 1, 5, 2))


@Executable("Matrix product, broadcast on the left: [2, 1, 4, 5] x [2, 3, 5, 2]", op_type=OP, gradients=True)
def broadcast_left():
    return matmul(14302, (2, 1, 4, 5), (2, 3, 5, 2))


@Executable("Matrix product, broadcast on both sides: [2, 1, 4, 5] x [1, 3, 5, 2]", op_type=OP, gradients=True)
def broadcast_both():
    return matmul(14303, (2, 1, 4, 5), (1, 3, 5, 2))


@Executable("Matrix product, unequal rank with broadcast: [5, 1, 3, 4] x [7, 4, 2]", op_type=OP, gradients=True)
def broadcast_unequal_rank():
    return matmul(14304, (5, 1, 3, 4), (7, 4, 2))


@Executable("Matrix product, attention scores with a key shared by two query heads: "
            "[2, 3, 2, 6, 4] x [2, 3, 1, 4, 6]", op_type=OP, gradients=True)
def attention_scores_grouped():
    # Q as [batch, kvHeads, queryHeadsPerKvHead, seqQ, headDim], K^T as [batch, kvHeads, 1, headDim, seqKV].
    return matmul(14305, (2, 3, 2, 6, 4), (2, 3, 1, 4, 6))


@Executable("Matrix product, attention weights times a shared value: "
            "[2, 3, 2, 6, 6] x [2, 3, 1, 6, 4]", op_type=OP, gradients=True)
def attention_weights_value():
    return matmul(14306, (2, 3, 2, 6, 6), (2, 3, 1, 6, 4))
