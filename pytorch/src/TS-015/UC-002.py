import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pooling_case import with_gradients  # noqa: E402

# UC-002: pooling over one dimension, [N, C, L] (see TS-015/README.md)

K2 = {"kernel_size": 2}
K3_S2 = {"kernel_size": 3, "stride": 2}
K3_S1_P1 = {"kernel_size": 3, "stride": 1, "padding": 1}
K4_S3_P2 = {"kernel_size": 4, "stride": 3, "padding": 2}
K3_S2_P1_EXCLUDE = {"kernel_size": 3, "stride": 2, "padding": 1, "count_include_pad": 0}

SHAPE = (2, 3, 11)


@Executable("Max pooling 1D, kernel 2", op_type="max_pool1d", op_params=K2, gradients=True)
def max_k2():
    return with_gradients("max_pool1d", K2, seed=15201, shape=SHAPE)


@Executable("Max pooling 1D, kernel 3, stride 2", op_type="max_pool1d", op_params=K3_S2, gradients=True)
def max_k3_s2():
    return with_gradients("max_pool1d", K3_S2, seed=15202, shape=SHAPE)


@Executable("Max pooling 1D, kernel 3, stride 1, padding 1", op_type="max_pool1d", op_params=K3_S1_P1, gradients=True)
def max_k3_s1_p1():
    return with_gradients("max_pool1d", K3_S1_P1, seed=15203, shape=SHAPE)


@Executable("Max pooling 1D, kernel 4, stride 3, padding 2", op_type="max_pool1d", op_params=K4_S3_P2, gradients=True)
def max_k4_s3_p2():
    return with_gradients("max_pool1d", K4_S3_P2, seed=15204, shape=SHAPE)


@Executable("Average pooling 1D, kernel 2", op_type="avg_pool1d", op_params=K2, gradients=True)
def avg_k2():
    return with_gradients("avg_pool1d", K2, seed=15205, shape=SHAPE)


@Executable("Average pooling 1D, kernel 3, stride 2", op_type="avg_pool1d", op_params=K3_S2, gradients=True)
def avg_k3_s2():
    return with_gradients("avg_pool1d", K3_S2, seed=15206, shape=SHAPE)


@Executable("Average pooling 1D, kernel 3, stride 1, padding 1", op_type="avg_pool1d", op_params=K3_S1_P1, gradients=True)
def avg_k3_s1_p1():
    return with_gradients("avg_pool1d", K3_S1_P1, seed=15207, shape=SHAPE)


@Executable(
    "Average pooling 1D, padding not counted", op_type="avg_pool1d", op_params=K3_S2_P1_EXCLUDE, gradients=True
)
def avg_k3_s2_p1_exclude():
    return with_gradients("avg_pool1d", K3_S2_P1_EXCLUDE, seed=15208, shape=SHAPE)
