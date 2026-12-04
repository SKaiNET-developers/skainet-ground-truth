import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pooling_case import with_gradients  # noqa: E402

# UC-001: global pooling over H and W (see TS-015/README.md)

FLAT = {}
KEEP = {"keep_dims": 1}


@Executable("Global average pooling, [N, C, H, W] to [N, C]", op_type="global_avg_pool2d", op_params=FLAT, gradients=True)
def global_avg():
    return with_gradients("global_avg_pool2d", FLAT, seed=15101, shape=(2, 3, 5, 7))


@Executable("Global average pooling, dimensions kept", op_type="global_avg_pool2d", op_params=KEEP, gradients=True)
def global_avg_keep_dims():
    return with_gradients("global_avg_pool2d", KEEP, seed=15102, shape=(2, 3, 5, 7))


@Executable("Global average pooling of a 1x1 map", op_type="global_avg_pool2d", op_params=FLAT, gradients=True)
def global_avg_one_by_one():
    return with_gradients("global_avg_pool2d", FLAT, seed=15103, shape=(2, 4, 1, 1))


@Executable("Global max pooling, [N, C, H, W] to [N, C]", op_type="global_max_pool2d", op_params=FLAT, gradients=True)
def global_max():
    return with_gradients("global_max_pool2d", FLAT, seed=15104, shape=(2, 3, 5, 7))


@Executable("Global max pooling, dimensions kept", op_type="global_max_pool2d", op_params=KEEP, gradients=True)
def global_max_keep_dims():
    return with_gradients("global_max_pool2d", KEEP, seed=15105, shape=(2, 3, 5, 7))


@Executable("Global max pooling of one row", op_type="global_max_pool2d", op_params=FLAT, gradients=True)
def global_max_one_row():
    return with_gradients("global_max_pool2d", FLAT, seed=15106, shape=(1, 2, 1, 9))
