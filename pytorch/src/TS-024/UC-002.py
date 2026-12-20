import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bool_case import compare_broadcast, compare_one_value  # noqa: E402

# UC-002: the six comparisons of operands that broadcast (see TS-024/README.md)


@Executable("Greater than, [3, 1, 4] against [2, 1]", op_type="greater")
def greater_broadcast():
    return compare_broadcast("greater", seed=24201)


@Executable("Greater than or equal, [3, 1, 4] against [2, 1]", op_type="greater_equal")
def greater_equal_broadcast():
    return compare_broadcast("greater_equal", seed=24202)


@Executable("Less than, [3, 1, 4] against [2, 1]", op_type="less")
def less_broadcast():
    return compare_broadcast("less", seed=24203)


@Executable("Less than or equal, [3, 1, 4] against [2, 1]", op_type="less_equal")
def less_equal_broadcast():
    return compare_broadcast("less_equal", seed=24204)


@Executable("Equal, [3, 1, 4] against [2, 1]", op_type="equal")
def equal_broadcast():
    return compare_broadcast("equal", seed=24205)


@Executable("Not equal, [3, 1, 4] against [2, 1]", op_type="not_equal")
def not_equal_broadcast():
    return compare_broadcast("not_equal", seed=24206)


@Executable("Greater than, [2, 3] against one value", op_type="greater")
def greater_one_value():
    return compare_one_value("greater", seed=24207, shape=(2, 3), value=0.0)


@Executable("Less than, one value against [2, 3]", op_type="less")
def less_one_value_first():
    return compare_one_value("less", seed=24209, shape=(2, 3), value=0.0, value_first=True)
