import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bool_case import compare_fixed  # noqa: E402

# UC-001: the six comparisons on fixed pairs, with zeros, infinities and NaN (see TS-024/README.md)


@Executable("Greater than, fixed pairs with zeros, infinities and NaN", op_type="greater")
def greater_fixed():
    return compare_fixed("greater")


@Executable("Greater than or equal, fixed pairs with zeros, infinities and NaN", op_type="greater_equal")
def greater_equal_fixed():
    return compare_fixed("greater_equal")


@Executable("Less than, fixed pairs with zeros, infinities and NaN", op_type="less")
def less_fixed():
    return compare_fixed("less")


@Executable("Less than or equal, fixed pairs with zeros, infinities and NaN", op_type="less_equal")
def less_equal_fixed():
    return compare_fixed("less_equal")


@Executable("Equal, fixed pairs with zeros, infinities and NaN", op_type="equal")
def equal_fixed():
    return compare_fixed("equal")


@Executable("Not equal, fixed pairs with zeros, infinities and NaN", op_type="not_equal")
def not_equal_fixed():
    return compare_fixed("not_equal")
