import os
import sys

import torch
from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from int_case import MAX, MIN, longs, random_longs  # noqa: E402

# UC-002: arithmetic on int64 (see TS-025/README.md)

# Pairs whose sum, difference and product a float64 cannot hold exactly.
LEFT = [9_007_199_254_740_993, -9_007_199_254_740_993, 16_777_217, 3_037_000_499, -1, 0, 123_456_789_012, 7]
RIGHT = [2, 9_007_199_254_740_992, 16_777_217, 3_037_000_499, 1, -5, -98_765_432, -7]


@Executable("Sum of large integers", op_type="add", integers=True)
def add_large():
    a, b = longs(LEFT), longs(RIGHT)
    return [a, b], a + b


@Executable("Difference of large integers", op_type="subtract", integers=True)
def subtract_large():
    a, b = longs(LEFT), longs(RIGHT)
    return [a, b], a - b


@Executable("Product of large integers", op_type="multiply", integers=True)
def multiply_large():
    a, b = longs(LEFT), longs(RIGHT)
    return [a, b], a * b


@Executable("Sum past the end of the range wraps around", op_type="add", integers=True)
def add_wraps():
    a = longs([MAX, MIN, MAX, MIN])
    b = longs([1, -1, MAX, MIN])
    return [a, b], a + b


@Executable("Product past the end of the range wraps around", op_type="multiply", integers=True)
def multiply_wraps():
    a = longs([MAX, MIN, 4_294_967_296, 3_037_000_500, MIN])
    b = longs([2, 2, 4_294_967_296, 3_037_000_500, -1])
    return [a, b], a * b


@Executable("Quotient is cut toward zero", op_type="divide", integers=True)
def divide_toward_zero():
    a = longs([7, -7, 7, -7, 9_007_199_254_740_993, -9_007_199_254_740_993, MAX, MIN, 0, 1])
    b = longs([2, 2, -2, -2, 2, 2, 3, 3, 5, MAX])
    return [a, b], torch.div(a, b, rounding_mode="trunc")


@Executable("Sum of [3, 1, 4] and [2, 1], broadcast", op_type="add", integers=True)
def add_broadcast():
    a, b = random_longs(25201, (3, 1, 4)), random_longs(25202, (2, 1))
    return [a, b], a + b


@Executable("Product of [2, 3] and one value", op_type="multiply", integers=True)
def multiply_one_value():
    a, b = random_longs(25203, (2, 3), -(2 ** 30), 2 ** 30), longs([-3])
    return [a, b], a * b
