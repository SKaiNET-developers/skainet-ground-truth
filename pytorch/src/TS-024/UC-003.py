import os
import sys

import torch
from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bool_case import as_number, logic, mask  # noqa: E402

# UC-003: logic on boolean tensors (see TS-024/README.md)

# Every pair of truth values.
P = [1, 1, 0, 0]
Q = [1, 0, 1, 0]


@Executable("Logical not, both truth values", op_type="logical_not")
def logical_not_table():
    p = mask(P)
    return [as_number(p)], as_number(torch.logical_not(p))


@Executable("Logical and, the truth table", op_type="logical_and")
def logical_and_table():
    return logic("logical_and", mask(P), mask(Q))


@Executable("Logical or, the truth table", op_type="logical_or")
def logical_or_table():
    return logic("logical_or", mask(P), mask(Q))


@Executable("Logical xor, the truth table", op_type="logical_xor")
def logical_xor_table():
    return logic("logical_xor", mask(P), mask(Q))


@Executable("Logical and, [2, 1] against [1, 3]", op_type="logical_and")
def logical_and_broadcast():
    return logic("logical_and", mask([1, 0], (2, 1)), mask([1, 0, 1], (1, 3)))


@Executable("Logical or, [2, 3] against [3]", op_type="logical_or")
def logical_or_broadcast():
    return logic("logical_or", mask([0, 0, 1, 0, 0, 0], (2, 3)), mask([0, 1, 0]))


@Executable("Logical xor, [2, 1, 2] against [3, 1]", op_type="logical_xor")
def logical_xor_broadcast():
    return logic("logical_xor", mask([1, 0, 0, 1], (2, 1, 2)), mask([1, 0, 1], (3, 1)))
