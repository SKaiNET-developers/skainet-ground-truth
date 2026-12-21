import os
import sys

import torch
from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from int_case import EXACT, I32, I64, as_number, longs  # noqa: E402

# UC-001: conversions to and from int64 (see TS-025/README.md)

OP = "convert"


def params(source, target):
    return {"from": source, "to": target}


@Executable("int32 to int64: every value is kept", op_type=OP, op_params=params("int32", "int64"), integers=True)
def int32_to_int64():
    x = torch.tensor([0, 1, -1, 2 ** 31 - 1, -(2 ** 31), 123_456_789], dtype=I32)
    return [x], x.to(I64)


@Executable("float32 to int64: the fraction is dropped, toward zero", op_type=OP,
            op_params=params("float32", "int64"), integers=True)
def float32_to_int64():
    x = torch.tensor([2.9, -2.9, 0.5, -0.5, -0.0, 3e9, -3e9, 1e18, 16_777_216.0, 123.0], dtype=torch.float32)
    return [x], x.to(I64)


@Executable("bool to int64: true is 1", op_type=OP, op_params=params("bool", "int64"), integers=True)
def bool_to_int64():
    x = torch.tensor([True, False, True, True, False])
    return [as_number(x)], x.to(I64)


@Executable("int64 to int32: the low 32 bits are kept", op_type=OP, op_params=params("int64", "int32"),
            integers=True)
def int64_to_int32():
    x = longs(EXACT + [7, -7, 4_294_967_297, 2 ** 31 - 1, -(2 ** 31)])
    return [x], x.to(I32)


@Executable("int64 to float32: the nearest float", op_type=OP, op_params=params("int64", "float32"),
            integers=True)
def int64_to_float32():
    x = longs(EXACT + [3, -3, 16_777_219, 33_554_433])
    return [x], x.to(torch.float32)


@Executable("int64 to bool: every value but zero is true", op_type=OP, op_params=params("int64", "bool"),
            integers=True)
def int64_to_bool():
    x = longs(EXACT + [1, 4_294_967_296, 0])
    return [x], as_number(x.to(torch.bool))
