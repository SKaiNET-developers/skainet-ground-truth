import torch
import torch.nn.functional as F

from gt.core import Executable

# UC-001: conv_transpose2d over its parameter grid (see TS-010/README.md)
#
# The input is [1, 4, 3, 4] and the kernel 3x2, both non-square, so that a swapped height and
# width shows. The weight is [in_channels, out_channels / groups, kH, kW].

C_IN, C_OUT, IN_H, IN_W, K_H, K_W = 4, 4, 3, 4, 3, 2


def conv_transpose2d(params, seed, bias=False):
    """([input, weight, bias?], output). `params` is the dict the case passes as `op_params`."""
    g = torch.Generator().manual_seed(seed)
    groups = params.get("groups", 1)
    x = torch.randn(1, C_IN, IN_H, IN_W, generator=g)
    w = torch.randn(C_IN, C_OUT // groups, K_H, K_W, generator=g)
    b = torch.randn(C_OUT, generator=g) if bias else None
    y = F.conv_transpose2d(x, w, b, **params)

    # The output size PyTorch documents, per spatial dimension.
    expected = [
        (i - 1) * s - 2 * p + d * (k - 1) + op + 1
        for i, k, s, p, op, d in zip(
            (IN_H, IN_W), (K_H, K_W),
            params.get("stride", (1, 1)), params.get("padding", (0, 0)),
            params.get("output_padding", (0, 0)), params.get("dilation", (1, 1)),
        )
    ]
    assert list(y.shape) == [1, C_OUT, *expected], (params, y.shape, expected)
    return ([x, w] if b is None else [x, w, b]), y


DEFAULTS = {}
STRIDE2_PADDING1_OUTPUT_PADDING1 = {"stride": [2, 2], "padding": [1, 1], "output_padding": [1, 1]}
STRIDE2X1_GROUPS2 = {"stride": [2, 1], "groups": 2}
PADDING1_DILATION2 = {"padding": [1, 1], "dilation": [2, 2]}
STRIDE2_OUTPUT_PADDING1_DILATION2_GROUPS2 = {
    "stride": [2, 2], "output_padding": [1, 1], "dilation": [2, 2], "groups": 2,
}
STRIDE2X1_PADDING1X0_OUTPUT_PADDING1X0 = {"stride": [2, 1], "padding": [1, 0], "output_padding": [1, 0]}
OUTPUT_PADDING1_DILATION2 = {"output_padding": [1, 1], "dilation": [2, 2]}


@Executable("Transposed convolution, all defaults", op_type="conv_transpose2d", op_params=DEFAULTS)
def defaults():
    return conv_transpose2d(DEFAULTS, seed=10101)


@Executable(
    "Transposed convolution, stride 2, padding 1, output padding 1, with bias",
    op_type="conv_transpose2d", op_params=STRIDE2_PADDING1_OUTPUT_PADDING1,
)
def stride2_padding1_output_padding1_bias():
    return conv_transpose2d(STRIDE2_PADDING1_OUTPUT_PADDING1, seed=10102, bias=True)


@Executable(
    "Transposed convolution, stride (2, 1), 2 groups, with bias",
    op_type="conv_transpose2d", op_params=STRIDE2X1_GROUPS2,
)
def stride2x1_groups2_bias():
    return conv_transpose2d(STRIDE2X1_GROUPS2, seed=10103, bias=True)


@Executable(
    "Transposed convolution, padding 1, dilation 2",
    op_type="conv_transpose2d", op_params=PADDING1_DILATION2,
)
def padding1_dilation2():
    return conv_transpose2d(PADDING1_DILATION2, seed=10104)


@Executable(
    "Transposed convolution, stride 2, output padding 1, dilation 2, 2 groups, with bias",
    op_type="conv_transpose2d", op_params=STRIDE2_OUTPUT_PADDING1_DILATION2_GROUPS2,
)
def stride2_output_padding1_dilation2_groups2_bias():
    return conv_transpose2d(STRIDE2_OUTPUT_PADDING1_DILATION2_GROUPS2, seed=10105, bias=True)


@Executable(
    "Transposed convolution, stride (2, 1), padding (1, 0), output padding (1, 0)",
    op_type="conv_transpose2d", op_params=STRIDE2X1_PADDING1X0_OUTPUT_PADDING1X0,
)
def stride2x1_padding1x0_output_padding1x0():
    return conv_transpose2d(STRIDE2X1_PADDING1X0_OUTPUT_PADDING1X0, seed=10106)


@Executable(
    "Transposed convolution, stride 1, output padding 1, dilation 2",
    op_type="conv_transpose2d", op_params=OUTPUT_PADDING1_DILATION2,
)
def output_padding1_dilation2():
    return conv_transpose2d(OUTPUT_PADDING1_DILATION2, seed=10107)
