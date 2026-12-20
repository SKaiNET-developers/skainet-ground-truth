import torch

# Shared by the UC files of TS-024 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.

# op_type -> the reference.
COMPARISONS = {
    "greater": torch.gt,
    "greater_equal": torch.ge,
    "less": torch.lt,
    "less_equal": torch.le,
    "equal": torch.eq,
    "not_equal": torch.ne,
}

LOGIC = {
    "logical_and": torch.logical_and,
    "logical_or": torch.logical_or,
    "logical_xor": torch.logical_xor,
}

INF = float("inf")
NAN = float("nan")

# Pairs that are equal, smaller and larger, both signs of zero, both infinities, and NaN on
# either side and on both.
LEFT = [-2.0, 0.5, 0.0, 3.0, NAN, 1.0, -INF, -7.5, INF, NAN, INF, 1e-45]
RIGHT = [-2.0, 0.25, -0.0, 4.0, 1.0, NAN, -1.0, -7.5, INF, NAN, -INF, 0.0]


def as_number(mask):
    """A boolean tensor as the fixture stores it: 1.0 where true, 0.0 where false."""
    return mask.to(torch.float32)


def compare_fixed(name):
    """A comparison on the fixed pairs: ([a, b], result)."""
    a = torch.tensor(LEFT, dtype=torch.float32)
    b = torch.tensor(RIGHT, dtype=torch.float32)
    return [a, b], as_number(COMPARISONS[name](a, b))


def whole_numbers(shape, generator):
    """Random whole numbers from -2 to 2 as float32, so that equal pairs are common."""
    return torch.randint(-2, 3, shape, generator=generator).to(torch.float32)


def compare_broadcast(name, seed, shape_a=(3, 1, 4), shape_b=(2, 1)):
    """A comparison of two shapes that broadcast against each other: ([a, b], result)."""
    g = torch.Generator().manual_seed(seed)
    a = whole_numbers(shape_a, g)
    b = whole_numbers(shape_b, g)
    return [a, b], as_number(COMPARISONS[name](a, b))


def compare_one_value(name, seed, shape, value, value_first=False):
    """A comparison of a tensor with one value, given as a tensor of one element: ([a, b], result).

    The value is fixed, inside the range of the random operand, so the result is not constant.
    """
    x = whole_numbers(shape, torch.Generator().manual_seed(seed))
    one = torch.tensor([value], dtype=torch.float32)
    a, b = (one, x) if value_first else (x, one)
    return [a, b], as_number(COMPARISONS[name](a, b))


def mask(values, shape=None):
    """A boolean tensor from 0 and 1."""
    t = torch.tensor(values, dtype=torch.bool)
    return t if shape is None else t.reshape(shape)


def logic(name, a, b):
    """A logic operation with two operands: ([a, b] as 0 and 1, result)."""
    return [as_number(a), as_number(b)], as_number(LOGIC[name](a, b))


def where_with_gradients(condition, a, b, seed):
    """`torch.where` with gradients: ([condition, a, b], result, seed of the backward pass).

    The condition is stored as 0 and 1 and has no gradient. The values are float32 values
    computed on in float64: `where` copies, so the result is exact either way.
    """
    g = torch.Generator().manual_seed(seed)
    a = a.double().requires_grad_()
    b = b.double().requires_grad_()
    result = torch.where(condition, a, b)
    d_out = torch.randn(*result.shape, generator=g).double()  # loss = sum(result * d_out)
    return [as_number(condition), a, b], result, d_out
