import torch

# Shared by the UC files of TS-025 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.

I64 = torch.int64
I32 = torch.int32

MAX = 2 ** 63 - 1
MIN = -(2 ** 63)

# Integers a float32 (2^24), an int32 (2^31) and a float64 (2^53) cannot tell from their
# neighbours, and both ends of the range.
EXACT = [
    0, -1, 16_777_217, -16_777_217, 2_147_483_648, -2_147_483_649,
    9_007_199_254_740_993, -9_007_199_254_740_993, MAX, MIN,
]


def longs(values, shape=None):
    """An int64 tensor."""
    t = torch.tensor(values, dtype=I64)
    return t if shape is None else t.reshape(shape)


def random_longs(seed, shape, low=-(2 ** 40), high=2 ** 40):
    """Random int64 values, most of them beyond what a float32 holds exactly."""
    return torch.randint(low, high, shape, generator=torch.Generator().manual_seed(seed), dtype=I64)


def as_number(mask):
    """A boolean tensor as the fixture stores it: 1.0 where true, 0.0 where false."""
    return mask.to(torch.float32)
