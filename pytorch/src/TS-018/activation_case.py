import torch
import torch.nn.functional as F

# Shared by the UC files of TS-018 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.

# name -> the reference; `params` is the dict the case passes as `op_params`.
REFERENCES = {
    "relu6": lambda x, params: F.relu6(x),
    "hardsigmoid": lambda x, params: F.hardsigmoid(x),
    "hardswish": lambda x, params: F.hardswish(x),
    "softplus": lambda x, params: F.softplus(x, **params),
    "mish": lambda x, params: F.mish(x),
    "selu": lambda x, params: F.selu(x),
}

# Every point where one of the functions changes its formula (0, -3, 3, 6), points on both
# sides of each, and values far out, where softplus must neither overflow nor lose the input.
KINKS = [-25.0, -6.0, -3.5, -3.0, -2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5, 3.0, 3.5, 5.5, 6.0, 6.5, 19.0, 25.0, 80.0]


def at_kinks(name, params):
    """A forward case on fixed values: ([input], output). No gradients, see README.md."""
    x = torch.tensor(KINKS, dtype=torch.float64)
    return [x], REFERENCES[name](x, params)


def with_gradients(name, params, seed, shape=(2, 3, 4, 5)):
    """A case with gradients on random values: ([input], output, seed of the backward pass).

    The data is float32 values computed on in float64, so the stored reference is the float32
    nearest to the exact result.
    """
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(*shape, generator=g) * 3.0).double().requires_grad_()
    d_out = torch.randn(*shape, generator=g).double()  # loss = sum(output * d_out)
    return [x], REFERENCES[name](x, params), d_out


def prelu(seed, shape, slopes):
    """A PReLU case with gradients: ([input, weight], output, seed of the backward pass).

    The weight has one slope, or one per channel; the channels are dimension 1 of the input.
    """
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(*shape, generator=g) * 3.0).double().requires_grad_()
    weight = torch.tensor(slopes, dtype=torch.float32).double().requires_grad_()
    d_out = torch.randn(*shape, generator=g).double()
    return [x, weight], F.prelu(x, weight), d_out
