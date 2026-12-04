import torch
import torch.nn.functional as F

from gt.core import Executable

# UC-001: group_norm (see TS-011/README.md)

C = 6


def by_hand(x, groups, eps, unbiased):
    g = x.reshape(x.shape[0], groups, -1)
    variance = g.var(-1, unbiased=unbiased, keepdim=True)
    return ((g - g.mean(-1, keepdim=True)) / torch.sqrt(variance + eps)).reshape(x.shape)


def group_norm(params, seed, affine=True, shape=(2, C, 3, 3)):
    """([input, weight?, bias?], output). `params` is the dict the case passes as `op_params`."""
    g = torch.Generator().manual_seed(seed)
    groups = params["num_groups"]
    eps = params.get("eps", 1e-5)
    x = torch.randn(*shape, generator=g)
    weight = torch.randn(shape[1], generator=g) if affine else None
    bias = torch.randn(shape[1], generator=g) if affine else None
    y = F.group_norm(x, weight=weight, bias=bias, **params)

    # PyTorch uses the biased variance (divide by the number of elements of the group). The
    # suite states that, so it is checked here: the output without weight and bias must be the
    # biased hand computation, and must differ from the unbiased one.
    plain = F.group_norm(x, **params)
    assert torch.allclose(plain, by_hand(x, groups, eps, unbiased=False), atol=1e-6), "biased variance expected"
    assert not torch.allclose(plain, by_hand(x, groups, eps, unbiased=True), atol=1e-4)
    return ([x, weight, bias] if affine else [x]), y


GROUPS_1 = {"num_groups": 1}
GROUPS_2 = {"num_groups": 2}
GROUPS_3 = {"num_groups": 3}
GROUPS_6 = {"num_groups": 6}
GROUPS_2_EPS = {"num_groups": 2, "eps": 0.1}


@Executable("Group normalization, one group (all channels together)", op_type="group_norm", op_params=GROUPS_1)
def affine_groups1():
    return group_norm(GROUPS_1, seed=11101)


@Executable("Group normalization, 2 groups of 3 channels", op_type="group_norm", op_params=GROUPS_2)
def affine_groups2():
    return group_norm(GROUPS_2, seed=11102)


@Executable("Group normalization, 3 groups of 2 channels", op_type="group_norm", op_params=GROUPS_3)
def affine_groups3():
    return group_norm(GROUPS_3, seed=11103)


@Executable("Group normalization, one group per channel", op_type="group_norm", op_params=GROUPS_6)
def affine_groups6():
    return group_norm(GROUPS_6, seed=11104)


@Executable("Group normalization, 3 groups, no weight and bias", op_type="group_norm", op_params=GROUPS_3)
def plain_groups3():
    return group_norm(GROUPS_3, seed=11105, affine=False)


@Executable("Group normalization, 2 groups, eps 0.1", op_type="group_norm", op_params=GROUPS_2_EPS)
def affine_groups2_eps():
    return group_norm(GROUPS_2_EPS, seed=11106)


@Executable("Group normalization, 2 groups, input of rank 3", op_type="group_norm", op_params=GROUPS_2)
def affine_groups2_rank3():
    return group_norm(GROUPS_2, seed=11107, shape=(2, C, 5))
