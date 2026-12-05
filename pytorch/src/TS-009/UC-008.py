import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from laprop_reference import LaProp, assert_matches_authors_form  # noqa: E402
from optimizer_case import trajectory  # noqa: E402

# UC-008: LaProp (optimizer cases, see TS-009/README.md and laprop_reference.py)

PLAIN = {"lr": 0.05}
BETAS = {"lr": 0.05, "beta1": 0.8, "beta2": 0.95}
EPS = {"lr": 0.05, "eps": 1e-8}
DECOUPLED = {"lr": 0.05, "weight_decay": 0.1}
ON_THE_GRADIENT = {"lr": 0.05, "weight_decay": 0.1, "decoupled_weight_decay": 0}


def without_weight_decay(params, seed, **kwargs):
    """A case that is also asserted against the form of the authors' code."""
    inputs, result = trajectory(LaProp, params, seed, **kwargs)
    assert_matches_authors_form(inputs, params)
    return inputs, result


@Executable("LaProp", op_type="optimizer.laprop", op_params=PLAIN)
def laprop_plain():
    return without_weight_decay(PLAIN, seed=9801)


@Executable("LaProp, betas 0.8 and 0.95", op_type="optimizer.laprop", op_params=BETAS)
def laprop_betas():
    return without_weight_decay(BETAS, seed=9802)


@Executable("LaProp, ten steps", op_type="optimizer.laprop", op_params=PLAIN)
def laprop_ten_steps():
    return without_weight_decay(PLAIN, seed=9803, steps=10)


@Executable("LaProp, eps 1e-8 with gradients around 1e-8", op_type="optimizer.laprop", op_params=EPS)
def laprop_eps():
    # With gradients of the size of eps, eps is a visible part of the denominator: this case
    # tells an eps outside the root from one inside it, and from one that is not there.
    return without_weight_decay(EPS, seed=9804, gradient_scale=1e-8)


@Executable("LaProp, decoupled weight decay 0.1", op_type="optimizer.laprop", op_params=DECOUPLED)
def laprop_decoupled_weight_decay():
    return trajectory(LaProp, DECOUPLED, seed=9805)


@Executable("LaProp, weight decay 0.1 on the gradient", op_type="optimizer.laprop", op_params=ON_THE_GRADIENT)
def laprop_weight_decay_on_the_gradient():
    return trajectory(LaProp, ON_THE_GRADIENT, seed=9806)
