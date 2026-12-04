# TS-009: Optimizers (torch.optim reference)

This test suite holds *optimizer cases*. An optimizer case differs from the operation suites:
it does not describe one tensor operation, but an optimizer that is given a gradient step by
step and changes one value. The convention is defined in [`CONTRACT.md`](../../../CONTRACT.md).

How a case is written:
- `op_type="optimizer.<name>"`, for example `optimizer.rmsprop`
- The inputs are the value before the first step, then one gradient per step
- The result is the value after every step, stacked along a new first dimension
- `op_params` holds the arguments the optimizer is constructed with, under their `torch.optim`
  names. `betas` is written as `beta1` and `beta2`, and a boolean as `0` or `1`. `lr` is always
  written. An argument that is not written has the default of `torch.optim`.

Two parameters are not arguments of the optimizer. With `clip_grad_norm` the gradient of every
step is clipped with `torch.nn.utils.clip_grad_norm_` before the step, with `clip_grad_value`
with `torch.nn.utils.clip_grad_value_`. A case with one value has one parameter tensor, so the
norm is the norm of that tensor. Each clipping case asserts that the bound changes some
gradients and leaves others as they are.

The gradients are random tensors, not the gradient of a loss. The case therefore tests the
update rule alone: no model, no loss and no autograd take part.

Reference library: PyTorch (`torch.optim`).

Use Cases (UC files):
- UC-001: SGD (plain, momentum, weight decay, both)
- UC-002: Adam (plain, betas, weight decay, AMSGrad) and AdamW (default and explicit weight decay)
- UC-003: RMSprop (plain, alpha, momentum, weight decay)
- UC-004: Adagrad (plain, learning-rate decay, initial accumulator value, weight decay)
- UC-005: Adadelta (plain, rho, weight decay)
- UC-006: Adamax (plain, betas, weight decay)
- UC-007: gradient clipping before the step: by norm (SGD, SGD with momentum, Adam) and by
  value (SGD, RMSprop)

`optimizer_case.py` is shared by the UC files. Each case passes the same dict to `op_params`
and to the reference, so the fixture cannot record an argument the reference did not run with.

How to run:
- From the `pytorch` directory with your environment activated: `gt src results`

Notes:
- Every case has a value of shape `(2, 3)` and five steps.
- The data is random with a fixed seed per case, so a rebuild gives the same files.
