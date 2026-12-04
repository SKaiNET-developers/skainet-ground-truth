# TS-019: Elementwise operations with general broadcasting, forward and backward (PyTorch reference)

This test suite holds operation cases *with gradients* for add, subtract, multiply and divide
on two operands whose shapes differ and broadcast. TS-006 covers a scalar, a channel bias and
a spatial map in NCHW; this suite covers the other patterns: a last dimension of 1, a dimension
of 1 in the middle, an operand of lower rank that is not a trailing bias, and both operands
broadcasting. How gradients are stored is defined in
[`CONTRACT.md`](../../../CONTRACT.md), section "Gradients".

The rule: the shapes are aligned at the right. Two sizes must be equal, or one of them is 1,
and an operand with fewer dimensions is treated as if it had 1 in the missing ones. The result
has the larger size in every dimension, and an operand is repeated along each dimension where
it has 1.

The backward: the gradient of an operand is the gradient of the repeated operand, summed over
every dimension along which it was repeated.

How a case is written:
- `op_type` is `add`, `subtract`, `multiply` or `divide`; no `op_params`.
- The inputs are `A` and `B`; the result is the operation on them.
- `grad_result` is a random seed, so the loss is `sum(result * seed)`; `grad_input_0` and
  `grad_input_1` are the gradients of that loss with respect to `A` and `B`.
- The divisor of a divide case is at least 0.5 in magnitude.

Reference: PyTorch and its autograd, computed in float64. Each case checks at generation time
(`broadcast_case.py`):
- the result equals the operation on the two operands expanded to the result's shape;
- the gradient of each operand equals the gradient of the expanded operand, summed over the
  dimensions it broadcasts.

Tolerance for a consumer in float32: `1e-5` relative for the result, `1e-4` for gradients.

Use Cases (UC files):
- UC-001: one operand broadcasts: a last dimension of 1 on either side, a dimension of 1 in
  the middle, two dimensions of 1, an operand of lower rank, five dimensions (6 cases)
- UC-002: both operands broadcast: a column and a row, two dimensions each, unequal rank,
  a row divided by a column (4 cases)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-019 results`
