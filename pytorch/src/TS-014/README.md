# TS-014: Matrix product with batch dimensions, forward and backward (torch.matmul reference)

This test suite holds operation cases *with gradients* for the matrix product of two tensors
that both have at least two dimensions. How gradients are stored is defined in
[`CONTRACT.md`](../../../CONTRACT.md), section "Gradients".

The forward, for `A` of shape `[..., m, k]` and `B` of shape `[..., k, n]`:

    O[..., i, j] = sum over p of A[..., i, p] * B[..., p, j]

The last two dimensions are the matrices. The dimensions before them are batch dimensions.
They are aligned at the right and broadcast: two sizes must be equal, or one of them is 1, and
an operand with fewer batch dimensions is treated as if it had 1 in the missing ones. The
result has the broadcast batch dimensions followed by `[m, n]`.

The backward, for the gradient `G` of the loss with respect to `O`:

    dA = G B^T        dB = A^T G

each summed over the batch dimensions the operand does not have or has with size 1.

How a case is written:
- `op_type="matmul"`, no `op_params`.
- The inputs are `A` and `B`; the result is `A @ B`.
- `grad_result` is a random seed, so the loss is `sum(O * seed)`; `grad_input_0` and
  `grad_input_1` are the gradients of that loss with respect to `A` and `B`.

Reference: `torch.matmul` and PyTorch autograd, computed in float64. Each case checks at
generation time:
- every matrix of the result is the rank-2 product of one matrix of `A` and one of `B`;
- the backward pass written out above (`matmul_case.py`) equals autograd to `1e-10`.

Tolerance for a consumer in float32: `1e-5` relative for the result of the small cases and
`1e-4` for gradients. The large case of UC-002 sums 160 products per element; allow `1e-4`
relative for its result and `1e-3` for its gradients.

Not in this suite: operands with one dimension (a vector on either side).

Use Cases (UC files):
- UC-001: two matrices; one row; one column (3 cases)
- UC-002: the same batch dimensions on both sides; a batch against one matrix on either
  side; a batch of one; two matrices large enough for a blocked kernel (6 cases)
- UC-003: batch dimensions that broadcast on the right, on the left, on both sides and with
  unequal rank; the two products of grouped-query attention (6 cases)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-014 results`
