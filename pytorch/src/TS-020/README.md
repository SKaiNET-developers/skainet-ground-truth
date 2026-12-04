# TS-020: Permute, forward and backward (torch.permute reference)

This test suite holds operation cases *with gradients* for permuting the dimensions of a
tensor. How gradients are stored is defined in [`CONTRACT.md`](../../../CONTRACT.md),
section "Gradients".

The forward, for `dims` a permutation of `0 .. rank - 1`: dimension `i` of the result is
dimension `dims[i]` of the input, and

    result[j_0, ..., j_(rank-1)] = input[k_0, ..., k_(rank-1)]    with k_(dims[i]) = j_i

The backward: the gradient of the input is the gradient of the result permuted back (with
the inverse permutation).

How a case is written:
- `op_type="permute"`.
- The one input is the tensor; the result is the permuted tensor.
- `op_params`: `dims`, a list with one whole number per dimension. Always present.
- `grad_result` is a random seed, so the loss is `sum(result * seed)`; `grad_input_0` is the
  gradient of that loss with respect to the input.

Reference: `torch.permute` and PyTorch autograd, in float64. Each case checks at generation
time (`permute_case.py`):
- every element of the result is the element of the input at the permuted index;
- the gradient equals the seed permuted with the inverse permutation.

Tolerance for a consumer: the values are copied, not computed; they are exact up to the
conversion to float32.

Use Cases (UC files):
- UC-001: the transpose of a matrix; swapping the last two of three and of five dimensions;
  a rotation; NCHW to NHWC; splitting heads (the last dimension stays); a full reversal; the
  identity; dimensions of size 1 (9 cases)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-020 results`
