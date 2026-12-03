# TS-011: Group normalization (torch.nn.functional.group_norm reference)

This test suite holds operation cases for `group_norm`: 1, 2, 3 and 6 groups over 6 channels,
with and without weight and bias, a non-default `eps`, and an input of rank 3.

How a case is written:
- `op_type="group_norm"`
- The inputs are the input `[N, C, *]` and, when the case has them, the weight `[C]` (gamma)
  and the bias `[C]` (beta). A case without weight and bias has one input.
- `op_params` holds `num_groups` and, when it is not the default of PyTorch (`1e-5`), `eps`.

Reference library: PyTorch (`torch.nn.functional.group_norm`, which `torch.nn.GroupNorm` calls).

Use Cases (UC files):
- UC-001: group counts, no weight and bias, eps, rank 3 (7 cases)

Each case passes the same dict to `op_params` and to the reference, so the fixture cannot
record an argument the reference did not run with.

PyTorch normalizes with the biased variance: it divides by the number of elements of the
group. Each case checks that against a hand computation, and checks that the unbiased
variance gives a different output.

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-011 results`

Notes:
- The input is `[2, 6, 3, 3]`, and `[2, 6, 5]` for the rank 3 case.
- The data is random with a fixed seed per case, so a rebuild gives the same files.
