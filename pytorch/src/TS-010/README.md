# TS-010: Transposed convolution (torch.nn.functional.conv_transpose2d reference)

This test suite holds operation cases for `conv_transpose2d` over its parameter grid: stride
`(1, 1)`, `(2, 2)` and `(2, 1)`, padding `(0, 0)`, `(1, 1)` and `(1, 0)`, output padding
`(0, 0)`, `(1, 1)` and `(1, 0)`, dilation `(1, 1)` and `(2, 2)`, 1 and 2 groups, with and
without bias.

How a case is written:
- `op_type="conv_transpose2d"`
- The inputs are the input `[N, C_in, H, W]`, the weight `[C_in, C_out / groups, kH, kW]` and,
  when the case has one, the bias `[C_out]`. A case without bias has two inputs.
- `op_params` holds `stride`, `padding`, `output_padding` and `dilation` as `[height, width]`
  and `groups` as a number. An argument that is not written has the default of PyTorch
  (stride 1, padding 0, output padding 0, dilation 1, 1 group).

Reference library: PyTorch (`torch.nn.functional.conv_transpose2d`).

Use Cases (UC files):
- UC-001: the parameter grid (7 cases)

Each case passes the same dict to `op_params` and to the reference, so the fixture cannot
record an argument the reference did not run with. Each case also checks the output size
against `(in - 1) * stride - 2 * padding + dilation * (kernel - 1) + output_padding + 1`.

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-010 results`

Notes:
- The input is `[1, 4, 3, 4]` and the kernel 3x2. Both are non-square, so that a swapped
  height and width shows.
- The data is random with a fixed seed per case, so a rebuild gives the same files.

## Arguments PyTorch rejects

A rejected call has no output, so it cannot be a fixture. `rejected_arguments.py` prints what
PyTorch does with each of these; a consumer can hold its own argument checks to this table.
Output of PyTorch 2.3.1:

| Arguments | PyTorch |
|---|---|
| output padding 2 with stride 2, dilation 1 | rejected: output padding must be smaller than either stride or dilation |
| output padding 1 with stride 1, dilation 1 | rejected: output padding must be smaller than either stride or dilation |
| output padding 1 with stride 1, dilation 2 | accepted, output `[1, 4, 8, 7]` (this is the case `output_padding1_dilation2`) |
| 3 groups with 4 input channels | rejected: weight must be divisible by the groups at dimension 0 |
| padding 3 (the output size would be negative) | rejected: output size is too small |
| padding -1 | rejected: negative padding is not supported |
| stride 0 | rejected: non-positive stride is not supported |
| weight with 3 input channels for a 4-channel input | rejected: the input must have 3 channels |
