# TS-015: Global pooling and 1D pooling (torch.nn.functional reference)

This test suite holds operation cases for global average and global max pooling over the two
spatial dimensions, and for max and average pooling over one dimension, forward and backward.

How a case is written:
- `op_type` is `global_avg_pool2d`, `global_max_pool2d`, `max_pool1d` or `avg_pool1d`.
- `input_0` is the input: `[N, C, H, W]` for global pooling, `[N, C, L]` for 1D pooling.
- Global pooling: the result is `[N, C]`. With `keep_dims = 1` it is `[N, C, 1, 1]`.
- 1D pooling: `op_params` holds `kernel_size`, and `stride` and `padding` when they are not the
  defaults (`stride = kernel_size`, `padding = 0`). `count_include_pad = 0` on an average
  pooling case means the padding is not counted in the divisor; the default counts it.
- Every case stores gradients, see "Gradients" in `CONTRACT.md`.

Reference library: PyTorch. Global pooling is `adaptive_avg_pool2d(x, 1)` and
`adaptive_max_pool2d(x, 1)`; 1D pooling is `max_pool1d` and `avg_pool1d`.

Use Cases (UC files):
- UC-001: global average and global max pooling: flat result, dimensions kept, a 1x1 map and a
  map of one row (6 cases)
- UC-002: max and average pooling over one dimension: kernel alone, stride, padding, a window
  that does not divide the length, and average pooling that does not count the padding
  (8 cases)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-015 results`

Notes:
- Max pooling pads with negative infinity, so a padded position is never the maximum. Average
  pooling pads with zero.
- The inputs are random, so no window has two equal maxima and the gradient of a maximum is
  not a matter of convention.
- The data is float32 values, computed on in float64 and stored as float32. For a float32
  implementation an absolute tolerance of `1e-5` on the forward and `1e-4` on a gradient is
  appropriate.
