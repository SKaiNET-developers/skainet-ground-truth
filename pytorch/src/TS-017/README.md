# TS-017: Zero padding and cropping of a feature map (PyTorch reference)

This test suite holds operation cases for zero padding and cropping of the two spatial
dimensions of `[N, C, H, W]`, forward and backward.

How a case is written:
- `op_type` is `zero_pad2d` or `crop2d`.
- `input_0` is the input, `[N, C, H, W]`.
- `op_params` holds `pad` or `crop`: four whole numbers `[left, right, top, bottom]`, the
  order of `torch.nn.functional.pad`. `pad` is the number of zeros added on each side, `crop`
  the number of rows or columns removed from each side.
- Every case stores gradients, see "Gradients" in `CONTRACT.md`.

Reference library: PyTorch. Padding is `torch.nn.functional.pad(x, pad, mode="constant",
value=0)`; cropping is the slice `x[:, :, top:H - bottom, left:W - right]`.

Use Cases (UC files):
- UC-001: padding and cropping by the same amount on every side, by another amount on every
  side, on one side or one dimension only, and by nothing (8 cases)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-017 results`

Notes:
- The gradient of a padded input is the gradient of the result without its border. The
  gradient of a cropped input is the gradient of the result with a border of zeros.
- The values are copied, not computed, so a float32 implementation matches exactly.
