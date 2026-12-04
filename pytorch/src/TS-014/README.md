# TS-014: Activations (torch.nn.functional reference)

This test suite holds operation cases for seven activations: ReLU6, hard sigmoid, hard swish,
softplus, Mish, SELU and PReLU, forward and backward.

How a case is written:
- `op_type` is the name of the function in `torch.nn.functional`: `relu6`, `hardsigmoid`,
  `hardswish`, `softplus`, `mish`, `selu`, `prelu`.
- `input_0` is the input. A `prelu` case has the weight as `input_1`: one slope, or one slope
  per channel, where the channels are dimension 1 of the input.
- `op_params` is empty, except `beta` for a softplus case that does not use the default `1`.
  Every softplus case uses PyTorch's default `threshold` of `20`.
- A case with gradients stores `grad_result` and `grad_input_<i>`, see "Gradients" in
  `CONTRACT.md`. A PReLU case also stores the gradient of the slope.

Reference library: PyTorch (`torch.nn.functional`).

Use Cases (UC files):
- UC-001: forward on fixed values: every point where a formula changes (`0`, `-3`, `3`, `6`),
  both sides of each, and values far out (7 cases)
- UC-002: forward and backward on random values (7 cases)
- UC-003: PReLU with one slope and with one slope per channel, for inputs of rank 2, 3 and 4
  (4 cases)

The cases of UC-001 store no gradients. At a kink the derivative is a convention (PyTorch
returns one of the two one-sided values), and a consumer may choose the other. The random
values of UC-002 and UC-003 do not hit a kink.

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-014 results`

Notes:
- The definitions the reference uses: `relu6(x) = min(max(x, 0), 6)`,
  `hardsigmoid(x) = relu6(x + 3) / 6`, `hardswish(x) = x * relu6(x + 3) / 6`,
  `softplus(x) = log(1 + exp(beta * x)) / beta` and `x` where `beta * x > 20`,
  `mish(x) = x * tanh(softplus(x))`, `selu(x) = scale * elu(x, alpha)` with
  `alpha = 1.6732632423543772` and `scale = 1.0507009873554805`,
  `prelu(x) = max(x, 0) + weight * min(x, 0)`.
- The data is float32 values, computed on in float64 and stored as float32. For a float32
  implementation an absolute tolerance of `1e-5` on the forward and `1e-4` on a gradient is
  enough, with a relative tolerance of `1e-5` for the values far out.
- The suite needs a gradienttracer that stores gradients (`@Executable(..., gradients=True)`).
