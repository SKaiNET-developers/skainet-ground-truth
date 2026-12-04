# TS-021: Softmax, log-softmax and cross-entropy where one logit dominates

This test suite holds operation cases with gradients for `softmax`, `log_softmax` and
cross-entropy with class indices. It exists for one defect, which Barron et al. (2026) call
*softmax collapse*.

The defect: with the margin `m = z_t - log(sum of exp(z_j), j != t)`, the gradient of
cross-entropy at the target is `g_t = -exp(-m) / (1 + exp(-m))`, and the gradients of a row
sum to zero. The usual implementation computes `g_t = q_t - 1`. In float32, `q_t` rounds to
`1` once `m` is above about `16.6`, so `g_t` becomes exactly `0` while the other entries stay
positive. `log_softmax` returns exactly `0` at the largest entry for the same reason, and the
gradient of `softmax` at its largest entry is lost in the same way.

How a case is written:
- `op_type` is `softmax`, `log_softmax` or `cross_entropy`.
- `softmax`, `log_softmax`: `input_0` is the logits, `op.dim` the class dimension.
- `cross_entropy`: `input_0` is the logits `[N, C]`, `input_1` the class index of each sample
  as a float, shape `[N]`. `op.target_encoding` is `index`; `op.reduction` is `mean`, `sum`
  or `none`. Only the logits have a gradient, and its seed is all ones, so the stored
  gradient is the gradient of the loss.
- Gradients: `grad_result` and `grad_input_0`, see "Gradients" in `CONTRACT.md`.

Reference: not `torch.softmax`. In float64 it has the same defect, at a margin of about `36.7`.
The reference is the form of the paper, computed in float64 (`softmax_case.py`):

    log_softmax(z)_k = (z_k - z_max) - log1p(sum of exp(z_j - z_max), j != argmax),  0 - log1p(...) at the argmax
    softmax(z)       = exp(log_softmax(z))
    cross_entropy    = log1p(sum of exp(z_j - z_t), j != t)

What PyTorch 2.3.1 returns for the worked example `[9, -9, -9]` with target 0, in float32:
`log_softmax` is `[0, -18, -18]`, and the gradient of `cross_entropy` is
`[0, 1.523e-8, 1.523e-8]`. The reference stores `[-3.046e-8, -18, -18]` and
`[-3.046e-8, 1.523e-8, 1.523e-8]`. Generating the cases prints what the installed PyTorch
returns, so a version that has fixed the defect is noticed.

Before a case is stored, its values and its gradients are asserted against the closed forms
in 50-digit arithmetic (`mpmath`), with a relative tolerance of `1e-12`. A cross-entropy case
also asserts that the gradients of every row sum to zero.

Use Cases (UC files):
- UC-001: `softmax` and `log_softmax`: the worked example of the paper (`[9, -9, -9]`),
  margins from 2 to 60, two equal largest entries, ordinary values, a class dimension that is
  not the last (9 cases)
- UC-002: cross-entropy with class indices: the worked example of the paper, the target
  dominating with margins from 2 to 60, each reduction, another class dominating, ordinary
  values (6 cases)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-021 results`

Tolerance:
- The usual absolute tolerance of `1e-5` does not see this defect: the values in question are
  around `1e-8` and smaller (`1e-26` at a margin of 60). A consumer compares every element
  with `|actual - expected| <= 1e-4 * |expected|`, plus an absolute `1e-30` for an expected
  zero. A float32 implementation of the forms above meets that.
- The margins stay below 88, where `exp(-m)` leaves the float32 range.

Notes:
- The logits are multiples of `0.5`, so they are exact in float32.
- The seeds of UC-001 select the largest entry (and once a small one). With a seed that is
  spread over a row, the lost part of the gradient is hidden behind terms of ordinary size.
- Cross-entropy with soft targets (*softmax cancellation* in the paper) is not in this suite.

Reference:
- Barron, J. T., Gnanapragasam, D., Tschannen, M. (2026). *A Fix for Softmax and
  Cross-Entropy*. arXiv:2610.31642. https://arxiv.org/abs/2610.31642
