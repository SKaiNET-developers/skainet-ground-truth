# TS-022: Distillation from teacher logits (softmax cancellation)

This test suite holds loss cases with gradients for knowledge distillation, where the targets of
a cross-entropy are the probabilities of a teacher. It exists for the second defect that Barron
et al. (2026) describe, *softmax cancellation*.

The defect: with `p = softmax(teacher)` and `q = softmax(student)`, the gradient of the
cross-entropy with respect to the student logits is `q - p`. When the student is close to the
teacher this is the difference of two nearly equal numbers. What comes out is their rounding
error, and it is not zero when the two sets of logits are equal.

A loss that is given `p` cannot avoid this, because `p` is already rounded. A loss that is given
the teacher's **logits** can. So a case of this suite has both sets of logits.

How a case is written:
- `op_type` is `distillation`.
- `input_0` is the student logits `[N, C]`, `input_1` the teacher logits `[N, C]`.
- `op.temperature` is `T`; `op.reduction` is `mean`, `sum` or `none`.
- The result is `T² · KL(p ‖ q)` per row with `p = softmax(teacher / T)` and
  `q = softmax(student / T)`, reduced as `op.reduction` says (`mean` is the mean over the rows).
- Only the student has a gradient. Its seed is all ones, so the stored gradient is the gradient
  of the loss: `T · (q - p)`, divided by `N` for the mean.
- Gradients: `grad_result` and `grad_input_0`, see "Gradients" in `CONTRACT.md`.

Reference: the mathematics, see "Where a reference value comes from" in `CONTRACT.md`. It is the
form of the paper, computed in float64 from the float32 inputs (`distillation_case.py`), with
`δ = (student - teacher) / T`:

    d = δ - Σ p δ
    KL(p ‖ q) = log1p(Σ p · expm1(d))
    s = d - KL                          (= log(q / p))
    u = p · expm1(s), and q - p where |s| ≥ 1
    q - p = u - q · Σ u

Before a case is stored, its value and its gradient are asserted against `KL` and `q - p` in
50-digit arithmetic (`mpmath`), and the gradients of every row are asserted to sum to zero. The
stored value is the 50-digit one.

What PyTorch 2.3.1 returns, in float32, for `cross_entropy(z, softmax(z))` with `z = [2, 1, 0]`,
where the gradient is zero: `[0, 1.49e-8, 7.45e-9]`. Generating the cases prints what the
installed PyTorch returns, so a version that has fixed the defect is noticed.

Use Cases (UC files):
- UC-001: the student is at, or very close to, the teacher: the worked example of the paper
  (`teacher = [2, 1, 0]`, `student = teacher + [-1e-7, 1e-7, 0]`), equal logits, a student within
  `1e-6`, `1e-4` and `1e-2` of the teacher, temperature 4, a confident teacher (7 cases)
- UC-002: ordinary distillation: each reduction, temperatures 1, 2 and 4, a student far from the
  teacher, and a student that is sure of another class (7 cases)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-022 results`

Tolerance:
- Gradient: `|actual - expected| <= 1e-4 · |expected| + 1e-6 · M`, where `M` is the largest
  absolute entry of the expected gradient of that case. A fixed absolute tolerance does not fit:
  the gradients of UC-001 are around `1e-8`, those of UC-002 around `1`. For the case with equal
  logits `M` is 0, so a consumer has to return exactly zero.
- Value: `|actual - expected| <= 1e-4 · |expected| + 1e-6`. The divergence of a student within
  `1e-4` of the teacher is below `1e-9`; a float32 implementation returns rounding noise there,
  and the absolute part covers it.

Notes:
- An entry of a gradient can be zero next to entries of ordinary size (two classes that both
  models give the same tiny probability). Such an entry is exact only to the rounding of its row,
  which is why the absolute part of the tolerance is in units of `M`.
- Cross-entropy with class indices is in `TS-021`.

References:
- Barron, J. T., Gnanapragasam, D., Tschannen, M. (2026). *A Fix for Softmax and
  Cross-Entropy*. arXiv:2610.31642. https://arxiv.org/abs/2610.31642
- Hinton, G., Vinyals, O., Dean, J. (2015). *Distilling the Knowledge in a Neural Network*.
  arXiv:1503.02531. https://arxiv.org/abs/1503.02531 (the temperature and the factor `T²`)
