import torch

# Shared by the UC files of TS-019 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.

OPS = {
    "add": torch.add,
    "subtract": torch.sub,
    "multiply": torch.mul,
    "divide": torch.div,
}


def sum_to_shape(t, shape):
    """Sum `t` down to `shape`: over the leading dimensions `shape` lacks and over those where it has 1."""
    while t.dim() > len(shape):
        t = t.sum(0)
    for i, d in enumerate(shape):
        if d == 1 and t.shape[i] != 1:
            t = t.sum(i, keepdim=True)
    return t


def elementwise(op, seed, a_shape, b_shape):
    """An elementwise case with gradients: ([A, B], op(A, B), seed of the backward pass).

    Checked at generation time: the result equals the operation on the two operands expanded
    to the result's shape, and the gradient of each operand is the gradient of the expanded
    operand summed over the dimensions it broadcasts.
    """
    g = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g).double()

    a = randn(*a_shape).requires_grad_()
    b = randn(*b_shape)
    if op == "divide":
        b = b.sign() * (b.abs() + 0.5)  # keep the divisor away from zero
    b = b.requires_grad_()
    out = OPS[op](a, b)
    grad_out = randn(*out.shape)

    a_full = a.detach().expand(out.shape).clone().requires_grad_()
    b_full = b.detach().expand(out.shape).clone().requires_grad_()
    full = OPS[op](a_full, b_full)
    assert torch.equal(out, full), "the result is not the operation on the expanded operands"

    d_a, d_b = torch.autograd.grad(out, [a, b], grad_outputs=grad_out, retain_graph=True)
    d_a_full, d_b_full = torch.autograd.grad(full, [a_full, b_full], grad_outputs=grad_out)
    assert torch.allclose(d_a, sum_to_shape(d_a_full, a.shape), atol=1e-12), "dA is not the summed gradient"
    assert torch.allclose(d_b, sum_to_shape(d_b_full, b.shape), atol=1e-12), "dB is not the summed gradient"
    return [a, b], out, grad_out
