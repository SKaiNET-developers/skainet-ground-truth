import torch

# Shared by the UC files of TS-014 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.


def sum_to_shape(t, shape):
    """Sum `t` down to `shape`: over the leading dimensions `shape` lacks and over those where it has 1."""
    while t.dim() > len(shape):
        t = t.sum(0)
    for i, d in enumerate(shape):
        if d == 1 and t.shape[i] != 1:
            t = t.sum(i, keepdim=True)
    return t


def matmul(seed, a_shape, b_shape):
    """A matrix product case with gradients: ([A, B], A @ B, seed of the backward pass).

    Both operands have at least two dimensions. Checked at generation time: every matrix of
    the result is the product of one matrix of A and one of B (the leading dimensions
    broadcast), and the backward pass written out by hand equals autograd.
    """
    g = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g).double()

    a = randn(*a_shape).requires_grad_()
    b = randn(*b_shape).requires_grad_()
    out = a @ b
    grad_out = randn(*out.shape)

    lead = out.shape[:-2]
    a_full = a.expand(*lead, *a.shape[-2:]).reshape(-1, *a.shape[-2:])
    b_full = b.expand(*lead, *b.shape[-2:]).reshape(-1, *b.shape[-2:])
    pairs = torch.stack([a_full[i] @ b_full[i] for i in range(a_full.shape[0])]).reshape(out.shape)
    assert torch.allclose(out, pairs, atol=1e-12), "the result is not the product of each pair of matrices"

    d_a, d_b = torch.autograd.grad(out, [a, b], grad_outputs=grad_out, retain_graph=True)
    by_hand_a = sum_to_shape(grad_out @ b.transpose(-1, -2), a.shape)
    by_hand_b = sum_to_shape(a.transpose(-1, -2) @ grad_out, b.shape)
    assert torch.allclose(d_a, by_hand_a, atol=1e-10), "dA differs from sum(G B^T)"
    assert torch.allclose(d_b, by_hand_b, atol=1e-10), "dB differs from sum(A^T G)"
    return [a, b], out, grad_out
