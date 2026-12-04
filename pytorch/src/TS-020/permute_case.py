import itertools

import torch

# Shared by the UC files of TS-020 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.


def permute(seed, shape, dims):
    """A permute case with gradients: ([X], X.permute(dims), seed of the backward pass).

    Checked at generation time: every element of the result is the element of the input at
    the permuted index, and the gradient is the seed permuted back.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g).double().requires_grad_()
    out = x.permute(*dims)
    grad_out = torch.randn(*out.shape, generator=g).double()

    for index in itertools.product(*[range(d) for d in out.shape]):
        source = [0] * len(dims)
        for axis, d in enumerate(dims):
            source[d] = index[axis]
        assert out[index] == x[tuple(source)], "an element is not at its permuted index"

    (d_x,) = torch.autograd.grad(out, [x], grad_outputs=grad_out, retain_graph=True)
    inverse = [0] * len(dims)
    for axis, d in enumerate(dims):
        inverse[d] = axis
    assert torch.equal(d_x, grad_out.permute(*inverse)), "the gradient is not the seed permuted back"
    return [x], out, grad_out
