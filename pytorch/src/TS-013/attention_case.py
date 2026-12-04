import math

import torch
import torch.nn.functional as F

# Shared by the UC files of TS-013 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.

MASKED = -1.0e30  # the additive score of a key a query must not attend to
HEAD_DIM = 4


def rules(batch, seq_q, seq_kv, causal, window, right_context, lengths):
    """0 where query row qi attends to key ki, MASKED elsewhere. [batch, 1, seqQ, seqKV].

    Query row `qi` has the absolute position `seqKV - seqQ + qi`, so that a decode step with
    cached keys (seqQ < seqKV) is the last rows of the full pass.
    """
    m = torch.full((batch, 1, seq_q, seq_kv), MASKED, dtype=torch.float64)
    for b in range(batch):
        length = seq_kv if lengths is None else lengths[b]
        for qi in range(seq_q):
            abs_q = seq_kv - seq_q + qi
            first = max(0, abs_q - window + 1) if window > 0 else 0
            end = min(seq_kv, length)
            if causal:
                end = min(end, abs_q + 1)
            if window > 0:
                end = min(end, abs_q + right_context + 1)
            m[b, 0, qi, first:max(first, end)] = 0.0
    return m


def empty_rows(structural):
    """True for a query row the rules leave without any key. [batch, 1, seqQ, 1]."""
    return (structural == MASKED).all(-1, keepdim=True)


def forward(q, k, v, mask, scale, structural):
    """S = scale * Q K^T + rules + mask, P = softmax(S), O = P V.

    In a grouped-query case K and V have fewer heads than Q; each is repeated over its query heads.

    A row the rules leave without any key has the constant score MASKED for every key: its
    weights are uniform and do not depend on Q, K or the mask. Adding MASKED to every score of
    a row would, in exact arithmetic, leave the softmax of the unmasked scores; the uniform
    row is the definition, and it is stated here so that the gradient follows it.
    """
    n_rep = q.shape[1] // k.shape[1]
    k_full = k.repeat_interleave(n_rep, dim=1)
    v_full = v.repeat_interleave(n_rep, dim=1)
    s = scale * q @ k_full.transpose(-1, -2) + structural
    if mask is not None:
        # a mask with one entry per K/V head applies to every query head of that group
        per_kv_head = mask.dim() == 4 and mask.shape[1] == k.shape[1] != q.shape[1]
        s = s + (mask.repeat_interleave(n_rep, dim=1) if per_kv_head else mask)
    s = torch.where(empty_rows(structural), structural.expand_as(s), s)
    p = torch.softmax(s, dim=-1)
    return p @ v_full, p, k_full, v_full


def backward(q, k, p, k_full, v_full, d_o, mask, scale, structural):
    """The backward pass derived by hand. Returns dQ, dK, dV and dM (None without a dense mask).

        dV = P^T dO          dP = dO V^T          dS = P * (dP - rowsum(dP * P))
        dQ = scale * dS K    dK = scale * dS^T Q  dM = dS, summed to the mask's shape

    dS is zero in a row the rules leave without any key: its scores are a constant.
    """
    batch, heads, _, head_dim = q.shape
    kv_heads, seq_kv = k.shape[1], k.shape[2]
    n_rep = heads // kv_heads
    d_v_full = p.transpose(-1, -2) @ d_o
    d_p = d_o @ v_full.transpose(-1, -2)
    d_s = p * (d_p - (d_p * p).sum(-1, keepdim=True))
    d_s = torch.where(empty_rows(structural), torch.zeros_like(d_s), d_s)
    d_q = scale * d_s @ k_full
    d_k_full = scale * d_s.transpose(-1, -2) @ q
    # grouped-query attention: one K/V head serves n_rep query heads, so its gradient is their sum
    d_k = d_k_full.reshape(batch, kv_heads, n_rep, seq_kv, head_dim).sum(2)
    d_v = d_v_full.reshape(batch, kv_heads, n_rep, seq_kv, head_dim).sum(2)
    d_m = None
    if mask is not None:
        d_m = d_s
        if mask.shape[1] == kv_heads != heads:  # per K/V head: sum the query heads of each group
            d_m = d_m.reshape(batch, kv_heads, n_rep, *d_s.shape[2:]).sum(2)
        for axis, size in enumerate(mask.shape):  # broadcast axes of the mask collect a sum
            if size == 1 and d_m.shape[axis] != 1:
                d_m = d_m.sum(axis, keepdim=True)
    return d_q, d_k, d_v, d_m


def attention(params, seed, batch, heads, kv_heads, seq_q, seq_kv, mask_shape=None, torch_reference=None):
    """An attention case with gradients: ([Q, K, V, mask?], O, seed of the backward pass).

    `params` is the dict the case passes as `op_params`. The data is float32 values computed
    on in float64, so the stored reference is the float32 nearest to the exact result.
    """
    g = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g).double()

    q = randn(batch, heads, seq_q, HEAD_DIM).requires_grad_()
    k = randn(batch, kv_heads, seq_kv, HEAD_DIM).requires_grad_()
    v = randn(batch, kv_heads, seq_kv, HEAD_DIM).requires_grad_()
    mask = randn(*mask_shape).requires_grad_() if mask_shape else None
    d_o = randn(batch, heads, seq_q, HEAD_DIM)  # loss = sum(O * d_o)

    scale = params.get("scale", 1.0 / math.sqrt(HEAD_DIM))
    lengths = params.get("key_lengths")
    structural = rules(
        batch, seq_q, seq_kv, bool(params.get("causal", 0)),
        params.get("window", 0), params.get("right_context", 0), lengths,
    )
    out, p, k_full, v_full = forward(q, k, v, mask, scale, structural)
    inputs = [q, k, v] + ([mask] if mask is not None else [])

    # The derivation: the backward pass written by hand must be what autograd computes.
    auto = torch.autograd.grad((out * d_o).sum(), inputs, retain_graph=True)
    hand = backward(q, k, p, k_full, v_full, d_o, mask, scale, structural)
    worst = max((a - h).abs().max().item() for a, h in zip(auto, hand))
    assert worst < 1e-12, (params, worst)

    # Where PyTorch has the same option, the forward must be PyTorch's own.
    if torch_reference is not None:
        k_ref = k.repeat_interleave(heads // kv_heads, 1)
        v_ref = v.repeat_interleave(heads // kv_heads, 1)
        difference = (out - torch_reference(q, k_ref, v_ref)).abs().max().item()
        assert difference < 1e-12, (params, difference)

    # A key beyond the length of its row takes no part, so it gets no gradient.
    if lengths is not None:
        for b, n in enumerate(lengths):
            if 0 < n < seq_kv:
                assert auto[1][b, :, n:].abs().max().item() == 0.0, params
                assert auto[2][b, :, n:].abs().max().item() == 0.0, params
            if n == 0:
                # A row without any key: the result is the mean of the values, whatever Q and K are.
                assert auto[0][b].abs().max().item() == 0.0, params
                assert auto[1][b].abs().max().item() == 0.0, params
                assert auto[2][b].abs().max().item() > 0.0, params
    return inputs, out, d_o


def sdpa(**kwargs):
    """torch.nn.functional.scaled_dot_product_attention with fixed options, as a forward reference."""
    return lambda q, k, v: F.scaled_dot_product_attention(q, k, v, **kwargs)
