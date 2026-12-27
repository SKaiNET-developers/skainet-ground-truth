import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

# Shared by the UC files of TS-201 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.
#
# The stored values are those of the Hugging Face modules. The library does some steps in float32
# whatever its input is; `in_float64` runs it without that rounding. `delta_net` and
# `gated_attention` write the same layers out token by token. Every case asserts that the written
# form equals the float64 run, and that the library as it is differs only by float32 rounding.

EXACT = 1e-12
ROUNDING = 2e-6  # relative to the largest value of the result


def in_float64(run):
    """`run()` with every conversion to float32 inside it left out."""
    to, as_float, softmax = torch.Tensor.to, torch.Tensor.float, F.softmax

    def keep(t, *args, **kwargs):
        if torch.float32 in args or kwargs.get("dtype") is torch.float32:
            return t
        return to(t, *args, **kwargs)

    torch.Tensor.to = keep
    torch.Tensor.float = lambda t, *args, **kwargs: t.double()
    F.softmax = lambda x, dim=None, **kwargs: softmax(x, dim=dim)
    try:
        with torch.no_grad():
            return run()
    finally:
        torch.Tensor.to, torch.Tensor.float, F.softmax = to, as_float, softmax


def config(p):
    c = Qwen3_5TextConfig(
        vocab_size=32, hidden_size=p["hidden_size"], intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=p.get("heads", 4), num_key_value_heads=p.get("kv_heads", 2),
        head_dim=p.get("head_dim", 16), rms_norm_eps=p.get("eps", 1e-6), max_position_embeddings=256,
        linear_conv_kernel_dim=p.get("conv_kernel", 4),
        linear_key_head_dim=p.get("state_size", 8), linear_value_head_dim=p.get("state_size", 8),
        linear_num_key_heads=p.get("key_heads", 2), linear_num_value_heads=p.get("value_heads", 2),
        layer_types=["linear_attention", "full_attention"],
        rope_parameters=dict(
            rope_type="default", rope_theta=p.get("rope_base", 10000.0),
            partial_rotary_factor=p.get("rotary_dim", 8) / p.get("head_dim", 16),
            mrope_section=[2, 1, 1], mrope_interleaved=True),
    )
    c._attn_implementation = "eager"
    return c


def randomise(module, seed):
    """Float32 weights with a fixed seed, held as float64. Zero-centred norms stay zero-centred."""
    g = torch.Generator().manual_seed(seed)
    for name, p in module.named_parameters():
        r = torch.randn(p.shape, generator=g)
        if name == "A_log":
            r = torch.log(torch.rand(p.shape, generator=g) * 1.95 + 0.05)
        elif name == "norm.weight":
            r = 1 + 0.2 * r
        elif name.endswith("norm.weight"):
            r = 0.2 * r
        else:
            r = 0.3 * r
        p.data = r
    return module.double().eval()


def sequence(p, seed):
    return torch.randn(1, p["tokens"], p["hidden_size"], generator=torch.Generator().manual_seed(seed)).double()


def reference(run, written, what):
    """The library's result in float64, after both checks."""
    exact = in_float64(run)
    with torch.no_grad():
        plain = run()
    size = exact.abs().max()
    worst = ((exact - written).abs().max() / size).item()
    rounding = ((exact - plain).abs().max() / size).item()
    assert worst < EXACT, f"{what}: library and written-out form differ by {worst}"
    assert rounding < ROUNDING, f"{what}: the library's own rounding is {rounding}"
    return exact


def rotate(x, positions, rotary_dim, base):
    """Rotates the first `rotary_dim` values of x [.., tokens, headDim]; i is paired with i + rotary_dim / 2."""
    half = rotary_dim // 2
    freq = base ** (-torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim)
    angle = positions.double()[:, None] * freq
    a, b, rest = x[..., :half], x[..., half:rotary_dim], x[..., rotary_dim:]
    return torch.cat([a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin(), rest], -1)


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def library_rope(c, positions):
    ids = positions[None, None].expand(3, 1, -1)  # equal temporal, height and width ids: text
    rope = hf.Qwen3_5TextRotaryEmbedding(c)
    rotary_dim = 2 * rope.inv_freq.shape[0]
    base = c.rope_parameters["rope_theta"]
    exact = base ** (-torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim)
    assert torch.allclose(rope.inv_freq.double(), exact, rtol=1e-6)
    rope.inv_freq = exact  # the library builds the same frequencies in float32
    return rope(torch.zeros(1, dtype=torch.float64), ids)


def rope_case(p, seed):
    c = config({"hidden_size": 24, **p})
    x = torch.randn(1, 2, p["tokens"], p["head_dim"], generator=torch.Generator().manual_seed(seed)).double()
    positions = torch.arange(p["tokens"]) + p["start"]
    written = rotate(x, positions, p["rotary_dim"], p["rope_base"])
    return [x], reference(lambda: hf.apply_rotary_pos_emb(x, x, *library_rope(c, positions))[0], written, "rope")


def gated_attention(w, x, p):
    heads, kv, d, eps = p["heads"], p["kv_heads"], p["head_dim"], p["eps"]
    n = x.shape[0]
    q, gate = (x @ w["q_proj.weight"].T).view(n, heads, 2 * d).split(d, -1)
    k = (x @ w["k_proj.weight"].T).view(n, kv, d)
    v = (x @ w["v_proj.weight"].T).view(n, kv, d)
    pos = torch.arange(n)
    q = rotate((rms(q, eps) * (1 + w["q_norm.weight"])).transpose(0, 1), pos, p["rotary_dim"], p["rope_base"])
    k = rotate((rms(k, eps) * (1 + w["k_norm.weight"])).transpose(0, 1), pos, p["rotary_dim"], p["rope_base"])
    out = torch.zeros(n, heads, d, dtype=torch.float64)
    for h in range(heads):
        g = h // (heads // kv)
        for t in range(n):
            s = k[g, : t + 1] @ q[h, t] / d ** 0.5
            out[t, h] = torch.softmax(s, 0) @ v[: t + 1, g]
    return (out * gate.sigmoid()).reshape(n, -1) @ w["o_proj.weight"].T


def attention_case(p, seed):
    c = config(p)
    layer = randomise(hf.Qwen3_5Attention(c, 1), seed)
    x = sequence(p, seed + 1)
    n = p["tokens"]
    mask = torch.full((n, n), float("-inf"), dtype=torch.float64).triu(1)[None, None]
    w = {i: t.detach() for i, t in layer.named_parameters()}
    y = reference(lambda: layer(x, library_rope(c, torch.arange(n)), mask)[0][0], gated_attention(w, x[0], p),
                  "gated attention")
    names = ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]
    return [x[0]] + [w[f"{i}.weight"] for i in names], y


def delta_net(w, x, p, history=None, state=None):
    """One token at a time. Returns the output, the convolution history and the state."""
    kh, vh, d, width = p["key_heads"], p["value_heads"], p["state_size"], p["conv_kernel"]
    channels = (2 * kh + vh) * d
    history = torch.zeros(width - 1, channels, dtype=torch.float64) if history is None else history
    state = torch.zeros(vh, d, d, dtype=torch.float64) if state is None else state.clone()
    kernel = w["conv1d.weight"][:, 0]  # [channels, width], the newest token last
    decay = -w["A_log"].exp()
    out = []
    for t in range(x.shape[0]):
        qkv = w["in_proj_qkv.weight"] @ x[t]
        window = torch.cat([history, qkv[None]])
        history = window[1:]
        mixed = F.silu((window.T * kernel).sum(-1))
        q, k, v = mixed.split([kh * d, kh * d, vh * d])
        q, k = (y.view(kh, d) for y in (q, k))
        q, k = (y * torch.rsqrt(y.pow(2).sum(-1, keepdim=True) + 1e-6) for y in (q, k))
        v = v.view(vh, d)
        g = decay * F.softplus(w["in_proj_a.weight"] @ x[t] + w["dt_bias"])
        beta = (w["in_proj_b.weight"] @ x[t]).sigmoid()
        z = (w["in_proj_z.weight"] @ x[t]).view(vh, d)
        o = torch.zeros(vh, d, dtype=torch.float64)
        for h in range(vh):
            j = h // (vh // kh)  # value heads of one key head are neighbours
            s = state[h] * g[h].exp()
            s = s + torch.outer(k[j], (v[h] - k[j] @ s) * beta[h])
            state[h] = s
            o[h] = (q[j] / d ** 0.5) @ s
        o = rms(o, p["eps"]) * w["norm.weight"] * F.silu(z)
        out.append(w["out_proj.weight"] @ o.reshape(-1))
    return torch.stack(out), history, state


DELTA_WEIGHTS = ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight",
                 "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight"]


def delta_case(p, seed):
    """With `split`, the result is computed in two calls and must equal the whole sequence."""
    layer = randomise(hf.Qwen3_5GatedDeltaNet(config(p), 0), seed)
    x = sequence(p, seed + 1)
    w = {n: t.detach() for n, t in layer.named_parameters()}
    first = p.get("split", p["tokens"])
    written, history, state = delta_net(w, x[0, :first], p)
    if first < p["tokens"]:
        written = torch.cat([written, delta_net(w, x[0, first:], p, history, state)[0]])
    return [x[0]] + [w[n] for n in DELTA_WEIGHTS], reference(lambda: layer(x)[0], written, "gated delta net")
