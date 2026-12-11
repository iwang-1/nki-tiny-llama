"""A Llama-style decoder written once, run on two backends: plain NumPy, or the NKI kernels.

Weight names and layouts follow Hugging Face LlamaForCausalLM, so real weights can be dropped in.
shortcut: at most 128 tokens, tile attention over keys if longer generation is needed.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Config:
    vocab: int = 1000
    hidden: int = 192
    mlp: int = 640
    layers: int = 2
    heads: int = 3
    kv_heads: int = 1
    eps: float = 1e-5
    theta: float = 10000.0


def random_weights(cfg, seed=0):
    rng = np.random.default_rng(seed)
    head = cfg.hidden // cfg.heads

    def w(*shape, scale):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    weights = {"model.embed_tokens.weight": w(cfg.vocab, cfg.hidden, scale=1.0),
               "model.norm.weight": w(cfg.hidden, scale=0.1) + 1,
               "lm_head.weight": w(cfg.vocab, cfg.hidden, scale=cfg.hidden**-0.5)}
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        for name, out, into in [("self_attn.q_proj", cfg.hidden, cfg.hidden),
                                ("self_attn.k_proj", cfg.kv_heads * head, cfg.hidden),
                                ("self_attn.v_proj", cfg.kv_heads * head, cfg.hidden),
                                ("self_attn.o_proj", cfg.hidden, cfg.hidden),
                                ("mlp.gate_proj", cfg.mlp, cfg.hidden),
                                ("mlp.up_proj", cfg.mlp, cfg.hidden),
                                ("mlp.down_proj", cfg.hidden, cfg.mlp)]:
            weights[p + name + ".weight"] = w(out, into, scale=into**-0.5)
        for name in ("input_layernorm", "post_attention_layernorm"):
            weights[p + name + ".weight"] = w(cfg.hidden, scale=0.1) + 1
    return weights


class NumPy:
    """The reference: float64, no tiling, written straight from the equations."""

    def matmul(self, a, b):
        return a.astype(np.float64) @ b

    def add(self, a, b):
        return a + b

    def embed(self, table, ids):
        return table[ids[:, 0]]

    def rmsnorm(self, x, weight, eps):
        return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps) * weight

    def rope(self, x, cos, sin, head):
        out = []
        for n in range(0, x.shape[1], head):
            a, b = np.split(x[:, n:n + head], 2, axis=1)
            out.append(np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=1))
        return np.concatenate(out, axis=1)

    def attention(self, q, k, v, mask, head, kv_heads):
        group, outs = (q.shape[1] // head) // kv_heads, []
        for n in range(q.shape[1] // head):
            g = n // group  # several query heads share one key/value head
            kg, vg = k[:, g * head:(g + 1) * head], v[:, g * head:(g + 1) * head]
            scores = q[:, n * head:(n + 1) * head] @ kg.T / head ** 0.5 + mask
            e = np.exp(scores - scores.max(-1, keepdims=True))
            outs.append(e / e.sum(-1, keepdims=True) @ vg)
        return np.concatenate(outs, axis=1)

    def silu_gate(self, gate, up):
        return gate / (1 + np.exp(-gate)) * up

    def softmax(self, x):
        e = np.exp(x - x.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    def argmax(self, x):
        return x.argmax(-1)[:, None]

    def append(self, old, new):
        return np.concatenate([old, new])


class NKI:
    """The port: every op runs as a kernel in NKI's CPU simulator."""

    def __init__(self, kernels):
        import nki
        self.sim, self.k = nki.simulate, kernels

    def _run(self, name, shape, *args, **kw):
        out = np.full(shape, np.nan, np.float32)  # an unwritten element stays NaN and fails validation
        args = [np.ascontiguousarray(a, np.int32 if a.dtype.kind in "iu" else np.float32) for a in args]
        return np.asarray(self.sim(getattr(self.k, name))(*args, out, **kw))

    def matmul(self, a, b):
        return self._run("matmul", (a.shape[0], b.shape[1]), a, b)

    def add(self, a, b):
        return self._run("add", a.shape, a, b)

    def embed(self, table, ids):
        return self._run("embed", (len(ids), table.shape[1]), table, ids)

    def rmsnorm(self, x, weight, eps):
        return self._run("rmsnorm", x.shape, x, weight[None], eps=eps)

    def rope(self, x, cos, sin, head):
        return self._run("rope", x.shape, x, cos, sin, head=head)

    def attention(self, q, k, v, mask, head, kv_heads):
        return self._run("attention", q.shape, q, k, v, mask, head=head, kv_heads=kv_heads)

    def silu_gate(self, gate, up):
        return self._run("silu_gate", gate.shape, gate, up)

    def softmax(self, x):
        return self._run("softmax", x.shape, x)

    def argmax(self, x):
        return self._run("argmax", (len(x), 1), x, np.arange(x.shape[1], dtype=np.float32)[None]).astype(int)

    def append(self, old, new):
        return self._run("append_rows", (len(old) + len(new), old.shape[1]), old, new)


def forward(ops, cfg, weights, tokens, cache=None):
    """Logits for every position, shape [len(tokens), vocab].

    Pass the same list as `cache` on each call to feed only the new tokens: it keeps every layer's
    keys and values, so earlier positions are never recomputed.
    Still on the host: the cos/sin and mask tables, and views of weights (transposes).
    """
    t, head = len(tokens), cfg.hidden // cfg.heads
    past = cache[0][0].shape[0] if cache else 0
    freqs = np.outer(np.arange(past, past + t), cfg.theta ** (-np.arange(0, head, 2) / head))
    cos, sin = np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)
    mask = np.triu(np.full((t, past + t), -1e9, np.float32), past + 1)
    x = ops.embed(weights["model.embed_tokens.weight"], np.asarray(tokens, np.int32)[:, None])
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        linear = lambda name, v: ops.matmul(v, weights[p + name + ".weight"].T)
        h = ops.rmsnorm(x, weights[p + "input_layernorm.weight"], cfg.eps)
        q, k, v = (linear(f"self_attn.{n}_proj", h) for n in "qkv")
        # Keys are stored already rotated, so only new positions go through RoPE.
        q, k = ops.rope(q, cos, sin, head), ops.rope(k, cos, sin, head)
        if cache is not None:
            if past:
                k, v = ops.append(cache[i][0], k), ops.append(cache[i][1], v)
            cache[i:i + 1] = [(k, v)]
        x = ops.add(x, linear("self_attn.o_proj", ops.attention(q, k, v, mask, head, cfg.kv_heads)))
        h = ops.rmsnorm(x, weights[p + "post_attention_layernorm.weight"], cfg.eps)
        x = ops.add(x, linear("mlp.down_proj", ops.silu_gate(linear("mlp.gate_proj", h), linear("mlp.up_proj", h))))
    x = ops.rmsnorm(x, weights["model.norm.weight"], cfg.eps)
    return ops.matmul(x, weights["lm_head.weight"].T)


def greedy(ops, logits):
    """Next-token probabilities and greedy choice from the last position's logits."""
    last = np.asarray(logits[-1:], np.float32)
    return ops.softmax(last)[0], int(ops.argmax(last)[0, 0])
