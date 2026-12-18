"""A Llama-style decoder written once, run on two backends: plain NumPy, or the NKI kernels.

Weight names and layouts follow Hugging Face LlamaForCausalLM, so real weights can be dropped in.
The NKI backend streams causal attention over query and key tiles of at most 128 rows.
"""

from dataclasses import dataclass, replace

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

    def __post_init__(self):
        if min(self.vocab, self.hidden, self.mlp, self.layers, self.heads, self.kv_heads) < 1:
            raise ValueError("all model dimensions must be positive")
        if self.hidden % (2 * self.heads) or self.heads % self.kv_heads:
            raise ValueError("need even head width and complete groups of query heads")


class KVCache:
    """Fixed-capacity float32 cache for one sequence and one set of weights.

    Only the prefix [:length] is valid. Each layer writes its new K/V rows
    directly into the unused tail, and forward publishes the new length after
    the last layer succeeds. Truncate to reuse a shared prompt across branches.
    """

    def __init__(self, cfg, capacity):
        if capacity < 1:
            raise ValueError("cache capacity must be positive")
        self._cfg = replace(cfg)
        self.length = 0
        self.capacity = capacity
        width = cfg.kv_heads * (cfg.hidden // cfg.heads)
        self.keys = np.empty((cfg.layers, capacity, width), np.float32)
        self.values = np.empty_like(self.keys)

    def check(self, cfg, count):
        if cfg != self._cfg:
            raise ValueError("cache was allocated for a different model configuration")
        if count + self.length > self.capacity:
            raise ValueError(f"cache capacity {self.capacity} exceeded by {self.length + count} tokens")

    def truncate(self, length=0):
        """Roll back to a previous prefix. The next call overwrites stale tail rows."""
        if not isinstance(length, (int, np.integer)) or not 0 <= length <= self.length:
            raise ValueError("can only truncate to an existing prefix")
        self.length = int(length)


def round_bf16(x):
    """Nearest bfloat16 value (ties to even), kept as float32."""
    from ml_dtypes import bfloat16
    return np.asarray(x, np.float32).astype(bfloat16).astype(np.float32)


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

    def matmul(self, a, b, out=None):
        return np.matmul(a.astype(np.float64), b, out=out)

    def add(self, a, b):
        return a + b

    def embed(self, table, ids):
        return table[ids[:, 0]]

    def rmsnorm(self, x, weight, eps):
        return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps) * weight

    def rope(self, x, cos, sin, head, out=None):
        parts = []
        for n in range(0, x.shape[1], head):
            a, b = np.split(x[:, n:n + head], 2, axis=1)
            parts.extend([a * cos - b * sin, b * cos + a * sin])
        return np.concatenate(parts, axis=1, out=out)

    def attention(self, q, k, v, mask, head, kv_heads):
        group, outs = (q.shape[1] // head) // kv_heads, []
        for n in range(q.shape[1] // head):
            g = n // group  # several query heads share one key/value head
            kg, vg = k[:, g * head:(g + 1) * head], v[:, g * head:(g + 1) * head]
            scores = q[:, n * head:(n + 1) * head] @ kg.T / head ** 0.5 + mask
            e = np.exp(scores - scores.max(-1, keepdims=True))
            outs.append(e / e.sum(-1, keepdims=True) @ vg)
        return np.concatenate(outs, axis=1)

    def causal_attention(self, q, k, v, head, kv_heads):
        # Deliberately dense, so the oracle shares no blocking or running state with NKI.
        mask = np.triu(np.full((len(q), len(k)), -np.inf), len(k) - len(q) + 1)
        return self.attention(q, k, v, mask, head, kv_heads)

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

    def __init__(self, kernels, bf16=()):
        """`bf16` names ops whose float inputs are rounded to bfloat16 first (accumulation stays float32)."""
        import nki
        self.sim, self.k, self.bf16 = nki.simulate, kernels, set(bf16)

    def _run(self, name, shape, *args, out=None, **kw):
        if out is None:
            out = np.empty(shape, np.float32)
        elif out.shape != shape or out.dtype != np.float32 or not out.flags.c_contiguous:
            raise ValueError("output must be a contiguous float32 tensor of the requested shape")
        out.fill(np.nan)  # an unwritten element stays NaN, even when reusing cache storage
        args = [np.ascontiguousarray(a, np.int32 if a.dtype.kind in "iu" else np.float32) for a in args]
        if name in self.bf16:
            args = [a if a.dtype.kind == "i" else round_bf16(a) for a in args]
        # Simulated nl.store updates the supplied array, including a contiguous
        # slice of a larger buffer. Returning that view keeps the cache in place.
        self.sim(getattr(self.k, name))(*args, out, **kw)
        return out

    def matmul(self, a, b, out=None):
        return self._run("matmul", (a.shape[0], b.shape[1]), a, b, out=out)

    def add(self, a, b):
        return self._run("add", a.shape, a, b)

    def embed(self, table, ids):
        return self._run("embed", (len(ids), table.shape[1]), table, ids)

    def rmsnorm(self, x, weight, eps):
        return self._run("rmsnorm", x.shape, x, weight[None], eps=eps)

    def rope(self, x, cos, sin, head, out=None):
        return self._run("rope", x.shape, x, cos, sin, head=head, out=out)

    def attention(self, q, k, v, mask, head, kv_heads):
        return self._run("attention", q.shape, q, k, v, mask, head=head, kv_heads=kv_heads)

    def causal_attention(self, q, k, v, head, kv_heads):
        if q.ndim != 2 or k.ndim != 2 or v.ndim != 2 or q.shape[1] == 0:
            raise ValueError("expected rank-two queries, keys and values")
        if head < 1 or head > 128 or kv_heads < 1 or q.shape[1] % (head * kv_heads):
            raise ValueError("head must be in [1, 128] and query heads must form complete KV groups")
        if not 0 < len(q) <= len(k) or k.shape != v.shape or k.shape[1] != head * kv_heads:
            raise ValueError("expected nonempty queries and matching keys/values including the current queries")
        return self._run("causal_attention", q.shape, q, k, v, head=head, kv_heads=kv_heads)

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

    Feed only the new tokens with the same KVCache on each call. A plain
    list is also supported as a baseline that copies the prefix on append.
    Still on the host: the cos/sin tables, and views of weights (transposes).
    """
    t, head = len(tokens), cfg.hidden // cfg.heads
    if not t:
        raise ValueError("at least one token is required")
    fixed = isinstance(cache, KVCache)
    if fixed:
        cache.check(cfg, t)
        past = cache.length
    else:
        past = cache[0][0].shape[0] if cache else 0
        next_cache = []
    freqs = np.outer(np.arange(past, past + t), cfg.theta ** (-np.arange(0, head, 2) / head))
    cos, sin = np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)
    x = ops.embed(weights["model.embed_tokens.weight"], np.asarray(tokens, np.int32)[:, None])
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        def linear(name, v, out=None):
            return ops.matmul(v, weights[p + name + ".weight"].T, out=out)

        h = ops.rmsnorm(x, weights[p + "input_layernorm.weight"], cfg.eps)
        # V projection and K rotation write directly to their destination.
        # Neither requires a second copy of the existing prefix or the tail.
        k_dst = cache.keys[i, past:past + t] if fixed else None
        v_dst = cache.values[i, past:past + t] if fixed else None
        q = ops.rope(linear("self_attn.q_proj", h), cos, sin, head)
        k = ops.rope(linear("self_attn.k_proj", h), cos, sin, head, out=k_dst)
        v = linear("self_attn.v_proj", h, out=v_dst)
        if fixed:
            k, v = cache.keys[i, :past + t], cache.values[i, :past + t]
        elif cache is not None:
            if past:
                k, v = ops.append(cache[i][0], k), ops.append(cache[i][1], v)
            next_cache.append((k, v))
        x = ops.add(x, linear("self_attn.o_proj", ops.causal_attention(q, k, v, head, cfg.kv_heads)))
        h = ops.rmsnorm(x, weights[p + "post_attention_layernorm.weight"], cfg.eps)
        x = ops.add(x, linear("mlp.down_proj", ops.silu_gate(linear("mlp.gate_proj", h), linear("mlp.up_proj", h))))
    x = ops.rmsnorm(x, weights["model.norm.weight"], cfg.eps)
    logits = ops.matmul(x, weights["lm_head.weight"].T)
    if fixed:
        cache.length += t
    elif cache is not None:
        cache[:] = next_cache
    return logits


def greedy(ops, logits):
    """Next-token probabilities and greedy choice from the last position's logits."""
    last = np.asarray(logits[-1:], np.float32)
    return ops.softmax(last)[0], int(ops.argmax(last)[0, 0])
