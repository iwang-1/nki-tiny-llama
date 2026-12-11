"""NKI kernels for a Llama-style decoder. Rows sit on partitions, so each tile has at most 128."""

import nki
import nki.language as nl


@nki.jit
def matmul(a, b, out):
    """out = a @ b, tiled for any size."""
    m, k = a.shape
    n = b.shape[1]
    for i in range(0, m, 128):
        rows = min(128, m - i)
        for c in range(0, n, 512):
            cols = min(512, n - c)
            acc = nl.zeros((rows, cols), dtype=nl.float32)
            for j in range(0, k, 128):
                depth = min(128, k - j)
                # The tensor engine takes the left operand as [K, M], from SBUF.
                at = nl.copy(nl.transpose(nl.load(a[i:i + rows, j:j + depth])))
                acc[:, :] = nl.add(acc, nl.matmul(at, nl.load(b[j:j + depth, c:c + cols]), transpose_x=True))
            nl.store(out[i:i + rows, c:c + cols], value=acc)
    return out


@nki.jit
def rmsnorm(x, weight, out, eps):
    """x is [T, D]; weight is [1, D]."""
    scale = nl.load(weight)
    for i in range(0, x.shape[0], 128):
        end = min(i + 128, x.shape[0])
        t = nl.load(x[i:end])
        mean = nl.multiply(nl.sum(nl.multiply(t, t), axis=1, keepdims=True), 1.0 / x.shape[1])
        normed = nl.multiply(t, nl.rsqrt(nl.add(mean, eps)))
        nl.store(out[i:end], value=nl.multiply(normed, nl.broadcast_to(scale, normed.shape)))
    return out


@nki.jit
def rope(x, cos, sin, out, head):
    """Rotary embedding over every `head`-wide slice of x [T, n*head]; cos and sin are [T, head/2]."""
    half = head // 2
    for i in range(0, x.shape[0], 128):
        end = min(i + 128, x.shape[0])
        c, s = nl.load(cos[i:end]), nl.load(sin[i:end])
        for h in range(0, x.shape[1], head):
            a, b = nl.load(x[i:end, h:h + half]), nl.load(x[i:end, h + half:h + head])
            nl.store(out[i:end, h:h + half], value=nl.subtract(nl.multiply(a, c), nl.multiply(b, s)))
            nl.store(out[i:end, h + half:h + head], value=nl.add(nl.multiply(b, c), nl.multiply(a, s)))
    return out


@nki.jit
def attention(q, k, v, mask, out, head, kv_heads):
    """Causal attention for every head. q is [T, H*head]; k, v are [N, kv_heads*head]; mask is [T, N].

    Query heads share key/value heads in groups. Each key/value head is loaded once per group.
    shortcut: T, N and head must be at most 128; tile over keys (online softmax) to go past that.
    """
    group = (q.shape[1] // head) // kv_heads
    m = nl.load(mask)
    for g in range(kv_heads):
        kt = nl.copy(nl.transpose(nl.load(k[:, g * head:(g + 1) * head])))
        vg = nl.load(v[:, g * head:(g + 1) * head])
        for n in range(g * group, (g + 1) * group):
            qt = nl.copy(nl.transpose(nl.load(q[:, n * head:(n + 1) * head])))
            scores = nl.add(nl.multiply(nl.matmul(qt, kt, transpose_x=True), head ** -0.5), m)
            e = nl.exp(nl.subtract(scores, nl.max(scores, axis=1, keepdims=True)))
            probs = nl.multiply(e, nl.reciprocal(nl.sum(e, axis=1, keepdims=True)))
            pt = nl.copy(nl.transpose(nl.copy(probs)))  # transpose also needs an SBUF input
            nl.store(out[:, n * head:(n + 1) * head], value=nl.matmul(pt, vg, transpose_x=True))
    return out


@nki.jit
def silu_gate(gate, up, out):
    """out = silu(gate) * up, the gated MLP used by Llama."""
    for i in range(0, gate.shape[0], 128):
        end = min(i + 128, gate.shape[0])
        g = nl.load(gate[i:end])
        nl.store(out[i:end], value=nl.multiply(nl.multiply(g, nl.sigmoid(g)), nl.load(up[i:end])))
    return out


@nki.jit
def add(a, b, out):
    """out = a + b, the residual connection."""
    for i in range(0, a.shape[0], 128):
        end = min(i + 128, a.shape[0])
        nl.store(out[i:end], value=nl.add(nl.load(a[i:end]), nl.load(b[i:end])))
    return out


@nki.jit
def embed(table, ids, out):
    """out[r] = table[ids[r]]: one DMA per row, with the row index read from ids [T, 1] (int32)."""
    for r in range(ids.shape[0]):
        nl.store(out[r:r + 1], value=nl.load(table[nl.ds(nl.load(ids[r:r + 1]), 1)]))
    return out


@nki.jit
def softmax(x, out):
    """Row-wise softmax; the row maximum is subtracted first so large logits do not overflow."""
    for i in range(0, x.shape[0], 128):
        end = min(i + 128, x.shape[0])
        t = nl.load(x[i:end])
        e = nl.exp(nl.subtract(t, nl.max(t, axis=1, keepdims=True)))
        nl.store(out[i:end], value=nl.multiply(e, nl.reciprocal(nl.sum(e, axis=1, keepdims=True))))
    return out


@nki.jit
def argmax(x, index, out):
    """Index of the first maximum in each row. `index` is the row [1, N] holding 0..N-1 as float32.

    shortcut: float32 holds integers exactly only up to 2**24, so this needs N below 16.7 million.
    """
    for i in range(0, x.shape[0], 128):
        end = min(i + 128, x.shape[0])
        t = nl.load(x[i:end])
        at_max = nl.equal(t, nl.broadcast_to(nl.max(t, axis=1, keepdims=True), t.shape))
        later = nl.full(t.shape, 3.0e38, dtype=nl.float32)
        nl.store(out[i:end], value=nl.min(nl.where(at_max, nl.broadcast_to(nl.load(index), t.shape), later),
                                          axis=1, keepdims=True))
    return out


@nki.jit
def append_rows(old, new, out):
    """out = [old; new], the KV cache growing by the new positions."""
    n = old.shape[0]
    for i in range(0, n, 128):
        end = min(i + 128, n)
        nl.store(out[i:end], value=nl.load(old[i:end]))
    for i in range(0, new.shape[0], 128):
        end = min(i + 128, new.shape[0])
        nl.store(out[n + i:n + end], value=nl.load(new[i:end]))
    return out
