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
def rope(x, cos, sin, out):
    """Rotary position embedding for one head: x is [T, D], cos and sin are [T, D/2]."""
    half = x.shape[1] // 2
    a, b = nl.load(x[:, :half]), nl.load(x[:, half:])
    c, s = nl.load(cos), nl.load(sin)
    nl.store(out[:, :half], value=nl.subtract(nl.multiply(a, c), nl.multiply(b, s)))
    nl.store(out[:, half:], value=nl.add(nl.multiply(b, c), nl.multiply(a, s)))
    return out


@nki.jit
def attention(q, k, v, mask, out):
    """Causal attention for one head. q is [T, D]; k, v are [N, D]; mask is [T, N]; T, N, D <= 128."""
    qt = nl.copy(nl.transpose(nl.load(q)))
    kt = nl.copy(nl.transpose(nl.load(k)))
    scores = nl.multiply(nl.matmul(qt, kt, transpose_x=True), q.shape[1] ** -0.5)
    scores = nl.add(scores, nl.load(mask))
    e = nl.exp(nl.subtract(scores, nl.max(scores, axis=1, keepdims=True)))
    probs = nl.multiply(e, nl.reciprocal(nl.sum(e, axis=1, keepdims=True)))
    pt = nl.copy(nl.transpose(nl.copy(probs)))  # transpose also needs an SBUF input
    nl.store(out, value=nl.matmul(pt, nl.load(v), transpose_x=True))
    return out


@nki.jit
def silu_gate(gate, up, out):
    """out = silu(gate) * up, the gated MLP used by Llama."""
    for i in range(0, gate.shape[0], 128):
        end = min(i + 128, gate.shape[0])
        g = nl.load(gate[i:end])
        nl.store(out[i:end], value=nl.multiply(nl.multiply(g, nl.sigmoid(g)), nl.load(up[i:end])))
    return out
