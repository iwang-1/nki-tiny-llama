"""NKI kernels for a Llama-style decoder. Rows sit on partitions, so each tile has at most 128."""

import nki
import nki.isa as nisa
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
    Single-tile baseline for arbitrary additive masks. The decoder uses causal_attention instead.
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
def causal_attention(q, k, v, out, head, kv_heads):
    """Stream key/value tiles through each group of query heads.

    Query row 0 is at position len(k) - len(q). For each row and head keep a
    running score maximum, sum of exponentials and weighted value sum. Both sums
    use the same origin (the running maximum) and change scale together.
    """
    group = (q.shape[1] // head) // kv_heads
    past = k.shape[0] - q.shape[0]
    for i in range(0, q.shape[0], 128):
        end = min(i + 128, q.shape[0])
        rows = end - i
        visible = past + end
        for g in range(kv_heads):
            # Pack heads side by side in SBUF. A key and value tile is loaded
            # just once for the whole group, including in single-token decode.
            qt = nl.ndarray((head, group * rows), dtype=nl.float32, buffer=nl.sbuf)
            for h in range(group):
                col = (g * group + h) * head
                qt[:, h * rows:(h + 1) * rows] = nl.copy(nl.transpose(nl.load(q[i:end, col:col + head])))
            maxima = nl.full((rows, group), float("-inf"), dtype=nl.float32)
            totals = nl.zeros((rows, group), dtype=nl.float32)
            weighted = nl.zeros((rows, group * head), dtype=nl.float32)

            for j in range(0, visible, 128):
                stop = min(j + 128, visible)
                kt = nl.copy(nl.transpose(nl.load(k[j:stop, g * head:(g + 1) * head])))
                vt = nl.load(v[j:stop, g * head:(g + 1) * head])
                for h in range(group):
                    dot = nl.matmul(qt[:, h * rows:(h + 1) * rows], kt, transpose_x=True)
                    # affine_select requires SBUF, whereas the matmul lives in PSUM.
                    scores = nl.copy(nl.multiply(dot, head ** -0.5))
                    if stop > past + i + 1:
                        # Row p can see column c iff past + i + p >= j + c.
                        masked = nl.ndarray((rows, stop - j), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.affine_select(dst=masked, pattern=[[-1, stop - j]], channel_multiplier=1,
                                           offset=past + i - j, on_true_tile=scores,
                                           on_false_value=float("-inf"), cmp_op=nl.greater_equal)
                        scores = masked
                    old = maxima[:, h:h + 1]
                    peak = nl.maximum(old, nl.max(scores, axis=1, keepdims=True))
                    gain = nl.exp(nl.subtract(old, peak))
                    mass = nl.exp(nl.subtract(scores, peak))
                    totals[:, h:h + 1] = nl.add(nl.multiply(totals[:, h:h + 1], gain),
                                                 nl.sum(mass, axis=1, keepdims=True))
                    mt = nl.copy(nl.transpose(nl.copy(mass)))
                    acc = nl.multiply(weighted[:, h * head:(h + 1) * head], gain)
                    weighted[:, h * head:(h + 1) * head] = nl.add(acc, nl.matmul(mt, vt, transpose_x=True))
                    maxima[:, h:h + 1] = peak

            for h in range(group):
                col = (g * group + h) * head
                norm = nl.reciprocal(totals[:, h:h + 1])
                nl.store(out[i:end, col:col + head], value=nl.multiply(weighted[:, h * head:(h + 1) * head], norm))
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
