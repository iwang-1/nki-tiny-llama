"""./run.sh test : each kernel against its NumPy reference, over shapes that straddle the 128-row tile."""

import unittest

import numpy as np

import kernels
from model import NKI, NumPy
from validate import rel

ROWS = (1, 2, 127, 128, 129, 300)  # 127/128/129 sit on either side of one tile
TOL = 1e-5
port, ref = NKI(kernels), NumPy()


def rand(rng, *shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def tables(rng, t, head, offset=0):
    f = np.outer(np.arange(offset, offset + t), 10000.0 ** (-np.arange(0, head, 2) / head))
    return np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)


class Kernels(unittest.TestCase):
    def close(self, got, want, tol=TOL):
        self.assertEqual(got.shape, np.asarray(want).shape)
        self.assertLessEqual(rel(got, want), tol)

    def test_matmul(self):
        rng = np.random.default_rng(0)
        for m, k, n in [(1, 1, 1), (127, 128, 129), (129, 127, 513), (3, 300, 1025), (128, 129, 512)]:
            a, b = rand(rng, m, k), rand(rng, k, n)
            self.close(port.matmul(a, b), ref.matmul(a, b))

    def test_add(self):
        rng = np.random.default_rng(1)
        for t in ROWS:
            a, b = rand(rng, t, 40), rand(rng, t, 40)
            self.close(port.add(a, b), a + b)

    def test_embed(self):
        rng = np.random.default_rng(2)
        table = rand(rng, 50, 24)
        for t in (1, 2, 127, 129):
            ids = rng.integers(0, 50, (t, 1)).astype(np.int32)
            self.close(port.embed(table, ids), ref.embed(table, ids), 0)  # a copy must be exact
        ids = np.array([[0], [49], [0]], np.int32)  # first and last row, and a repeat
        self.close(port.embed(table, ids), table[[0, 49, 0]], 0)

    def test_rmsnorm(self):
        rng = np.random.default_rng(3)
        for t in ROWS:
            x, w = rand(rng, t, 96), rand(rng, 96) + 1
            self.close(port.rmsnorm(x, w, 1e-5), ref.rmsnorm(x, w, 1e-5))

    def test_rope(self):
        rng = np.random.default_rng(4)
        for t, head, heads in [(1, 16, 1), (127, 16, 3), (129, 32, 2), (5, 64, 1)]:
            x = rand(rng, t, head * heads)
            cos, sin = tables(rng, t, head, offset=7)
            self.close(port.rope(x, cos, sin, head), ref.rope(x, cos, sin, head))

    def test_attention(self):
        rng = np.random.default_rng(5)
        # (new rows, cached rows, head, query heads, key/value heads)
        for t, past, head, h, kv in [(1, 0, 16, 1, 1), (1, 20, 16, 4, 2), (12, 0, 32, 3, 1),
                                     (127, 0, 8, 2, 2), (1, 127, 16, 6, 2), (64, 64, 16, 4, 1)]:
            n = past + t
            q, k, v = rand(rng, t, h * head), rand(rng, n, kv * head), rand(rng, n, kv * head)
            mask = np.triu(np.full((t, n), -1e9, np.float32), past + 1)
            self.close(port.attention(q, k, v, mask, head, kv), ref.attention(q, k, v, mask, head, kv))

    def test_attention_large_scores(self):
        rng = np.random.default_rng(11)  # scores in the hundreds: exp overflows unless the row max is subtracted
        q, k, v = rand(rng, 6, 16, scale=30), rand(rng, 6, 16, scale=30), rand(rng, 6, 16)
        mask = np.triu(np.full((6, 6), -1e9, np.float32), 1)
        self.close(port.attention(q, k, v, mask, 16, 1), ref.attention(q, k, v, mask, 16, 1))

    def test_attention_ignores_future_keys(self):
        rng = np.random.default_rng(6)
        q, k, v = rand(rng, 8, 16), rand(rng, 8, 16), rand(rng, 8, 16)
        mask = np.triu(np.full((8, 8), -1e9, np.float32), 1)
        base = port.attention(q, k, v, mask, 16, 1)
        k2, v2 = k.copy(), v.copy()
        k2[5:], v2[5:] = rand(rng, 3, 16), rand(rng, 3, 16)  # change keys 5..7: rows 0..4 must not notice
        self.close(port.attention(q, k2, v2, mask, 16, 1)[:5], base[:5], 1e-7)

    def test_silu_gate(self):
        rng = np.random.default_rng(7)
        for t in ROWS:
            g, u = rand(rng, t, 70, scale=3), rand(rng, t, 70)
            self.close(port.silu_gate(g, u), ref.silu_gate(g, u))

    def test_softmax(self):
        rng = np.random.default_rng(8)
        for t in ROWS:
            x = rand(rng, t, 333, scale=4)
            self.close(port.softmax(x), ref.softmax(x))
            self.assertLess(float(np.abs(port.softmax(x).sum(1) - 1).max()), 1e-5)
        big = rand(rng, 3, 50) + 1000  # without the max subtracted, exp overflows
        self.close(port.softmax(big), ref.softmax(big))

    def test_argmax(self):
        rng = np.random.default_rng(9)
        for t in ROWS:
            x = rand(rng, t, 1000)
            self.assertTrue((port.argmax(x) == ref.argmax(x)).all())
        x = np.zeros((2, 10), np.float32)
        x[0, 3] = x[0, 8] = 5  # a tie goes to the first index, like np.argmax
        x[1, 9] = 1
        self.assertEqual(port.argmax(x).ravel().tolist(), [3, 9])

    def test_append_rows(self):
        rng = np.random.default_rng(10)
        for old, new in [(1, 1), (127, 1), (128, 129), (300, 2), (5, 200)]:
            a, b = rand(rng, old, 12), rand(rng, new, 12)
            self.close(port.append(a, b), ref.append(a, b), 0)


if __name__ == "__main__":
    unittest.main()
