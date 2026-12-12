"""./run.sh test : the whole model, end to end. Single kernels are in test_kernels.py."""

import types
import unittest

import nki
import nki.language as nl
import numpy as np

import kernels
from model import NKI, Config, KVCache, NumPy, forward, random_weights
from validate import validate

SMALL = dict(prompts=1, new_tokens=2)


class Port(unittest.TestCase):
    def test_port_matches_reference(self):
        r = validate(NKI(kernels), Config(), **SMALL)
        self.assertEqual(r["matched"], r["total"])
        self.assertLess(r["logit_abs"], 1e-3)
        self.assertLess(r["prob_abs"], 1e-5)

    def test_cached_port_matches_uncached_reference(self):
        r = validate(NKI(kernels), Config(), prompts=1, new_tokens=4, cached=True)
        self.assertEqual(r["matched"], r["total"])
        self.assertLess(r["logit_abs"], 1e-3)

    def test_grouped_query_heads(self):
        cfg = Config(hidden=192, mlp=256, heads=6, kv_heads=2, vocab=300)
        r = validate(NKI(kernels), cfg, prompts=1, new_tokens=2, cached=True)
        self.assertEqual(r["matched"], r["total"])
        self.assertLess(r["logit_abs"], 1e-3)

    def test_a_planted_bug_is_caught(self):
        # Forced failure: an MLP that forgets the SiLU must not pass validation.
        @nki.jit
        def silu_gate(gate, up, out):
            nl.store(out, value=nl.multiply(nl.load(gate), nl.load(up)))
            return out

        broken = types.SimpleNamespace(**{**vars(kernels), "silu_gate": silu_gate})
        self.assertGreater(validate(NKI(broken), Config(), **SMALL)["logit_abs"], 1e-2)


class PrefixCache(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(hidden=64, mlp=96, heads=4, kv_heads=2, vocab=97)
        self.weights = random_weights(self.cfg, 42)
        self.tokens = np.random.default_rng(43).integers(0, self.cfg.vocab, 260)

    def run_tokens(self, tokens, cache=None, ops=None):
        return forward(ops or NKI(kernels), self.cfg, self.weights, tokens, cache)

    def test_chunked_prefill_and_decode(self):
        # Compare every logit of every chunk, including the first call after
        # each tile boundary. The oracle recomputes the full sequence once.
        want = self.run_tokens(self.tokens, ops=NumPy())
        cache = KVCache(self.cfg, len(self.tokens))
        keys, values = cache.keys, cache.values
        for stop in (127, 128, 129, 258, 260):
            start = cache.length
            with self.subTest(start=start, stop=stop):
                got = self.run_tokens(self.tokens[start:stop], cache)
                self.assertIs(keys, cache.keys)
                self.assertIs(values, cache.values)
                self.assertEqual(cache.length, stop)
                np.testing.assert_allclose(got, want[start:stop], atol=2e-5, rtol=2e-5)
        # The old list path is still a useful baseline for traffic comparisons.
        legacy = []
        self.run_tokens(self.tokens[:129], legacy)
        old = self.run_tokens(self.tokens[129:], legacy)
        np.testing.assert_allclose(old, want[129:], atol=2e-5, rtol=2e-5)
        for i, (k, v) in enumerate(legacy):
            np.testing.assert_allclose(k, keys[i], atol=2e-5)
            np.testing.assert_allclose(v, values[i], atol=2e-5)

    def test_branch_reuses_only_the_valid_prefix(self):
        for ops in (NKI(kernels), NumPy()):
            with self.subTest(ops=type(ops).__name__):
                cache = KVCache(self.cfg, 150)
                self.run_tokens(self.tokens[:150], cache, ops)
                cache.truncate(127)
                got = self.run_tokens(self.tokens[200:209], cache, ops)
                branch = np.concatenate([self.tokens[:127], self.tokens[200:209]])
                want = self.run_tokens(branch, ops=NumPy())
                np.testing.assert_allclose(got, want[-9:], atol=2e-5)
                cache.truncate()
                self.assertEqual(cache.length, 0)

    def test_capacity_and_configuration(self):
        cache = KVCache(self.cfg, 2)
        self.run_tokens([0, 1], cache)
        before = cache.keys.copy(), cache.values.copy()
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.run_tokens([2], cache)
        with self.assertRaisesRegex(ValueError, "configuration"):
            forward(NKI(kernels), Config(), {}, [0], cache)
        for invalid in (-1, 3, 0.5):
            with self.assertRaises(ValueError):
                cache.truncate(invalid)
        self.assertEqual(cache.length, 2)
        np.testing.assert_array_equal(cache.keys, before[0])
        np.testing.assert_array_equal(cache.values, before[1])

    def test_failed_step_does_not_advance_the_cache(self):
        cache = KVCache(self.cfg, 10)
        self.run_tokens([0, 1], cache)
        broken = {k: v for k, v in self.weights.items() if k != "lm_head.weight"}
        with self.assertRaises(KeyError):
            forward(NKI(kernels), self.cfg, broken, [2, 3, 4], cache)
        self.assertEqual(cache.length, 2)
        got = self.run_tokens([7], cache)
        np.testing.assert_allclose(got, self.run_tokens([0, 1, 7], ops=NumPy())[-1:], atol=2e-5)


if __name__ == "__main__":
    unittest.main()
