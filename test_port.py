"""./run.sh test"""

import types
import unittest

import nki
import nki.language as nl

import kernels
from model import NKI, Config
from validate import validate

SMALL = dict(prompts=1, new_tokens=2)


class Port(unittest.TestCase):
    def test_port_matches_reference(self):
        matched, total, worst = validate(NKI(kernels), Config(), **SMALL)
        self.assertEqual(matched, total)
        self.assertLess(worst, 1e-3)

    def test_cached_port_matches_uncached_reference(self):
        matched, total, worst = validate(NKI(kernels), Config(), prompts=1, new_tokens=4, cached=True)
        self.assertEqual(matched, total)
        self.assertLess(worst, 1e-3)

    def test_a_planted_bug_is_caught(self):
        # Forced failure: an MLP that forgets the SiLU must not pass validation.
        @nki.jit
        def silu_gate(gate, up, out):
            nl.store(out, value=nl.multiply(nl.load(gate), nl.load(up)))
            return out

        broken = types.SimpleNamespace(**{**vars(kernels), "silu_gate": silu_gate})
        self.assertGreater(validate(NKI(broken), Config(), **SMALL)[2], 1e-2)


if __name__ == "__main__":
    unittest.main()
