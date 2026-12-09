"""Does the NKI port produce the same model? Compares logits and greedy tokens with the reference."""

import numpy as np

import kernels
from model import NKI, Config, NumPy, forward, random_weights


class Counting(NumPy):
    """The reference, also counting the multiply-adds spent in matmuls and attention."""

    macs = 0

    def matmul(self, a, b):
        self.macs += a.shape[0] * a.shape[1] * b.shape[1]
        return super().matmul(a, b)

    def attention(self, q, k, v, mask):
        self.macs += 2 * q.shape[0] * k.shape[0] * q.shape[1]
        return super().attention(q, k, v, mask)


def work(cfg, prompt=12, new_tokens=32):
    """Multiply-adds to generate new_tokens, without and with the KV cache."""
    weights, totals = random_weights(cfg), []
    for cache in (None, []):
        ops, tokens = Counting(), [1] * prompt
        for step in range(new_tokens):
            forward(ops, cfg, weights, tokens[-1:] if cache is not None and step else tokens, cache)
            tokens.append(1)
        totals.append(ops.macs)
    return totals


def validate(port, cfg, seed=0, prompts=3, new_tokens=8, cached=False):
    """Return (tokens matched, tokens total, worst absolute logit difference)."""
    weights, ref = random_weights(cfg, seed), NumPy()
    rng = np.random.default_rng(seed + 1)
    matched, total, worst = 0, 0, 0.0
    for _ in range(prompts):
        tokens = list(rng.integers(0, cfg.vocab, 12))
        cache = [] if cached else None
        for step in range(new_tokens):
            # The reference never caches, so a cache bug cannot appear on both sides.
            want = forward(ref, cfg, weights, tokens)
            got = forward(port, cfg, weights, tokens[-1:] if cached and step else tokens, cache)
            worst = max(worst, float(np.abs(want[-len(got):] - got).max()))  # NaN is handled below
            if np.isnan(got).any():
                worst = float("inf")
            matched += int(want[-1].argmax() == got[-1].argmax())
            total += 1
            tokens.append(int(want[-1].argmax()))  # follow the reference, so one miss is counted once
    return matched, total, worst


if __name__ == "__main__":
    port = NKI(kernels)
    print("| Config | KV cache | Greedy tokens matched | Worst logit difference |\n|---|---|---|---|")
    configs = [("192 wide, 2 layers", Config()),
               ("576 wide, 9/3 heads, 2 layers", Config(hidden=576, mlp=1536, heads=9, kv_heads=3))]
    for label, cfg in configs:
        for cached in (False, True):
            matched, total, worst = validate(port, cfg, cached=cached)
            print(f"| {label} | {'yes' if cached else 'no'} | {matched}/{total} | {worst:.2e} |", flush=True)
    print("\n| Config | Multiply-adds without cache | With cache | Ratio |\n|---|---|---|---|")
    for label, cfg in configs:
        plain, cached = work(cfg)
        print(f"| {label} | {plain:,} | {cached:,} | {plain / cached:.1f}x |")
