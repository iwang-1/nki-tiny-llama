"""Does the NKI port produce the same model? Compares logits and greedy tokens with the reference."""

import numpy as np

import kernels
from model import NKI, Config, NumPy, forward, random_weights


def validate(port, cfg, seed=0, prompts=3, new_tokens=8):
    """Return (tokens matched, tokens total, worst absolute logit difference)."""
    weights, ref = random_weights(cfg, seed), NumPy()
    rng = np.random.default_rng(seed + 1)
    matched, total, worst = 0, 0, 0.0
    for _ in range(prompts):
        tokens = list(rng.integers(0, cfg.vocab, 12))
        for _ in range(new_tokens):
            want, got = forward(ref, cfg, weights, tokens), forward(port, cfg, weights, tokens)
            worst = max(worst, float(np.abs(want - got).max()))  # NaN is handled below
            if np.isnan(got).any():
                worst = float("inf")
            matched += int(want[-1].argmax() == got[-1].argmax())
            total += 1
            tokens.append(int(want[-1].argmax()))  # follow the reference, so one miss is counted once
    return matched, total, worst


if __name__ == "__main__":
    port = NKI(kernels)
    print("| Config | Greedy tokens matched | Worst logit difference |\n|---|---|---|")
    for label, cfg in [("192 wide, 2 layers", Config()),
                       ("576 wide, 9/3 heads, 2 layers", Config(hidden=576, mlp=1536, heads=9, kv_heads=3))]:
        matched, total, worst = validate(port, cfg)
        print(f"| {label} | {matched}/{total} | {worst:.2e} |", flush=True)
