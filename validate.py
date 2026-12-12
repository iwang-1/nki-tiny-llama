"""Does the NKI port produce the same model? Compares logits, probabilities and greedy tokens with the reference."""

import numpy as np

import kernels
from model import NKI, Config, KVCache, NumPy, forward, greedy, random_weights

CONFIGS = [("192 wide, 2 layers, 3/1 heads", Config()),
           ("576 wide, 2 layers, 9/3 heads", Config(hidden=576, mlp=1536, heads=9, kv_heads=3))]


def rel(got, want):
    """Largest error as a fraction of the largest magnitude in the reference. NaN counts as infinite."""
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    if np.isnan(got).any():
        return float("inf")
    return float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-30))


def validate(port, cfg, seed=0, prompts=3, new_tokens=8, prompt_len=12, cached=False):
    """Generate with both sides, always following the reference's token so one miss is counted once.

    Returns tokens matched, tokens total, rows (positions) whose top logit agrees, rows total,
    and the worst absolute and relative error of logits and of next-token probabilities.
    """
    weights, ref = random_weights(cfg, seed), NumPy()
    rng = np.random.default_rng(seed + 1)
    r = dict(matched=0, total=0, rows_ok=0, rows=0, logit_abs=0.0, logit_rel=0.0, prob_abs=0.0, prob_rel=0.0)
    for _ in range(prompts):
        tokens = list(rng.integers(0, cfg.vocab, prompt_len))
        cache = KVCache(cfg, prompt_len + new_tokens) if cached else None
        for step in range(new_tokens):
            # The reference never caches, so a cache bug cannot appear on both sides.
            want = forward(ref, cfg, weights, tokens)
            got = forward(port, cfg, weights, tokens[-1:] if cached and step else tokens, cache)
            w = want[-len(got):]
            r["logit_abs"] = max(r["logit_abs"], float(np.abs(w - got).max()) if not np.isnan(got).any() else float("inf"))
            r["logit_rel"] = max(r["logit_rel"], rel(got, w))
            r["rows_ok"] += int((w.argmax(1) == got.argmax(1)).sum())
            r["rows"] += len(got)
            wp, wt = greedy(ref, want)
            gp, gt = greedy(port, got)
            r["prob_abs"] = max(r["prob_abs"], float(np.abs(wp - gp).max()) if not np.isnan(gp).any() else float("inf"))
            r["prob_rel"] = max(r["prob_rel"], rel(gp, wp))
            r["matched"] += int(wt == gt)
            r["total"] += 1
            tokens.append(wt)
    return r


if __name__ == "__main__":
    port = NKI(kernels)
    print("| Config | KV cache | Greedy tokens matched | Top-1 rows matched | Worst logit abs error |\n|---|---|---|---|---|")
    for label, cfg in CONFIGS:
        for cached in (False, True):
            r = validate(port, cfg, cached=cached)
            print(f"| {label} | {'yes' if cached else 'no'} | {r['matched']}/{r['total']} | "
                  f"{r['rows_ok']}/{r['rows']} | {r['logit_abs']:.2e} |", flush=True)
