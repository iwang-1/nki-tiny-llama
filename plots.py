"""The two README figures. Writes docs/attention.svg and docs/work.svg.

attention.svg takes real queries and keys from layer 0 of the decoder and runs the reference and the
NKI causal_attention kernel on them. Passing one-hot values makes the kernel return its probabilities.
work.svg is drawn from evidence/work.json. SVG by hand, so no plotting dependency.
"""

import json
from pathlib import Path

import numpy as np

import kernels
from model import NKI, Config, NumPy, forward, random_weights

TOKENS, SEED = 48, 0
INK, MUTED, SURFACE, GRID = "#191919", "#666666", "#ffffff", "#e6e6e6"
MODES = [("off", "No cache", "#257de0"), ("copy", "Copy prefix", "#f47230"), ("fixed", "Fixed capacity", "#00b894")]


def svg(width, height, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'font-family="system-ui,-apple-system,Segoe UI,sans-serif" font-size="12" role="img" aria-label="{title}">\n'
            f'<title>{title}</title>\n<rect width="{width}" height="{height}" rx="8" fill="{SURFACE}"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def text(x, y, s, fill=INK, anchor="start", extra=""):
    return f'<text x="{x}" y="{y}" fill="{fill}" text-anchor="{anchor}"{extra}>{s}</text>'


def blue(t):
    """Sequential ramp, white to dark blue, for t in [0, 1]."""
    stops = np.array([[255, 255, 255], [37, 125, 224], [13, 54, 107]])
    rgb = [np.interp(t, [0, 0.5, 1], stops[:, c]) for c in range(3)]
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in rgb)


class Capture(NumPy):
    """The reference, keeping the first layer's attention inputs."""

    first = None

    def causal_attention(self, q, k, v, head, kv_heads):
        if self.first is None:
            self.first = q, k
        return super().causal_attention(q, k, v, head, kv_heads)


def probabilities():
    cfg, ref = Config(), Capture()
    tokens = np.random.default_rng(SEED).integers(0, cfg.vocab, TOKENS)
    forward(ref, cfg, random_weights(cfg, SEED), tokens)
    head = cfg.hidden // cfg.heads
    q, k = (a.astype(np.float32) for a in ref.first)
    onehot = np.eye(head, dtype=np.float32)[:TOKENS]  # out = probs @ onehot
    want = NumPy().causal_attention(q, k, onehot, head, cfg.kv_heads)[:, :TOKENS]
    got = NKI(kernels).causal_attention(q, k, onehot, head, cfg.kv_heads)[:, :TOKENS]
    return want, got


def attention_figure():
    want, got = probabilities()
    diff = np.abs(want - got)
    assert diff.max() < 1e-5, diff.max()
    cell, gap, top = 5, 36, 64
    side = cell * TOKENS
    width, height = 3 * side + 4 * gap, side + top + 82
    body = [text(gap, 24, f"Attention probabilities, layer 0, head 0, {TOKENS} tokens", extra=' font-size="15" font-weight="600"')]
    panels = [("NumPy reference", np.sqrt(want), "sqrt scale, 0 to 1"),
              ("NKI kernel (simulator)", np.sqrt(got), "sqrt scale, 0 to 1"),
              ("Absolute difference", diff / diff.max(), f"linear scale, 0 to {diff.max():.1e}")]
    for n, (name, values, scale) in enumerate(panels):
        x0 = gap + n * (side + gap)
        body.append(text(x0, top - 10, name))
        body.append(f'<rect x="{x0}" y="{top}" width="{side}" height="{side}" fill="none" stroke="{GRID}"/>')
        for r, c in zip(*np.nonzero(values)):
            body.append(f'<rect x="{x0 + c * cell}" y="{top + r * cell}" width="{cell}" height="{cell}" fill="{blue(values[r, c])}"/>')
        body.append(text(x0, top + side + 18, scale, MUTED))
    for y, line in ((height - 30, "Rows are query positions, columns are key positions. The empty upper triangle is the causal mask."),
                    (height - 12, "Weights are random, so the pattern carries no meaning.")):
        body.append(text(gap, y, line, MUTED))
    return svg(width, height, "Reference and NKI attention probabilities with their difference", body)


def work_figure(data):
    panels = [("Matmul GFLOPs", lambda t: 2 * t["macs"] / 1e9, "{:.3f}"),
              ("HBM to SBUF, MB", lambda t: t["load_bytes"] / 1e6, "{:.0f}"),
              ("SBUF to HBM, MB", lambda t: t["store_bytes"] / 1e6, "{:.1f}")]
    s = data["settings"]
    width, plot, left, bar, height = 860, 190, 118, 14, 236
    body = [text(16, 24, f"Work to generate {s['new_tokens']} tokens after a {s['prompt_len']}-token prompt "
                 "(counted in the simulator, not timed)", extra=' font-size="15" font-weight="600"')]
    for i, (_, name, color) in enumerate(MODES):
        body.append(f'<rect x="{16 + i * 130}" y="38" width="10" height="10" rx="2" fill="{color}"/>')
        body.append(text(31 + i * 130, 47, name, MUTED))
    for p, (title, value, fmt) in enumerate(panels):
        x0 = left + p * 250
        body.append(text(x0, 74, title, extra=' font-weight="600"'))
        rows = [[value({k: sum(op.get(k, 0) for op in run[mode].values()) for k in ("macs", "load_bytes", "store_bytes")})
                 for mode, _, _ in MODES] for run in data["runs"].values()]
        scale = plot / max(map(max, rows))  # one zero-based scale per panel
        for g, values in enumerate(rows):
            for m, (v, (_, _, color)) in enumerate(zip(values, MODES)):
                y = 86 + g * 68 + m * (bar + 2)
                body.append(f'<rect x="{x0}" y="{y}" width="{max(v * scale, 1):.1f}" height="{bar}" rx="2" fill="{color}"/>')
                body.append(text(f"{x0 + max(v * scale, 1) + 5:.1f}", y + 11, fmt.format(v), MUTED))
        body.append(f'<line x1="{x0}" y1="82" x2="{x0}" y2="{height - 20}" stroke="{MUTED}"/>')
    for g, label in enumerate(data["runs"]):
        body.append(text(16, 86 + g * 68 + 27, label.split(",")[0]))
    return svg(width, height, "Counted matmul work and memory traffic with and without the KV cache", body)


if __name__ == "__main__":
    Path("docs").mkdir(exist_ok=True)
    Path("docs/attention.svg").write_text(attention_figure())
    Path("docs/work.svg").write_text(work_figure(json.loads(Path("evidence/work.json").read_text())))
