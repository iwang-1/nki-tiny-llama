"""Plant one bug at a time in kernels.py or model.py and check that the test suite fails.

Writes evidence/mutants.json and evidence/mutants.md. Works on a copy in /tmp, so kernels.py is never changed.
A mutant that survives is a gap in the tests, and is reported as one.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

FILES = ["kernels.py", "model.py", "validate.py", "test_kernels.py", "test_port.py"]
TESTS = [sys.executable, "-m", "unittest", "test_kernels", "test_port"]

# (kernel, what the bug is, text in that kernel, replacement); "model.f" means function f in model.py
MUTANTS = [
    ("matmul", "accumulate with subtract", "acc[:, :] = nl.add(acc,", "acc[:, :] = nl.subtract(acc,"),
    ("matmul", "last row tile always 128 rows", "rows = min(128, m - i)", "rows = 128"),
    ("matmul", "last depth tile always 128", "depth = min(128, k - j)", "depth = 128"),
    ("rmsnorm", "mean divides by D-1", "1.0 / x.shape[1]", "1.0 / (x.shape[1] - 1)"),
    ("rmsnorm", "weight not applied", "nl.multiply(normed, nl.broadcast_to(scale, normed.shape))", "normed"),
    ("rmsnorm", "row tile leaves a gap", "end = min(i + 128, x.shape[0])", "end = min(i + 127, x.shape[0])"),
    ("rope", "rotation sign flipped", "nl.subtract(nl.multiply(a, c), nl.multiply(b, s))", "nl.add(nl.multiply(a, c), nl.multiply(b, s))"),
    ("rope", "row tile leaves a gap", "end = min(i + 128, x.shape[0])", "end = min(i + 127, x.shape[0])"),
    ("rope", "second head reuses first head's columns", "a, b = nl.load(x[i:end, h:h + half])", "a, b = nl.load(x[i:end, 0:half])"),
    ("attention", "no 1/sqrt(d) scale", "head ** -0.5", "1.0"),
    ("attention", "causal mask dropped", "head ** -0.5), m)", "head ** -0.5), nl.multiply(m, 0.0))"),
    ("attention", "every query head uses key/value head 0", "nl.load(k[:, g * head:(g + 1) * head])", "nl.load(k[:, 0:head])"),
    ("attention", "wrong group size", "group = (q.shape[1] // head) // kv_heads", "group = 1"),
    ("attention", "row max not subtracted", "nl.subtract(scores, nl.max(scores, axis=1, keepdims=True))", "scores"),
    ("causal_attention", "skip the last key tile", "range(0, visible, 128)", "range(0, max(1, visible - 128), 128)"),
    ("causal_attention", "ignore the cache offset in the mask", "offset=past + i - j", "offset=i - j"),
    ("causal_attention", "mask accepts one future key", "offset=past + i - j", "offset=past + i - j + 1"),
    ("causal_attention", "finite mask outranks valid keys", 'on_false_value=float("-inf")', 'on_false_value=-3.0e38'),
    ("causal_attention", "reuse the first value head", "nl.load(v[j:stop, g * head:(g + 1) * head])", "nl.load(v[j:stop, :head])"),
    ("causal_attention", "use only the current tile maximum", "nl.maximum(old, nl.max(scores, axis=1, keepdims=True))",
     "nl.max(scores, axis=1, keepdims=True)"),
    ("causal_attention", "skip denominator rescaling", "nl.multiply(totals[:, h:h + 1], gain)", "totals[:, h:h + 1]"),
    ("causal_attention", "skip numerator rescaling", "nl.multiply(weighted[:, h * head:(h + 1) * head], gain)",
     "weighted[:, h * head:(h + 1) * head]"),
    ("causal_attention", "drop normalization", "norm = nl.reciprocal(totals[:, h:h + 1])", "norm = 1.0"),
    ("silu_gate", "sigmoid dropped", "nl.multiply(g, nl.sigmoid(g))", "g"),
    ("silu_gate", "row tile leaves a gap", "end = min(i + 128, gate.shape[0])", "end = min(i + 127, gate.shape[0])"),
    ("add", "subtract instead of add", "nl.add(nl.load(a[i:end]), nl.load(b[i:end]))", "nl.subtract(nl.load(a[i:end]), nl.load(b[i:end]))"),
    ("add", "row tile leaves a gap", "end = min(i + 128, a.shape[0])", "end = min(i + 127, a.shape[0])"),
    ("embed", "always row 0", "nl.ds(nl.load(ids[r:r + 1]), 1)", "nl.ds(0, 1)"),
    ("softmax", "row sum not divided out", "nl.multiply(e, nl.reciprocal(nl.sum(e, axis=1, keepdims=True)))", "e"),
    ("softmax", "row max not subtracted", "nl.exp(nl.subtract(t, nl.max(t, axis=1, keepdims=True)))", "nl.exp(t)"),
    ("softmax", "row tile leaves a gap", "end = min(i + 128, x.shape[0])", "end = min(i + 127, x.shape[0])"),
    ("argmax", "index of the minimum", "at_max = nl.equal(t, nl.broadcast_to(nl.max(", "at_max = nl.equal(t, nl.broadcast_to(nl.min("),
    ("argmax", "ties go to the last index", "nl.store(out[i:end], value=nl.min(nl.where(", "nl.store(out[i:end], value=nl.max(nl.where("),
    ("append_rows", "new rows overwrite the start", "out[n + i:n + end]", "out[i:end]"),
    ("model.round_bf16", "rounds to float16 instead of bfloat16", ".astype(bfloat16).astype(np.float32)", ".astype(np.float16).astype(np.float32)"),
    ("model._run", "bfloat16 applied to every op except the named ones", "if name in self.bf16:", "if name not in self.bf16:"),
]


def mutated(source, kernel, old, new):
    start = source.index(f"def {kernel}(")
    end = source.find("@nki.jit", start)
    block = source[start:end if end != -1 else len(source)]
    assert block.count(old) == 1, (kernel, old, block.count(old))
    return source[:start] + block.replace(old, new) + (source[end:] if end != -1 else "")


def run(workdir):
    p = subprocess.run(TESTS, cwd=workdir, capture_output=True, text=True, timeout=600,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    failed = sorted(set(re.findall(r"^(?:FAIL|ERROR): (\w+) \((\S+)\)", p.stderr, re.M)))
    if p.returncode and not failed:
        raise RuntimeError(f"test process failed without a test verdict: {p.stderr[-1000:]}")
    return p.returncode, [c.removeprefix("test_kernels.").removeprefix("test_port.") for _, c in failed]


if __name__ == "__main__":
    work = tempfile.mkdtemp()
    for f in FILES:
        shutil.copy(f, work)
    sources = {f: open(f).read() for f in ("kernels.py", "model.py")}
    code, _ = run(work)
    assert code == 0, "the unmutated kernels must pass the tests first"
    rows = []
    for kernel, what, old, new in MUTANTS:
        file, _, func = kernel.rpartition(".")
        file = file + ".py" if file else "kernels.py"
        open(f"{work}/{file}", "w").write(mutated(sources[file], func, old, new))
        code, failed = run(work)
        open(f"{work}/{file}", "w").write(sources[file])
        rows.append(dict(kernel=kernel, bug=what, caught=code != 0, failing_tests=failed))
        print(("caught  " if code else "SURVIVED"), kernel, what, flush=True)
    caught = sum(r["caught"] for r in rows)
    json.dump(dict(total=len(rows), caught=caught, mutants=rows), open("evidence/mutants.json", "w"), indent=1)
    md = ["# Mutation check", "",
          "Generated by `./run.sh mutate` (`mutate.py`). One bug at a time is planted in `kernels.py` or `model.py` (on a copy) and "
          "`test_kernels` and `test_port` are run. A mutant counts as caught when at least one test fails.", "",
          f"**{caught} of {len(rows)} planted bugs caught.**", "",
          "| Kernel | Planted bug | Caught | Failing tests |", "|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['kernel']} | {r['bug']} | {'yes' if r['caught'] else '**no**'} | {', '.join(r['failing_tests']) or '-'} |")
    open("evidence/mutants.md", "w").write("\n".join(md) + "\n")
