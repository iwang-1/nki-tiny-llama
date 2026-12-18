"""The README must match the committed evidence: headline numbers, work chart, test count and links."""

import json
import re
import unittest
from pathlib import Path

from plots import work_figure

README = Path("README.md").read_text()


def load(name):
    return json.loads(Path(f"evidence/{name}.json").read_text())


def total(run, mode, key):
    return sum(op.get(key, 0) for op in run[mode].values())


class Readme(unittest.TestCase):
    def says(self, *phrases):
        flat = " ".join(README.split())
        for p in phrases:
            self.assertIn(p, flat)

    def test_correctness_numbers(self):
        e = load("errors")["end_to_end"]
        t = {k: sum(r[k] for r in e) for k in ("matched", "total", "rows_ok", "rows")}
        self.says(f"{t['matched']:,} of {t['total']:,} greedy tokens",
                  f"{t['rows_ok']:,} of {t['rows']:,} positions",
                  f"{max(r['logit_abs'] for r in e):.1e}")

    def test_hf_numbers(self):
        rows = load("hf")["rows"]
        self.says(f"{len(rows)} of {len(rows)} config and prompt cases",
                  f"{max(r['nki']['max_abs'] for r in rows):.1e}",
                  f"{sum(r['greedy_match'] for r in rows)} of {sum(load('hf')['new_tokens'] for _ in rows)} greedy tokens")

    def test_precision_numbers(self):
        low = [r for r in load("precision")["rows"] if r["mode"] != "float32"]
        self.says(f"{max(r['logit_abs'] for r in low):.1e} absolute", f"{max(r['logit_rel'] for r in low):.1e} relative",
                  f"{sum(r['matched'] for r in low)} of {sum(r['total'] for r in low)} greedy tokens",
                  f"{sum(r['rows_ok'] for r in low):,} of {sum(r['rows'] for r in low):,} top-1 positions")

    def test_long_context_numbers(self):
        d = load("context")
        dec, att = d["decoder"], d["attention"]
        self.says(f"{sum(r['rows_matched'] for r in dec):,} of {sum(r['queries'] for r in dec):,} positions")
        long = next(r for r in att if r["queries"] == 2048)
        self.says(f"{1 - long['visited_scores'] / long['dense_scores']:.1%}", f"{att[-1]['max_abs']:.1e}")

    def test_work_numbers(self):
        runs = list(load("work")["runs"].values())
        for key in ("macs", "store_bytes", "load_bytes"):
            self.says(" and ".join(f"{total(r, 'off', key) / total(r, 'fixed', key):.1f}x" for r in runs))
        self.says(" and ".join(f"{1 - total(r, 'fixed', 'store_bytes') / total(r, 'copy', 'store_bytes'):.0%}" for r in runs))
        for r, width in zip(runs, (192, 576)):
            for mode, name in (("off", "Off"), ("copy", "Copy prefix"), ("fixed", "Fixed capacity")):
                self.says(f"| {width} | {name} | {2 * total(r, mode, 'macs') / 1e9:.3f} | "
                          f"{total(r, mode, 'load_bytes') / 1e6:.2f} | {total(r, mode, 'store_bytes') / 1e6:.2f} |")

    def test_suite_numbers(self):
        m = load("mutants")
        tests = sum(len(re.findall(r"^    def test_", Path(f).read_text(), re.M))
                    for f in ("test_kernels.py", "test_port.py"))
        self.says(f"{m['caught']} of {m['total']} planted bugs", f"{tests} model tests")

    def test_work_chart_is_current(self):
        self.assertEqual(Path("docs/work.svg").read_text(), work_figure(load("work")))

    def test_local_links_resolve(self):
        for doc in [Path("README.md"), *Path("evidence").glob("*.md")]:
            body = doc.read_text()
            for target in re.findall(r"\]\((?!https?:)([^)]+)\)", body) + re.findall(r'src="(?!https?:)([^"]+)"', body):
                path, _, anchor = target.partition("#")
                file = doc.parent / path if path else doc
                self.assertTrue(file.exists(), f"{doc}: {target}")
                if anchor:  # GitHub's heading slug
                    slugs = [re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")
                             for h in re.findall(r"^#+ (.+)$", file.read_text(), re.M)]
                    self.assertIn(anchor, slugs, f"{doc}: {target}")


if __name__ == "__main__":
    unittest.main()
