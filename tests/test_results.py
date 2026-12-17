"""Run with python -m unittest discover -s tests from the repository root."""

import unittest
import numpy as np
import compare as c


class SavedRuns(unittest.TestCase):
    def test_scores(self):
        for dataset in ("pope", "pilot", "vqa", "cpupope32", "cpuvqa12"):
            y = c.labels(dataset)
            reference = (c.scores(dataset, "fp16") >= 0) == y
            for row in c.read(dataset + "_summary"):
                tag = row["tag"]
                ok = (c.scores(dataset, tag) >= 0) == y
                self.assertEqual(ok.shape, y.shape)
                self.assertAlmostEqual(ok.mean(), row["accuracy"])
                self.assertEqual(sum(ok != reference), row["flips"])
                self.assertEqual(sum(reference & ~ok), row["lost"])
                self.assertEqual(sum(~reference & ok), row["gained"])
                method = "rtn4" if tag == "fp16" else tag
                with np.load(c.ROOT / f"{dataset}_{method}_metrics.npz") as f:
                    a, b = f["idx"]
                    self.assertTrue(y[a].all() and not y[b].any())
                    self.assertAlmostEqual((ok[a] & ok[b]).mean(), row["pair_acc"])
                    if tag != "fp16":
                        z = f["metrics"]
                        self.assertEqual(z.shape, (len(a), 22, 3, 5))
                        self.assertTrue(np.isfinite(z).all())
                        np.testing.assert_allclose(
                            np.median(z[:, -1, 2, :3], 0),
                            [row["ratio"], row["cos"], row["error"]],
                            rtol=1e-5,
                        )

    def test_split(self):
        def images(key):
            return {r["image"] for r in c.read(key)}

        p, v = images("pope_rows"), images("vqa_rows")
        self.assertEqual((len(p), len(v)), (452, 1000))
        self.assertFalse(p & v)
        self.assertEqual(c.read("pilot_rows"), c.read("pope_rows")[:576])
        for seed in c.SEEDS:
            key = f"fit_{seed}"
            self.assertEqual(len(images(key)), 16)
            self.assertFalse(images(key) & (p | v))
            rows = c.read(key)
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertEqual(a["text"], b["text"])
                self.assertEqual((a["label"], b["label"]), ("yes", "no"))

    def test_bootstrap(self):
        self.assertEqual(c.interval(np.zeros(10))["ci95"], [0.0, 0.0])
        for key, fn in [
            ("pilot_comparison", c.pilot),
            ("gpu_transfer", c.cross_domain),
        ]:
            import json

            self.assertEqual(c.read(key), json.loads(json.dumps(fn())))

    def test_extension(self):
        import extension
        self.assertEqual(c.read("extension_comparison"), extension.calculate())
