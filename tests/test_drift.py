import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from embedding_drift import Item, compare, cosine, mmd_test, normalize  # noqa: E402

A = [1, 1, 0, 0, 0, 0]
B = [0, 0, 1, 1, 0, 0]
C = [0, 0, 0, 0, 1, 1]


def cloud(rng, center, n, prefix, noise=0.2):
    return [Item(f"{prefix}{i}", [x + rng.gauss(0, noise) for x in center], f"{prefix} text {i}") for i in range(n)]


class TestDrift(unittest.TestCase):
    def test_cosine_and_normalize(self):
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)
        self.assertEqual(cosine([0, 0], [1, 0]), 0.0)
        self.assertAlmostEqual(sum(x * x for x in normalize([3, 4])), 1.0)

    def test_same_distribution_is_not_drift(self):
        rng = random.Random(1)
        base = cloud(rng, A, 25, "b") + cloud(rng, B, 25, "b2")
        cur = cloud(rng, A, 20, "c") + cloud(rng, B, 20, "c2")
        r = compare(base, cur, n_permutations=100)
        self.assertFalse(r.drifted, r.to_dict())
        self.assertLess(r.centroid_distance, 0.05)
        self.assertEqual(r.novel_rate, 0.0)

    def test_new_topic_is_drift_and_novel(self):
        rng = random.Random(2)
        base = cloud(rng, A, 25, "b") + cloud(rng, B, 25, "b2")
        cur = cloud(rng, A, 20, "c") + cloud(rng, C, 20, "new")
        r = compare(base, cur, n_permutations=100)
        self.assertTrue(r.drifted)
        self.assertLess(r.p_value, 0.05)
        self.assertAlmostEqual(r.novel_rate, 0.5, delta=0.05)
        self.assertTrue(all(i.startswith("new") for i, _, _ in r.novel))

    def test_p_value_is_repeatable_with_seed(self):
        rng = random.Random(3)
        base = [v.vector for v in cloud(rng, A, 15, "b")]
        cur = [v.vector for v in cloud(rng, B, 15, "c")]
        self.assertEqual(mmd_test(base, cur, 50, seed=9), mmd_test(base, cur, 50, seed=9))

    def test_p_value_bounds(self):
        rng = random.Random(4)
        base = [normalize(v.vector) for v in cloud(rng, A, 10, "b")]
        cur = [normalize(v.vector) for v in cloud(rng, C, 10, "c")]
        _, p, _ = mmd_test(base, cur, n_permutations=49)
        self.assertGreaterEqual(p, 1 / 50)
        self.assertLessEqual(p, 1.0)

    def test_dimension_mismatch_and_small_sets(self):
        with self.assertRaises(ValueError):
            compare([Item("a", [1, 0]), Item("b", [0, 1])], [Item("c", [1, 0, 0]), Item("d", [0, 1, 0])])
        with self.assertRaises(ValueError):
            compare([], [Item("a", [1, 0])])
        with self.assertRaises(ValueError):
            mmd_test([[1, 0]], [[0, 1], [1, 1]])

    def test_from_dict_validation(self):
        self.assertEqual(Item.from_dict({"id": 5, "vector": [1, 2]}).id, "5")
        with self.assertRaises(ValueError):
            Item.from_dict({"id": "x", "vector": []})
        with self.assertRaises(ValueError):
            Item.from_dict({"vector": [1]})

    def test_subsample_keeps_novelty_on_all_items(self):
        rng = random.Random(5)
        base = cloud(rng, A, 30, "b")
        cur = cloud(rng, A, 30, "c") + cloud(rng, C, 6, "new")
        r = compare(base, cur, n_permutations=30, max_items=10)
        self.assertEqual(r.n_current, 36)
        self.assertAlmostEqual(r.novel_rate, 6 / 36)

    def test_cli_exit_code(self):
        rng = random.Random(6)
        with tempfile.TemporaryDirectory() as d:
            paths = {}
            for name, items in (
                ("base", cloud(rng, A, 15, "b")),
                ("same", cloud(rng, A, 15, "s")),
                ("new", cloud(rng, C, 15, "n")),
            ):
                paths[name] = os.path.join(d, name + ".jsonl")
                with open(paths[name], "w", encoding="utf-8") as f:
                    for it in items:
                        f.write(json.dumps({"id": it.id, "vector": it.vector}) + "\n")

            def run(cur):
                return subprocess.run(
                    [sys.executable, "-m", "embedding_drift", paths["base"], paths[cur], "--permutations", "60", "--fail-on-drift", "--json"],
                    cwd=ROOT, capture_output=True, text=True,
                )

            ok, bad = run("same"), run("new")
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            self.assertEqual(bad.returncode, 1, bad.stdout + bad.stderr)
            self.assertTrue(json.loads(bad.stdout)["drifted"])


if __name__ == "__main__":
    unittest.main()
