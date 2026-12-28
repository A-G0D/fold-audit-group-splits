import json
import unittest

import lab


def make(n=60):
    s, X, y = 12345, [], []
    for i in range(n):
        row = []
        for j in range(6):
            s = (s * 1103515245 + 12345) % 2 ** 31
            row.append(s / 2 ** 31 + (0.8 if i % 2 and j < 2 else 0))
        row[5] = 0.0
        X.append(row)
        y.append("g" if i % 2 else "b")
    for i in (0, 1, 2, 3):
        X.append(list(X[i]))
        y.append(y[i])
    return lab.Data(X, y)


FG, KG = (2, 4), (1, 3)


class T(unittest.TestCase):
    def test_exact_duplicates_grouped(self):
        d = make()
        self.assertEqual(d.ngroups, 60)
        self.assertEqual(d.gid[0], d.gid[60])

    def test_assignment_deterministic_and_balanced(self):
        d = make()
        g = lab.groups_of(d, range(d.n))
        a, b = lab.assign(g, d, 5, "s"), lab.assign(g, d, 5, "s")
        self.assertEqual(a, b)
        self.assertNotEqual(a, lab.assign(g, d, 5, "t"))
        for lbl in "gb":
            c = [0] * 5
            for key, rows in g.items():
                if lab.group_label(d, rows) == lbl:
                    c[a[key]] += 1
            self.assertLessEqual(max(c) - min(c), 1)

    def test_fail_closed_on_overlap(self):
        with self.assertRaises(lab.AuditError):
            lab.check_disjoint(make(), [0, 1], [60, 2])

    def test_group_isolation_and_oof_once(self):
        d = make()
        r = lab.run(d, 1, FG, KG)
        self.assertEqual(sorted(o["row"] for o in r["oof"]), list(range(1, d.n + 1)))
        by = {}
        for o in r["oof"]:
            by.setdefault(o["group"], set()).add(o["fold"])
        self.assertTrue(all(len(v) == 1 for v in by.values()))
        self.assertTrue(all(f["overlap_groups"] == 0 for f in r["folds"]))
        self.assertEqual(sum(f["test_rows"] for f in r["folds"]), d.n)

    def test_inner_choice_ignores_outside_rows(self):
        d = make()
        tr = list(range(0, 50))
        a = lab.inner_select(d, tr, 0, 0, FG, KG)
        X2, y2 = [r[:] for r in d.X], d.y[:]
        for i in range(50, d.n):
            X2[i] = [9.0] * 6
            y2[i] = "g" if y2[i] == "b" else "b"
        b = lab.inner_select(lab.Data(X2, y2), tr, 0, 0, FG, KG)
        self.assertEqual(a, b)

    def test_cache_reuse(self):
        d, c = make(), {}
        a = lab.inner_select(d, list(range(50)), 0, 0, FG, KG, cache=c)
        n = len(c)
        self.assertEqual(n, 3)
        self.assertEqual(lab.inner_select(d, list(range(50)), 0, 0, FG, KG, cache=c), a)
        self.assertEqual(len(c), n)

    def test_metrics(self):
        c = lab.conf(list("ggbb"), list("gbbb"))
        self.assertEqual(c, {"tp": 1, "fn": 1, "fp": 0, "tn": 2})
        self.assertAlmostEqual(lab.bal_acc(c), 0.75)
        self.assertEqual(lab.vote(list("gbg"), 3), "g")
        self.assertEqual(lab.majority(list("ggb")), "g")

    def test_benchmark_json(self):
        b = lab.benchmark(make(), 0, fgrid=FG, kgrid=KG)
        json.dumps(b)
        self.assertEqual(b["audit"]["oof_rows"], 64)

    def test_seed_parsing_and_html(self):
        self.assertEqual(lab.parse_seed("seed=42"), 42)
        for bad in ("seed=abc", "seed=-1", "seed=1234567"):
            with self.assertRaises(ValueError):
                lab.parse_seed(bad)
        for s in ('id="demoRun"', 'id="resultSummary"', 'id="exportData"'):
            self.assertIn(s, lab.HTML)
        self.assertNotIn("http://", lab.HTML)
        self.assertNotIn("https://", lab.HTML)


if __name__ == "__main__":
    unittest.main()
