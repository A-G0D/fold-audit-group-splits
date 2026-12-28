import json, random, sys, threading, unittest, urllib.error, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab, verify

HAVE_BN = (verify.HERE / verify.SPECS["banknote"]["file"]).exists()


def toy():
    rng = random.Random(7)
    X = [[round(rng.gauss(i % 2, 1), 2) for _ in range(4)] for i in range(40)]
    y = [lab.POS if i % 2 else lab.NEG for i in range(40)]
    return lab.Data(X + X[:10], y + y[:10])


class Core(unittest.TestCase):
    def run_toy(self):
        return lab.run(toy(), 0, (1, 4), verify.KGRID, 3, 3)

    def test_boundaries_and_reproducibility(self):
        d, a, b = toy(), self.run_toy(), self.run_toy()
        self.assertEqual(verify.verify_run(d, a)["groups_checked"], d.ngroups)
        self.assertEqual(verify.canon(a["oof"]), verify.canon(b["oof"]))

    def test_tampering_detected(self):
        d, a = toy(), self.run_toy()
        bad = json.loads(json.dumps(a))
        bad["oof"][0]["fold"] = (bad["oof"][0]["fold"] + 1) % 3  # row 1 has a duplicate
        with self.assertRaises(lab.AuditError):
            verify.verify_run(d, bad)
        bad = json.loads(json.dumps(a))
        bad["oof"].pop()
        with self.assertRaises(lab.AuditError):
            verify.verify_run(d, bad)


@unittest.skipUnless(HAVE_BN, "banknote file not present")
class Banknote(unittest.TestCase):
    def test_subset(self):
        d, _, info = verify.load("banknote")
        self.assertEqual((d.n, d.y.count(lab.POS), d.y.count(lab.NEG)), (300, 150, 150))
        self.assertEqual(info, verify.load("banknote")[2])

    def test_analysis_digest_stable(self):
        verify._CACHE.clear()
        a = verify.analyze("banknote")
        verify._CACHE.clear()
        b = verify.analyze("banknote")
        self.assertEqual(a["oof_digest"], b["oof_digest"])
        self.assertEqual(a["audit"]["group_overlap"], 0)
        json.dumps(verify.benchmark(("banknote",)))

    def test_http(self):
        srv = verify.HTTPServer(("127.0.0.1", 0), verify.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_port}"
        try:
            self.assertIn(b'id="demoRun"', urllib.request.urlopen(base + "/").read())
            r = json.load(urllib.request.urlopen(base + "/api/run?dataset=banknote"))
            self.assertEqual(len(r["oof_digest"]), 64)
            for path, code in (("/api/run?dataset=nope", 400), ("/etc/passwd", 404)):
                with self.assertRaises(urllib.error.HTTPError) as c:
                    urllib.request.urlopen(base + path)
                self.assertEqual(c.exception.code, code)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
