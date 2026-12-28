import base64, copy, http.client, json, struct, threading, unittest
from http.server import HTTPServer

import flow
import lab
import verify


class FlowTests(unittest.TestCase):
    def test_split_has_no_group_leakage(self):
        for name in verify.SPECS:
            data = verify.load(name)[0]
            part, asg = flow.split(data)
            keys = {r: {data.key[i] for i in v} for r, v in part.items()}
            self.assertFalse(keys["f"] & keys["v"] or keys["f"] & keys["t"] or keys["v"] & keys["t"])
            self.assertEqual(sorted(sum(part.values(), [])), list(range(data.n)))
            self.assertEqual(len(asg), data.n)

    def test_leak_detector_fires(self):
        data = verify.load("banknote")[0]
        with self.assertRaises(lab.AuditError):
            lab.check_disjoint(data, [0], [0])

    def test_artifact_roundtrip_and_corruption(self):
        idx, mu, sc, w, b = [0, 2, 4], [1.0, 2.0, 3.0], [1.0, 0.5, 2.0], [0.5, -1.0, 0.25], 0.1
        d = flow.decode(flow.encode("int8", 5, idx, mu, sc, w, b))
        self.assertEqual(d["idx"], idx)
        self.assertEqual(len(flow.encode("int8", 5, idx, mu, sc, w, b)), 17 + 11 * 3)
        for a, c in zip(d["w"], w):
            self.assertLessEqual(abs(a - c), 1 / 127 / 2 + 1e-6)
        full = flow.encode("f32", 3, [0, 1, 2], mu, sc, w, b)
        self.assertEqual(len(full), 13 + 12 * 3)
        self.assertEqual(flow.decode(full)["w"], [flow.f32(x) for x in w])
        for bad in (full[:-1], b"XXXX" + full[4:], full[:4] + struct.pack("<B", 9) + full[5:]):
            with self.assertRaises(ValueError):
                flow.decode(bad)

    def test_budget_rejection_is_honest(self):
        r = flow.run("banknote", 5)
        self.assertEqual(r["status"], "rejected")
        self.assertIsNone(r["model"])
        self.assertIn("below the smallest artifact", r["reason"])
        self.assertTrue(all(not c["fits"] for c in r["candidates"]))

    def test_winner_respects_budget_and_decoded_metrics(self):
        r = flow.run("banknote", 40)
        self.assertEqual(r["status"], "ok")
        blob = base64.b64decode(r["model"]["b64"])
        self.assertEqual(len(blob), r["model"]["bytes"])
        self.assertLessEqual(len(blob), 40)
        data = verify.load("banknote")[0]
        te = [i for i, c in enumerate(r["split"]["assignment"]) if c == "t"]
        yp = flow.predict(flow.decode(blob), [data.X[i] for i in te])
        self.assertEqual(flow.bal([data.y[i] for i in te], yp), r["metrics"]["test_ba"])

    def test_replay_and_tampering(self):
        doc = flow.run("banknote", 100)
        self.assertEqual(flow.run("banknote", 100, True), doc)
        self.assertTrue(flow.replay(json.loads(json.dumps(doc)))["ok"])
        for path, key in ((("metrics", "test_ba"), "metrics"), (("split", "assignment"), "split"),
                          (("model", "b64"), "model")):
            t = copy.deepcopy(doc)
            v = t[path[0]][path[1]]
            t[path[0]][path[1]] = 0.123 if isinstance(v, float) else ("t" if v[0] != "t" else "f") + v[1:]
            res = flow.replay(t)
            self.assertFalse(res["ok"])
            self.assertIn(key, res["mismatch"])
        with self.assertRaises(ValueError):
            flow.replay({"version": "other"})

    def test_benchmark_is_json_serializable(self):
        b = json.loads(json.dumps(flow.benchmark(("banknote",))))
        self.assertIn("banknote", b["datasets"])

    def test_http_bounds_and_replay(self):
        srv = HTTPServer(("127.0.0.1", 0), flow.H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        port = srv.server_address[1]
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            c.request("GET", "/")
            self.assertIn(b'id="demoRun"', c.getresponse().read())
            c.request("GET", "/../etc/passwd")
            r = c.getresponse(); r.read()
            self.assertEqual(r.status, 404)
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            c.putrequest("POST", "/api/replay")
            c.putheader("Content-Length", "1000000")
            c.endheaders()
            self.assertEqual(c.getresponse().status, 413)
            doc = flow.run("banknote", 100)
            doc["metrics"]["test_ba"] = 1.0 if doc["metrics"]["test_ba"] != 1.0 else 0.5
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            c.request("POST", "/api/replay", json.dumps(doc), {"Content-Type": "application/json"})
            self.assertEqual(c.getresponse().status, 422)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
