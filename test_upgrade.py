import copy, http.client, io, json, threading, unittest
from email.message import Message
from http.server import HTTPServer
from unittest import mock

import flow
import upgrade
import verify


def lin(n):
    return upgrade.lineage(n, verify.load, flow.split, flow.SALT, flow.ROLE)


def check(d):
    return upgrade.validate(d, verify.SPECS, flow.decode, flow.BMAX)


def call(raw, fn, cl=None):
    h = Message()
    h["Content-Length"] = str(len(raw) if cl is None else cl)
    h["Content-Type"] = "application/json"
    return upgrade.handle(h, io.BytesIO(raw), fn, lin, verify.SPECS, flow.decode, flow.BMAX)


def body(o):
    return json.dumps(o).encode()


class UpgradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ok, cls.rej = flow.run("banknote", 100), flow.run("banknote", 5)

    def test_valid_and_budget_rejected_records(self):
        for d in (self.ok, self.rej):
            self.assertEqual(check(upgrade.parse(body(d))), ("banknote", d["budget"]))

    def test_parse_rejections(self):
        for raw in (b"", b"x" * (upgrade.MAXB + 1), b"\xff{}", b'{"a":1,"a":2}', b'{"a":{"b":1,"b":2}}',
                    b'{"a":NaN}', b'{"a":1e999}', b"[" * 20 + b"]" * 20, b'{"a":' + b"9" * 30 + b"}"):
            with self.assertRaises(upgrade.Reject):
                upgrade.parse(raw)

    def test_schema_rejections(self):
        muts = [lambda d: d.update(budget=True), lambda d: d.update(dataset="../x"),
                lambda d: d.update(extra=1), lambda d: d.update(version="flow-2"),
                lambda d: d["model"].update(b64="!!"), lambda d: d["model"].update(sha256="0" * 64),
                lambda d: d["candidates"][0].update(F=True),
                lambda d: d["candidates"][0].update(fits=not d["candidates"][0]["fits"]),
                lambda d: d.update(reason="x"), lambda d: d["split"].update(assignment="fff"),
                lambda d: d["metrics"].update(test_ba=float("inf"))]
        for f in muts:
            d = copy.deepcopy(self.ok)
            f(d)
            with self.assertRaises(upgrade.Reject):
                check(d)

    def test_oversized_and_missing_length(self):
        self.assertEqual(call(b"", lambda d: 1 / 0, cl=upgrade.MAXB + 1)[0], 413)
        h = Message()
        self.assertEqual(upgrade.handle(h, io.BytesIO(b""), None, lin, {}, None, 1)[0], 411)

    def test_lineage_change_skips_training(self):
        calls = []
        for sec, key, val in (("source", "raw_sha256", "0" * 64), ("split", "assignment", None)):
            d = copy.deepcopy(self.ok)
            d[sec][key] = val or ("t" if d[sec][key][0] != "t" else "f") + d[sec][key][1:]
            code, out = call(body(d), calls.append)
            self.assertEqual(code, 422)
            self.assertEqual(out["lineage"][sec + "_diff"], [key])
        self.assertEqual(calls, [])

    def test_fresh_replay_full_equality(self):
        for d in (self.ok, self.rej):
            code, out = call(body(d), flow.replay)
            self.assertEqual((code, out["ok"], out["lineage"]["source_match"]), (200, True, True))
        d = copy.deepcopy(self.ok)
        d["metrics"]["test_ba"] = 0.123
        self.assertEqual(call(body(d), flow.replay)[0], 422)

    def test_http_malformed_never_trains(self):
        srv = HTTPServer(("127.0.0.1", 0), flow.H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        port = srv.server_address[1]

        def post(raw, ct="application/json"):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            c.request("POST", "/api/replay", raw, {"Content-Type": ct})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        try:
            with mock.patch.object(flow, "run", wraps=flow.run) as m:
                bad = dict(self.ok, budget=True)
                for raw, ct, want in ((b"[]", "application/json", 400), (b'{"a":1,"a":2}', "application/json", 400),
                                      (b"\xff", "application/json", 400), (body(bad), "application/json", 400),
                                      (b"{}", "text/plain", 415)):
                    self.assertEqual(post(raw, ct)[0], want)
                self.assertEqual(m.call_count, 0)
                code, out = post(body(self.ok))
                self.assertEqual((code, out["ok"]), (200, True))
                self.assertEqual(m.call_count, 1)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
