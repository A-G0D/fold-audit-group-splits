#!/usr/bin/env python3
"""Flow: byte-budget logistic training lab on grouped splits (stdlib only).
MIT License. Copyright (c) 2026 the Fold Audit authors. Written with Claude (Anthropic).
Data: UCI Ionosphere (doi:10.24432/C5W01B), Sonar (doi:10.24432/C5T01Q), Banknote
Authentication (doi:10.24432/C55P57), via verify.py; bundled Banknote is a 300-row subset.
Usage: python3 flow.py 8765"""
import base64, hashlib, json, math, struct, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

import lab
import upgrade
import verify

VERSION, SALT, NF, ROLE = "flow-1", "flow-v1", 5, "fffvt"  # fold -> fit/validation/test
EPOCHS, LR, L2, MAXB, BMAX, MAGIC = 120, 1.0, 0.01, 65536, 20000, b"FLW1"
CSP = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'"
_T, _O = {}, {}


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bal(yt, yp):
    return round(lab.bal_acc(lab.conf(yt, yp)), 6)


def encode(kind, p, idx, mu, sc, w, b):
    """f32: dense float32 (idx must be 0..p-1). int8: sparse indices, one float32 scale."""
    m = len(idx)
    head = MAGIC + struct.pack("<BHH", 0 if kind == "f32" else 1, p, m)
    arr = lambda v: struct.pack(f"<{m}f", *v)
    if kind == "f32":
        return head + struct.pack("<f", b) + arr(mu) + arr(sc) + arr(w)
    s = f32(max(abs(x) for x in w) / 127) or 1.0
    q = [max(-127, min(127, round(x / s))) for x in w]
    return (head + struct.pack("<ff", s, b) + struct.pack(f"<{m}H", *idx) + arr(mu) + arr(sc)
            + struct.pack(f"<{m}b", *q))


def decode(blob):
    if len(blob) < 9 or blob[:4] != MAGIC:
        raise ValueError("bad artifact header")
    kind, p, m = struct.unpack_from("<BHH", blob, 4)
    if kind == 0:
        if m != p or len(blob) != 13 + 12 * m:
            raise ValueError("bad float32 artifact length")
        (b,), o, idx = struct.unpack_from("<f", blob, 9), 13, list(range(p))
    elif kind == 1:
        if not 1 <= m <= p or len(blob) != 17 + 11 * m:
            raise ValueError("bad int8 artifact length")
        s, b = struct.unpack_from("<ff", blob, 9)
        idx = list(struct.unpack_from(f"<{m}H", blob, 17))
        if any(a >= c for a, c in zip(idx, idx[1:])) or idx[-1] >= p:
            raise ValueError("bad feature indices")
        o = 17 + 2 * m
    else:
        raise ValueError("unknown artifact kind")
    mu = struct.unpack_from(f"<{m}f", blob, o)
    sc = struct.unpack_from(f"<{m}f", blob, o + 4 * m)
    o += 8 * m
    w = (list(struct.unpack_from(f"<{m}f", blob, o)) if kind == 0
         else [q * s for q in struct.unpack_from(f"<{m}b", blob, o)])
    return {"p": p, "idx": idx, "mu": mu, "sc": sc, "w": w, "b": b}


def predict(md, X):
    return [lab.POS if md["b"] + sum(w * (r[j] - m) / s for j, m, s, w in
                                     zip(md["idx"], md["mu"], md["sc"], md["w"])) > 0 else lab.NEG
            for r in X]


def train(data, fit, idx, mu, sc):
    """Class-balanced L2 logistic regression, full-batch GD, fit rows only."""
    y = [1.0 if data.y[i] == lab.POS else 0.0 for i in fit]
    npos = sum(y)
    sw = [0.5 / npos if t else 0.5 / (len(y) - npos) for t in y]
    Z = [[(data.X[i][j] - mu[j]) / sc[j] for j in idx] for i in fit]
    w, b = [0.0] * len(idx), 0.0
    for _ in range(EPOCHS):
        g, gb = [0.0] * len(idx), 0.0
        for z, t, s in zip(Z, y, sw):
            a = b + sum(u * v for u, v in zip(w, z))
            e = (1 / (1 + math.exp(-max(-30.0, min(30.0, a)))) - t) * s
            gb += e
            g = [x + e * v for x, v in zip(g, z)]
        w = [u - LR * (x + L2 * u) for u, x in zip(w, g)]
        b -= LR * gb
    return w, b


def build(data, fit, F, kinds, fr=None):
    mu, sd, order, _ = fr or lab.fit_rank(data, fit)
    sc = [s if s > 1e-12 else 1.0 for s in sd]
    idx = sorted(order[:F])
    w, b = train(data, fit, idx, mu, sc)
    return [encode(k, data.p, idx, [mu[j] for j in idx], [sc[j] for j in idx], w, b) for k in kinds]


def split(data):
    g = lab.groups_of(data, range(data.n))
    a = lab.assign(g, data, NF, SALT)
    role = {k: ROLE[a[k]] for k in g}
    part = {r: sorted(i for k, rows in g.items() if role[k] == r for i in rows) for r in "fvt"}
    for x, y in ("fv", "ft", "vt"):
        lab.check_disjoint(data, part[x], part[y])
    if sum(map(len, part.values())) != data.n:
        raise lab.AuditError("split does not cover every row exactly once")
    if any(len({data.y[i] for i in v}) < 2 for v in part.values()):
        raise lab.AuditError("a split part lacks one class")
    return part, "".join(role[data.key[i]] for i in range(data.n))


def _train(name):
    if name in _T:
        return _T[name]
    data, raw, info = verify.load(name)
    part, asg = split(data)
    p, fit = data.p, part["f"]
    fr = lab.fit_rank(data, fit)
    Xv, yv = [data.X[i] for i in part["v"]], [data.y[i] for i in part["v"]]
    cands = []
    for F in sorted({f for f in (1, 2, 4, 8, 16, 32, p) if f <= p}):
        kinds = ("f32", "int8") if F == p else ("int8",)
        for kind, blob in zip(kinds, build(data, fit, F, kinds, fr)):
            cands.append({"kind": kind, "F": F, "bytes": len(blob), "_blob": blob,
                          "val_ba": bal(yv, predict(decode(blob), Xv))})
    _T[name] = {"data": data, "part": part, "cands": cands,
                "source": {"raw_sha256": raw, "selection": info, "rows": data.n,
                           "groups": data.ngroups, "features": p},
                "split": {"salt": SALT, "fold_roles": ROLE, "disjoint": True, "assignment": asg,
                          "rows": {r: len(v) for r, v in part.items()},
                          "groups": {r: len({data.key[i] for i in v}) for r, v in part.items()}}}
    return _T[name]


def _oof(name, c):
    k = (name, c["kind"], c["F"])
    if k not in _O:
        T = _T[name]
        data, pool = T["data"], sorted(T["part"]["f"] + T["part"]["v"])
        g = lab.groups_of(data, pool)
        a = lab.assign(g, data, 3, SALT + ":oof")
        yt, yp = [], []
        for f in range(3):
            te = sorted(i for kk, r in g.items() if a[kk] == f for i in r)
            tr = sorted(set(pool) - set(te))
            lab.check_disjoint(data, tr, te)
            md = decode(build(data, tr, c["F"], (c["kind"],))[0])
            yt += [data.y[i] for i in te]
            yp += predict(md, [data.X[i] for i in te])
        _O[k] = bal(yt, yp)
    return _O[k]


def run(name, budget, fresh=False):
    if name not in verify.SPECS:
        raise ValueError("unknown dataset")
    if fresh:
        _T.pop(name, None)
        for k in [k for k in _O if k[0] == name]:
            del _O[k]
    T = _train(name)
    table = [{**{k: v for k, v in c.items() if k != "_blob"}, "fits": c["bytes"] <= budget}
             for c in T["cands"]]
    doc = {"version": VERSION, "dataset": name, "budget": budget, "source": T["source"],
           "split": T["split"], "candidates": table}
    ok = [c for c in T["cands"] if c["bytes"] <= budget]
    if not ok:
        lo = min(c["bytes"] for c in T["cands"])
        return {**doc, "status": "rejected", "model": None, "metrics": None,
                "reason": f"budget {budget} B is below the smallest artifact ({lo} B); nothing was selected"}
    win = max(ok, key=lambda c: (c["val_ba"], -c["bytes"], -c["F"]))
    data, md = T["data"], decode(win["_blob"])
    te = T["part"]["t"]
    yt, yp = [data.y[i] for i in te], predict(md, [data.X[i] for i in te])
    return {**doc, "status": "ok",
            "model": {"kind": win["kind"], "F": win["F"], "bytes": win["bytes"],
                      "sha256": hashlib.sha256(win["_blob"]).hexdigest(),
                      "b64": base64.b64encode(win["_blob"]).decode("ascii")},
            "metrics": {"validation_ba": win["val_ba"], "test_ba": bal(yt, yp),
                        "test_confusion": lab.conf(yt, yp), "oof_ba": _oof(name, win), "oof_folds": 3,
                        "oof_note": "Grouped OOF over fit+validation rows with the selected spec; "
                                    "the spec was chosen on validation rows, so this is not nested."}}


def replay(doc):
    if not isinstance(doc, dict) or doc.get("version") != VERSION:
        raise ValueError("not a flow-1 document")
    name, bd = doc.get("dataset"), doc.get("budget")
    if name not in verify.SPECS or type(bd) is not int or not 0 <= bd <= BMAX:
        raise ValueError("bad dataset or budget")
    new = run(name, bd, True)
    a, b = verify.canon(doc), verify.canon(new)
    bad = sorted(k for k in set(doc) | set(new) if verify.canon(doc.get(k)) != verify.canon(new.get(k)))
    return {"ok": a == b, "mismatch": bad, "digest": hashlib.sha256(b.encode("ascii")).hexdigest()}


def benchmark(names=None, budget=256):
    t, out = time.perf_counter(), {}
    for n in names or tuple(verify.SPECS):
        r = run(n, budget, True)
        out[n] = ({"status": "rejected"} if r["status"] != "ok" else
                  {"status": "ok", "kind": r["model"]["kind"], "F": r["model"]["F"],
                   "bytes": r["model"]["bytes"], "val_ba": r["metrics"]["validation_ba"],
                   "test_ba": r["metrics"]["test_ba"], "oof_ba": r["metrics"]["oof_ba"]})
    return {"budget": budget, "seconds": round(time.perf_counter() - t, 2), "datasets": out}


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Flow: byte-budget training lab</title>
<style>
:root{--ink:#14213d;--mut:#4a5568;--bg:#f6f8fb;--acc:#0b5fff;--line:#d5dbe5}
*{box-sizing:border-box}
body{margin:0;font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg)}
main{max-width:960px;margin:0 auto;padding:16px}
h1{font-size:1.5rem;margin:.2em 0}h2{font-size:1.1rem;margin:0 0 6px}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px;margin:12px 0}
.row{display:flex;flex-wrap:wrap;gap:12px;align-items:end}
.row>div{flex:1 1 200px;min-width:0}
label{display:block;font-weight:600;margin-bottom:4px}
select,input[type=range],input[type=file]{width:100%;max-width:100%}
select{min-height:44px;font:inherit}
button{min-height:44px;padding:0 16px;font:inherit;border-radius:8px;border:1px solid var(--acc);background:var(--acc);color:#fff;cursor:pointer;max-width:100%}
button.alt{background:#fff;color:var(--acc)}
button:disabled{opacity:.5;cursor:not-allowed}
:focus-visible{outline:3px solid #ffb703;outline-offset:2px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;min-width:420px;font-size:.9rem}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
tr.win{background:#e7f6ec;font-weight:600}
#resultSummary,#replayOut{overflow-wrap:anywhere}#resultSummary{font-weight:600}
.small{color:var(--mut);font-size:.85rem}
</style></head><body><main>
<h1>Flow: byte-budget training lab</h1>
<p class="small">Logistic models trained from scratch on a group-disjoint split; the winner is chosen on validation balanced accuracy among artifacts that fit the budget. Descriptive results from one split of small datasets, not a benchmark.</p>
<section class="card" aria-label="Controls"><div class="row">
<div><label for="dataset">Dataset</label><select id="dataset"><option>ionosphere</option><option>sonar</option><option>banknote</option></select></div>
<div><label for="budget">Byte budget: <output id="budgetVal" for="budget">256</output> B</label><input id="budget" type="range" min="20" max="800" step="1" value="256"></div></div>
<div class="row" style="margin-top:12px">
<div><button id="demoRun" type="button">Run demo scenario</button></div>
<div><button id="exportData" type="button" class="alt" disabled>Export JSON</button></div>
<div><label for="replayFile">Replay exported JSON</label><input id="replayFile" type="file" accept=".json,application/json"></div></div></section>
<section class="card"><h2>Result</h2><p id="resultSummary" role="status" aria-live="polite">Loading...</p>
<p id="srcStatus" class="small"></p>
<div class="scroll"><table><caption class="small">Candidates (validation balanced accuracy, serialized size)</caption>
<thead><tr><th scope="col">Artifact</th><th scope="col">Features</th><th scope="col">Bytes</th><th scope="col">Val BA</th><th scope="col">Status</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<section class="card"><h2>Replay check</h2><p id="replayOut" role="status" aria-live="polite" class="small">No file replayed yet.</p></section>
</main><script>
const $=i=>document.getElementById(i),DEMO=[["sonar",120],["sonar",20],["banknote",70],["ionosphere",450]];
let cur=null,di=0,busy=false;
const pc=x=>(100*x).toFixed(1)+"%";
function cell(tr,t){const td=document.createElement("td");td.textContent=t;tr.appendChild(td)}
function show(r,tag){cur=r;$("exportData").disabled=false;const m=r.metrics,k=r.model;$("srcStatus").textContent="Source sha256 "+r.source.raw_sha256.slice(0,12)+", "+r.source.rows+" rows, "+r.source.groups+" groups. Grouped split rows f/v/t: "+["f","v","t"].map(x=>r.split.rows[x]).join("/")+(r.split.disjoint?", disjoint.":", NOT disjoint.");
 $("resultSummary").textContent=(tag||"")+(r.status==="rejected"?"Rejected: "+r.reason+".":
  r.dataset+" at "+r.budget+" B: "+(k.kind==="f32"?"full float32 artifact":"int8 sparse artifact with "+k.F+" features")+", "+k.bytes+" B, selected by validation balanced accuracy "+pc(m.validation_ba)+". Heldout test "+pc(m.test_ba)+"; grouped OOF "+pc(m.oof_ba)+".");
 const tb=$("rows");tb.textContent="";
 for(const c of r.candidates){const tr=document.createElement("tr"),w=k&&c.kind===k.kind&&c.F===k.F;
  if(w)tr.className="win";
  cell(tr,c.kind==="f32"?"float32 full":"int8 sparse");cell(tr,c.F);cell(tr,c.bytes);cell(tr,pc(c.val_ba));
  cell(tr,w?"selected":c.fits?"fits":"over budget");tb.appendChild(tr)}}
async function load(n,b,tag){if(busy)return;busy=true;$("resultSummary").textContent="Training...";
 try{const x=await fetch("/api/run?dataset="+encodeURIComponent(n)+"&budget="+b),j=await x.json();
  if(!x.ok)throw new Error(j.error||x.status);show(j,tag)}
 catch(e){$("resultSummary").textContent="Error: "+e.message}
 busy=false}
$("dataset").onchange=()=>load($("dataset").value,$("budget").value);
$("budget").oninput=()=>{$("budgetVal").textContent=$("budget").value};
$("budget").onchange=$("dataset").onchange;
$("demoRun").onclick=()=>{if(busy)return;const [n,b]=DEMO[di];$("dataset").value=n;$("budget").value=b;
 $("budgetVal").textContent=b;load(n,b,"Demo "+(di+1)+"/"+DEMO.length+": ");di=(di+1)%DEMO.length};
$("exportData").onclick=()=>{if(!cur)return;
 const u=URL.createObjectURL(new Blob([JSON.stringify(cur,null,1)],{type:"application/json"})),a=document.createElement("a");
 a.href=u;a.download="flow-"+cur.dataset+"-"+cur.budget+".json";document.body.appendChild(a);a.click();a.remove();
 setTimeout(()=>URL.revokeObjectURL(u),1000)};
$("replayFile").onchange=async e=>{const f=e.target.files[0],o=$("replayOut");e.target.value="";if(!f)return;
 if(f.size>65536){o.textContent="Rejected: file larger than 64 KiB.";return}
 o.textContent="Replaying (retraining on the server)...";
 try{const x=await fetch("/api/replay",{method:"POST",headers:{"Content-Type":"application/json"},body:await f.text()}),j=await x.json();
  o.textContent=(j.ok?"Replay verified: rerun matched every field (digest "+j.digest.slice(0,16)+").":"Replay REJECTED: "+(j.error||"differs in: "+(j.mismatch||[]).join(", ")))+(j.lineage&&j.ok?" Lineage: "+j.lineage.summary:"")}
 catch(err){o.textContent="Replay failed: "+err.message}};
load("ionosphere",256);
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *a):
        pass

    def out(self, code, obj, ctype="application/json; charset=utf-8"):
        raw = (obj if isinstance(obj, str) else json.dumps(obj)).encode("utf-8")
        self.send_response(code)
        for k, v in (("Content-Type", ctype), ("Content-Length", str(len(raw))), ("Cache-Control", "no-store"),
                     ("X-Content-Type-Options", "nosniff"), ("Content-Security-Policy", CSP)):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        u = urlsplit(self.path)
        if u.path == "/":
            return self.out(200, PAGE, "text/html; charset=utf-8")
        if u.path != "/api/run":
            return self.out(404, {"error": "not found"})
        try:
            q = parse_qs(u.query, max_num_fields=4)
            b = q.get("budget", ["256"])[0]
            if not (b.isascii() and b.isdigit() and len(b) <= 5) or int(b) > BMAX:
                raise ValueError(f"budget must be an integer 0-{BMAX}")
            self.out(200, run(q.get("dataset", ["ionosphere"])[0], int(b)))
        except ValueError as e:
            self.out(400, {"error": str(e)})
        except lab.AuditError as e:
            self.out(500, {"error": str(e)})

    def do_POST(self):
        if urlsplit(self.path).path != "/api/replay":
            return self.out(404, {"error": "not found"})
        code, obj = upgrade.handle(self.headers, self.rfile, replay,
                                   lambda n: upgrade.lineage(n, verify.load, split, SALT, ROLE),
                                   verify.SPECS, decode, BMAX)
        if code in (400, 411, 413, 415):
            self.close_connection = True
        self.out(code, obj)

    def _legacy_post(self):
        if urlsplit(self.path).path != "/api/replay":
            return self.out(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.out(411, {"ok": False, "error": "Content-Length required"})
        if not 0 < n <= MAXB:
            self.close_connection = True
            return self.out(413, {"ok": False, "error": f"body must be 1..{MAXB} bytes"})
        try:
            r = replay(json.loads(self.rfile.read(n).decode("utf-8")))
            self.out(200 if r["ok"] else 422, r)
        except ValueError as e:
            self.out(400, {"ok": False, "error": str(e)})
        except lab.AuditError as e:
            self.out(500, {"ok": False, "error": str(e)})


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"Flow on http://127.0.0.1:{port}/")
    HTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    main()
