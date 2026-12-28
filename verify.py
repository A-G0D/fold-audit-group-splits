#!/usr/bin/env python3
"""Reproducibility audit: lab.run nested CV on three datasets (stdlib only).
MIT License. Copyright (c) 2026 the Fold Audit authors. Written with Claude (Anthropic).
Data: Ionosphere (Sigillito et al., doi:10.24432/C5W01B), Sonar (Sejnowski & Gorman,
doi:10.24432/C5T01Q), Banknote Authentication (Lohweg, doi:10.24432/C55P57); all CC BY 4.0.
Usage: python3 verify.py 8765"""
import hashlib, json, math, sys
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import lab

HERE = Path(__file__).resolve().parent
SEEDS, KGRID, OUTER, INNER, PER_CLASS = (0, 1, 2), (1, 5, 9), 3, 3, 150
SPECS = {
    "ionosphere": {"file": "ionosphere.data", "fgrid": (4, 10, 20)},
    "sonar": {"file": "sonar.all-data", "fgrid": (5, 15, 30)},
    "banknote": {"file": "data_banknote_authentication.txt", "fgrid": (1, 2, 4)},
}
_CACHE = {}


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def parse(lines, width, labmap):
    X, y = [], []
    for ln in lines:
        f = ln.split(",")
        if len(f) != width + 1 or f[-1] not in labmap:
            raise ValueError("unexpected row format")
        X.append([float(v) for v in f[:-1]])
        y.append(labmap[f[-1]])
    return X, y


def pick_banknote(lines, y):
    """Per class, order rows by sha256(index:line) and keep PER_CLASS. Uses only file
    content and the class label (needed for stratification); no model output."""
    keep = []
    for c in (lab.POS, lab.NEG):
        idx = sorted((i for i, v in enumerate(y) if v == c),
                     key=lambda i: sha(f"banknote-v1:{i}:{lines[i]}"))
        if len(idx) < PER_CLASS:
            raise ValueError("too few rows in a class")
        keep += idx[:PER_CLASS]
    return sorted(keep)


def load(name):
    """Return (lab.Data, raw-file sha256, selection info)."""
    path = HERE / SPECS[name]["file"]
    raw = path.read_bytes()
    rawsha = hashlib.sha256(raw).hexdigest()
    if name == "ionosphere":
        return lab.load_data(path), rawsha, {}
    lines = [s.strip() for s in raw.decode("ascii").splitlines() if s.strip()]
    if name == "sonar":
        X, y = parse(lines, 60, {"M": lab.POS, "R": lab.NEG})
        return lab.Data(X, y), rawsha, {}
    X, y = parse(lines, 4, {"1": lab.POS, "0": lab.NEG})
    keep = pick_banknote(lines, y)
    info = {"source_rows": len(lines), "per_class": PER_CLASS, "kept": len(keep),
            "subset_sha256": sha("\n".join(lines[i] for i in keep))}
    return lab.Data([X[i] for i in keep], [y[i] for i in keep]), rawsha, info


def verify_run(data, r):
    """Independent boundary and coverage checks on a lab.run result."""
    oof, n = r["oof"], data.n
    if sorted(o["row"] for o in oof) != list(range(1, n + 1)):
        raise lab.AuditError("OOF rows are not exactly 1..n once each")
    gf = {}
    for o in oof:
        i = o["row"] - 1
        if o["y"] != data.y[i] or o["group"] != data.gid[i]:
            raise lab.AuditError("OOF record disagrees with data")
        gf.setdefault(data.key[i], set()).add(o["fold"])
    if any(len(s) != 1 for s in gf.values()):
        raise lab.AuditError("a duplicate group spans several outer folds")
    if sum(f["test_rows"] for f in r["folds"]) != n or r["audit"]["overlap_groups"] != 0:
        raise lab.AuditError("fold bookkeeping mismatch")
    return {"groups_checked": len(gf), "groups_spanning_folds": 0}


def r4(v):
    return round(v, 4)


def spread(v):
    return {"mean": r4(sum(v) / len(v)), "min": r4(min(v)), "max": r4(max(v))}


def cname(c):
    return f"tuned F={c['F']} k={c['k']}" if c["method"] == "tuned" else c["method"]


def analyze(name):
    if name in _CACHE:
        return _CACHE[name]
    data, rawsha, info = load(name)
    fg = SPECS[name]["fgrid"]
    runs = [lab.run(data, s, fg, KGRID, OUTER, INNER) for s in SEEDS]
    for r in runs:
        verify_run(data, r)
    payload = {"dataset": name, "seeds": list(SEEDS), "fgrid": list(fg), "kgrid": list(KGRID),
               "outer": OUTER, "inner": INNER, "raw_sha256": rawsha, "selection": info,
               "oof": [r["oof"] for r in runs]}
    M = lab.METHODS
    folds = [f for r in runs for f in r["folds"]]
    disp = {}
    for m in M:
        v = [f["ba"][m] for f in folds]
        mu = sum(v) / len(v)
        disp[m] = {"min": r4(min(v)), "max": r4(max(v)),
                   "sd": r4(math.sqrt(sum((x - mu) ** 2 for x in v) / len(v)))}
    pb = {m: [r["pooled"][m]["balanced_accuracy"] for r in runs] for m in M}
    cnt = Counter(cname(f["choice"]) for f in folds)
    modal, mc = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    m0 = runs[0]["meta"]
    res = {"dataset": name, "rows": data.n, "features": data.p, "groups": data.ngroups,
           "duplicate_rows": data.n - data.ngroups, "mixed_label_groups": m0["mixed_label_groups"],
           "class_counts": m0["class_counts"], "raw_sha256": rawsha, "selection": info,
           "fgrid": m0["fgrid"], "kgrid": list(KGRID), "seeds": list(SEEDS),
           "audit": {"group_overlap": 0, "oof_exactly_once": True, "seeds_verified": len(runs)},
           "oof_digest": sha(canon(payload)),
           "per_seed": [{"seed": s, "pooled": {m: r4(pb[m][i]) for m in M},
                         "choices": [cname(f["choice"]) for f in r["folds"]]}
                        for i, (s, r) in enumerate(zip(SEEDS, runs))],
           "pooled_ba": {m: spread(pb[m]) for m in M},
           "delta_tuned_minus": {m: spread([a - b for a, b in zip(pb["tuned"], pb[m])])
                                 for m in ("fixed", "majority")},
           "fold_dispersion": disp,
           "hyperparameters": {"counts": dict(sorted(cnt.items())), "modal": modal,
                               "modal_share": r4(mc / len(folds)),
                               "tuned_share": r4(sum(v for k, v in cnt.items()
                                                     if k.startswith("tuned")) / len(folds))},
           "caveat": "Seeds re-partition the same rows; they are not independent samples. "
                     "Ranges are descriptive, not confidence intervals."}
    _CACHE[name] = res
    return res


def benchmark(names=None):
    out = {}
    for n in names or tuple(SPECS):
        a = analyze(n)
        out[n] = {"rows": a["rows"], "groups": a["groups"], "oof_digest": a["oof_digest"],
                  "pooled_ba_mean": {m: v["mean"] for m, v in a["pooled_ba"].items()},
                  "modal_choice": a["hyperparameters"]["modal"],
                  "modal_share": a["hyperparameters"]["modal_share"],
                  "group_overlap": a["audit"]["group_overlap"]}
    return {"seeds": list(SEEDS), "outer": OUTER, "inner": INNER, "kgrid": list(KGRID),
            "datasets": out}


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Reproducibility audit</title>
<style>
:root{--bg:#f6f7f9;--fg:#15171a;--card:#fff;--ac:#0b5cad;--bd:#c9ced6}
@media(prefers-color-scheme:dark){:root{--bg:#14161a;--fg:#eceff3;--card:#1e2127;--ac:#7db7f2;--bd:#3a404a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
main{max-width:56rem;margin:0 auto;padding:1rem}h1{font-size:1.4rem;margin:.2rem 0}
.card{background:var(--card);border:1px solid var(--bd);border-radius:.6rem;padding:1rem;margin:1rem 0}
.row{display:flex;flex-wrap:wrap;gap:.6rem;align-items:center}
select,button{font:inherit;min-height:44px;padding:.4rem .8rem;border-radius:.4rem;border:1px solid var(--ac);background:var(--card);color:var(--fg)}
button{background:var(--ac);color:var(--bg);cursor:pointer}button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:3px solid #e69f00;outline-offset:2px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:30rem}
th,td{border-bottom:1px solid var(--bd);padding:.35rem .5rem;text-align:left}
#resultSummary,code{overflow-wrap:anywhere}ul{padding-left:1.2rem}
main{width:100%;min-width:0;overflow-wrap:anywhere}
.card{min-width:0;max-width:100%}
.row>*{min-width:0;max-width:100%}
select{width:100%;max-width:100%;text-overflow:ellipsis}
@media(min-width:30rem){select{width:auto}}
#resultSummary,#dg,#hp li,#rows td,#rows th,caption,h1,h2,p,li{overflow-wrap:anywhere;word-break:break-word}
.scroll{max-width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch}
.scroll table{min-width:30rem}
#rows td,#rows th{overflow-wrap:normal;word-break:normal}
ul{padding-left:1.2rem;max-width:100%}
</style></head><body><main>
<h1>Nested-CV reproducibility audit</h1>
<p>3 seeds, 3 outer / 3 inner folds, duplicate-grouped. Descriptive only; seeds are not independent.</p>
<section class="card"><div class="row"><label for="dataset">Dataset</label>
<select id="dataset"><option value="ionosphere">Ionosphere</option><option value="sonar">Sonar</option>
<option value="banknote">Banknote (300-row subset)</option></select>
<button id="demoRun" type="button">Run analysis</button>
<button id="exportData" type="button" disabled>Export JSON</button></div>
<p id="resultSummary" role="status" aria-live="polite">No analysis run yet.</p></section>
<section class="card" id="out" hidden><div class="scroll"><table><caption>Balanced accuracy (BA)</caption>
<thead><tr><th scope="col">Method</th><th scope="col">Pooled BA mean (min-max)</th>
<th scope="col">Fold BA min / max / sd</th></tr></thead><tbody id="rows"></tbody></table></div>
<h2>Hyperparameter stability</h2><ul id="hp"></ul><p id="dg"></p></section>
</main><script>
const $=i=>document.getElementById(i);let cur=null;
function td(t){const c=document.createElement("td");c.textContent=t;return c}
function li(t){const e=document.createElement("li");e.textContent=t;return e}
function render(d){const b=$("rows");b.replaceChildren();
for(const m of ["tuned","fixed","majority"]){const p=d.pooled_ba[m],f=d.fold_dispersion[m],r=document.createElement("tr");
r.append(td(m),td(p.mean+" ("+p.min+"-"+p.max+")"),td(f.min+" / "+f.max+" / "+f.sd));b.append(r)}
const h=d.hyperparameters;$("hp").replaceChildren(li("Most common: "+h.modal+" ("+h.modal_share*100+"% of 9 outer folds)"),
li("Tuned chosen in "+h.tuned_share*100+"% of folds"),...Object.entries(h.counts).map(([k,v])=>li(k+": "+v)));
$("dg").textContent="OOF digest: "+d.oof_digest;$("out").hidden=false;
$("resultSummary").textContent=d.dataset+": "+d.rows+" rows, "+d.groups+" groups, group overlap "+d.audit.group_overlap+
". Mean pooled BA over "+d.seeds.length+" seeds: tuned "+d.pooled_ba.tuned.mean+", fixed "+d.pooled_ba.fixed.mean+
", majority "+d.pooled_ba.majority.mean+". Digest "+d.oof_digest.slice(0,12)+"."}
$("demoRun").onclick=async()=>{const n=$("dataset").value,b=$("demoRun");b.disabled=true;
$("resultSummary").textContent="Running "+n+" (first run computes, later runs use the server cache)...";
try{const r=await fetch("/api/run?dataset="+encodeURIComponent(n)),d=await r.json();
if(!r.ok)throw new Error(d.error||r.status);cur=d;render(d);$("exportData").disabled=false}
catch(e){$("resultSummary").textContent="Failed: "+e.message}finally{b.disabled=false}};
$("exportData").onclick=()=>{if(!cur)return;const u=URL.createObjectURL(new Blob([JSON.stringify(cur,null,2)],{type:"application/json"})),
a=document.createElement("a");a.href=u;a.download="audit-"+cur.dataset+".json";document.body.append(a);a.click();a.remove();URL.revokeObjectURL(u)};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype):
        b = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; connect-src 'self'")
        self.end_headers()
        self.wfile.write(b)

    def js(self, code, obj):
        self.send(code, json.dumps(obj), "application/json; charset=utf-8")

    def do_GET(self):
        if len(self.path) > 200:
            return self.js(414, {"error": "request too long"})
        u = urlsplit(self.path)
        if u.path == "/":
            return self.send(200, PAGE, "text/html; charset=utf-8")
        try:
            if u.path == "/api/run":
                name = parse_qs(u.query, max_num_fields=4).get("dataset", [""])[0]
                if name not in SPECS:
                    return self.js(400, {"error": "unknown dataset"})
                return self.js(200, analyze(name))
            if u.path == "/api/benchmark":
                return self.js(200, benchmark())
        except (OSError, ValueError, lab.AuditError):
            return self.js(500, {"error": "analysis failed; check bundled data files"})
        self.js(404, {"error": "not found"})


def main(argv):
    port = int(argv[1]) if len(argv) > 1 else 8765
    if not 0 <= port <= 65535:
        raise SystemExit("port must be 0-65535")
    srv = HTTPServer(("127.0.0.1", port), Handler)
    print(f"http://127.0.0.1:{srv.server_port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main(sys.argv)
