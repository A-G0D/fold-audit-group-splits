#!/usr/bin/env python3
"""Fold Audit: duplicate-grouped nested CV on UCI Ionosphere (stdlib only).
MIT License. Copyright (c) 2026 the Fold Audit authors. Written with Claude (Anthropic).
Data: Sigillito et al. 1989, UCI Ionosphere, CC BY 4.0, doi:10.24432/C5W01B."""
import hashlib, json, math, sys, time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

POS, NEG = "g", "b"
FGRID = (3, 5, 8, 12, 20, 33)
KGRID = (1, 3, 5, 9, 15)
FIXED_K = 5
METHODS = ("tuned", "fixed", "majority")


class AuditError(Exception):
    pass


class Data:
    def __init__(self, X, y):
        self.X, self.y, self.n, self.p = X, y, len(y), len(X[0])
        self.key = [tuple(r) for r in X]
        ids = {}
        self.gid = [ids.setdefault(k, len(ids)) for k in self.key]
        self.ngroups = len(ids)
        self.gsize = [0] * self.ngroups
        for g in self.gid:
            self.gsize[g] += 1


def load_data(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent / "ionosphere.data"
    X, y = [], []
    for ln in path.read_text(encoding="ascii").splitlines():
        if not ln.strip():
            continue
        f = ln.strip().split(",")
        if len(f) != 35 or f[34] not in (POS, NEG):
            raise ValueError("unexpected row format")
        X.append([float(v) for v in f[:34]])
        y.append(f[34])
    return Data(X, y)


def mn(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else 0.0


def groups_of(data, idx):
    d = {}
    for i in idx:
        d.setdefault(data.key[i], []).append(i)
    return d


def group_label(data, rows):
    return POS if 2 * sum(data.y[i] == POS for i in rows) > len(rows) else NEG


def assign(groups, data, k, salt):
    """Deterministic approx-stratified: sort by (label, hash), deal round-robin."""
    order = sorted(groups, key=lambda key: (group_label(data, groups[key]),
                   hashlib.sha256((salt + repr(key)).encode()).hexdigest()))
    return {key: c % k for c, key in enumerate(order)}


def check_disjoint(data, tr, te):
    both = {data.key[i] for i in tr} & {data.key[i] for i in te}
    if both:
        raise AuditError(f"{len(both)} duplicate group(s) cross the train/test boundary")


def fit_rank(data, idx):
    X, y, p, n = data.X, data.y, data.p, len(idx)
    mu = [sum(X[i][j] for i in idx) / n for j in range(p)]
    sd = [math.sqrt(sum((X[i][j] - mu[j]) ** 2 for i in idx) / n) for j in range(p)]
    score = []
    for j in range(p):
        if sd[j] < 1e-12:
            score.append(0.0)
            continue
        a = [(X[i][j] - mu[j]) / sd[j] for i in idx if y[i] == POS]
        b = [(X[i][j] - mu[j]) / sd[j] for i in idx if y[i] != POS]
        score.append(abs(mn(a) - mn(b)) if a and b else 0.0)
    return mu, sd, sorted(range(p), key=lambda j: (-score[j], j)), score


def neighbor_labels(data, tr, va, fset, kmax, cache=None, scope=None):
    """For each feature count F in fset: per validation row, labels of the kmax
    nearest training rows (one sort per row and F, reused for every k)."""
    ck = (scope, tuple(sorted(fset)), kmax) if cache is not None and scope is not None else None
    if ck is not None and ck in cache:
        return cache[ck]
    X = data.X
    mu, sd, order, _ = fit_rank(data, tr)
    sc = [s if s > 1e-12 else 1.0 for s in sd]
    maxf = max(fset)
    ytr = [data.y[i] for i in tr]
    cols = [[(X[i][j] - mu[j]) / sc[j] for i in tr] for j in order[:maxf]]
    out = {f: [] for f in fset}
    for v in va:
        d = [0.0] * len(tr)
        for c, j in enumerate(order[:maxf]):
            q = (X[v][j] - mu[j]) / sc[j]
            d = [a + (b - q) ** 2 for a, b in zip(d, cols[c])]
            if c + 1 in out:
                o = sorted(range(len(tr)), key=d.__getitem__)[:kmax]
                out[c + 1].append([ytr[t] for t in o])
    if ck is not None:
        cache[ck] = out
    return out


def vote(labels, k):
    return POS if 2 * labels[:k].count(POS) > k else NEG


def majority(ys):
    return POS if 2 * sum(1 for v in ys if v == POS) > len(ys) else NEG


def conf(yt, yp):
    c = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
    for t, p in zip(yt, yp):
        c[("tp" if p == POS else "fn") if t == POS else ("fp" if p == POS else "tn")] += 1
    return c


def bal_acc(c):
    r = []
    if c["tp"] + c["fn"]:
        r.append(c["tp"] / (c["tp"] + c["fn"]))
    if c["tn"] + c["fp"]:
        r.append(c["tn"] / (c["tn"] + c["fp"]))
    return sum(r) / len(r) if r else None


def inner_select(data, train_idx, seed, fold, fgrid=FGRID, kgrid=KGRID, k_inner=3, cache=None):
    """Choose a method using ONLY rows in train_idx (groups, labels, standardization)."""
    p = data.p
    fg = sorted({min(f, p) for f in fgrid})
    kmax = max(max(kgrid), FIXED_K)
    tg = groups_of(data, train_idx)
    fa = assign(tg, data, k_inner, f"{seed}:i{fold}")
    ev = {(F, k): [] for F in fg for k in kgrid}
    fx, mj = [], []
    for f in range(k_inner):
        va = sorted(i for key, r in tg.items() if fa[key] == f for i in r)
        tr = sorted(i for key, r in tg.items() if fa[key] != f for i in r)
        if not va or not tr:
            continue
        check_disjoint(data, tr, va)
        yv = [data.y[i] for i in va]
        nb = neighbor_labels(data, tr, va, set(fg) | {p}, kmax, cache, (seed, fold, f))
        for F in fg:
            for k in kgrid:
                ev[(F, k)].append(bal_acc(conf(yv, [vote(l, k) for l in nb[F]])))
        fx.append(bal_acc(conf(yv, [vote(l, FIXED_K) for l in nb[p]])))
        m = majority([data.y[i] for i in tr])
        mj.append(bal_acc(conf(yv, [m] * len(va))))
    cand = [{"F": F, "k": k, "fold_ba": v, "mean_ba": mn(v)} for (F, k), v in ev.items()]
    best = max(cand, key=lambda c: (c["mean_ba"], -c["F"], -c["k"]))
    fixed = {"fold_ba": fx, "mean_ba": mn(fx)}
    maj = {"fold_ba": mj, "mean_ba": mn(mj)}
    choice, top = {"method": "majority"}, maj["mean_ba"]
    if fixed["mean_ba"] > top:
        choice, top = {"method": "fixed"}, fixed["mean_ba"]
    if best["mean_ba"] > top:
        choice = {"method": "tuned", "F": best["F"], "k": best["k"]}
    return {"candidates": cand, "fixed": fixed, "majority": maj, "choice": choice,
            "inner_groups": len(tg)}


def run(data, seed=0, fgrid=FGRID, kgrid=KGRID, n_outer=5, n_inner=3):
    allg = groups_of(data, range(data.n))
    oa = assign(allg, data, n_outer, f"{seed}:o")
    p, kmax = data.p, max(max(kgrid), FIXED_K)
    oof, seen, folds, cache = [None] * data.n, [0] * data.n, [], {}
    for f in range(n_outer):
        te = sorted(i for key, r in allg.items() if oa[key] == f for i in r)
        tr = sorted(i for key, r in allg.items() if oa[key] != f for i in r)
        check_disjoint(data, tr, te)
        sel = inner_select(data, tr, seed, f, fgrid, kgrid, n_inner, cache)
        ch = sel["choice"]
        need = {p} | ({ch["F"]} if ch["method"] == "tuned" else set())
        nb = neighbor_labels(data, tr, te, need, kmax, cache, (seed, f, "outer"))
        m = majority([data.y[i] for i in tr])
        preds = {k: [] for k in METHODS}
        for pos, i in enumerate(te):
            fxp = vote(nb[p][pos], FIXED_K)
            tp = (vote(nb[ch["F"]][pos], ch["k"]) if ch["method"] == "tuned"
                  else fxp if ch["method"] == "fixed" else m)
            oof[i] = {"row": i + 1, "group": data.gid[i], "group_size": data.gsize[data.gid[i]],
                      "fold": f, "y": data.y[i], "tuned": tp, "fixed": fxp, "majority": m}
            seen[i] += 1
            for k in METHODS:
                preds[k].append(oof[i][k])
        yt = [data.y[i] for i in te]
        cf = {k: conf(yt, preds[k]) for k in METHODS}
        folds.append({"fold": f, "train_rows": len(tr), "test_rows": len(te),
                      "train_groups": len({data.key[i] for i in tr}),
                      "test_groups": len({data.key[i] for i in te}), "overlap_groups": 0,
                      "choice": ch, "inner": sel, "confusion": cf,
                      "ba": {k: bal_acc(cf[k]) for k in METHODS}})
    if any(s != 1 for s in seen):
        raise AuditError("OOF coverage is not exactly once per row")
    yall = [o["y"] for o in oof]
    pooled = {}
    for k in METHODS:
        c = conf(yall, [o[k] for o in oof])
        pooled[k] = {"confusion": c, "balanced_accuracy": bal_acc(c)}
    mixed = sum(1 for r in groups_of(data, range(data.n)).values() if len({data.y[i] for i in r}) > 1)
    const = [j for j in range(data.p) if len({r[j] for r in data.X}) == 1]
    return {"meta": {"seed": seed, "rows": data.n, "groups": data.ngroups,
                     "duplicate_rows": data.n - data.ngroups, "mixed_label_groups": mixed,
                     "constant_columns": const, "class_counts": {POS: data.y.count(POS), NEG: data.y.count(NEG)},
                     "fgrid": sorted({min(f, p) for f in fgrid}), "kgrid": list(kgrid), "fixed_k": FIXED_K,
                     "outer": n_outer, "inner": n_inner},
            "audit": {"overlap_groups": 0, "oof_exactly_once": True, "oof_rows": data.n},
            "folds": folds, "pooled": pooled,
            "fold_mean_ba": {k: mn([x["ba"][k] for x in folds]) for k in METHODS},
            "oof": oof,
            "note": "Descriptive estimates from one deterministic partition; no confidence or significance claims."}


def benchmark(data=None, seed=0, **kw):
    data = data or load_data()
    t = time.perf_counter()
    r = run(data, seed, **kw)
    return {"seconds": round(time.perf_counter() - t, 3), "rows": r["meta"]["rows"],
            "groups": r["meta"]["groups"], "seed": seed,
            "pooled_ba": {k: round(r["pooled"][k]["balanced_accuracy"], 4) for k in METHODS},
            "fold_mean_ba": {k: round(v, 4) for k, v in r["fold_mean_ba"].items()},
            "chosen": [f["choice"] for f in r["folds"]], "audit": r["audit"]}


def parse_seed(query):
    v = parse_qs(query, max_num_fields=4).get("seed", ["0"])[0]
    if len(v) > 6 or not v.isascii() or not v.isdigit():
        raise ValueError("seed must be an integer 0-999999")
    return int(v)


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Fold Audit</title>
<style>
*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui,sans-serif;background:#f6f7f9;color:#14181f;overflow-wrap:anywhere}
.wrap{max-width:68rem;margin:0 auto;padding:1rem}h1{font-size:1.5rem;margin:.2rem 0}h2{font-size:1.1rem;margin:0 0 .5rem}
section{background:#fff;border:1px solid #d5d9e0;border-radius:8px;padding:1rem;margin:1rem 0;min-width:0}
.row{display:flex;flex-wrap:wrap;gap:.6rem;align-items:end}label{display:block;font-weight:600}
input,select,button{font:inherit;min-height:44px;padding:.4rem .7rem;border:1px solid #5b6472;border-radius:6px;background:#fff;max-width:100%}
button{background:#0b4fa8;color:#fff;border-color:#0b4fa8;cursor:pointer}button.alt{background:#fff;color:#0b4fa8}
:focus-visible{outline:3px solid #f2a900;outline-offset:2px}.skip{position:absolute;left:-999px}.skip:focus{left:.5rem;top:.5rem;background:#fff;padding:.4rem}
.scroll{overflow-x:auto;max-width:100%}table{border-collapse:collapse;width:100%;font-size:.92rem}caption{text-align:left;font-weight:600;padding:.2rem 0}
th,td{border-bottom:1px solid #d5d9e0;padding:.35rem .5rem;text-align:left;white-space:nowrap}td.ch{background:#e3efff;font-weight:700}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(10rem,1fr));gap:.5rem;margin:0}dt{font-size:.8rem;color:#454d5a}dd{margin:0;font-weight:700}
#resultSummary{font-weight:600}footer{font-size:.85rem;color:#454d5a;padding:0 0 2rem}
</style></head><body><a class="skip" href="#main">Skip to results</a><div class="wrap">
<header><h1>Fold Audit</h1><p>Duplicate-grouped nested cross-validation on UCI Ionosphere. Descriptive estimates only.</p></header>
<main id="main">
<section aria-labelledby="h1a"><h2 id="h1a">Run</h2><div class="row">
<div><label for="seed">Assignment seed (0-999999)</label><input id="seed" type="number" min="0" max="999999" value="0"></div>
<button id="runSeed" type="button">Run seed</button><button id="demoRun" class="alt" type="button">Demo: run next seed</button>
<button id="exportData" class="alt" type="button">Export JSON</button></div>
<p id="resultSummary" role="status" aria-live="polite">Loading...</p></section>
<section aria-labelledby="h2a"><h2 id="h2a">Data and fold audit</h2><dl id="audit"></dl></section>
<section aria-labelledby="h3a"><h2 id="h3a">Outer folds</h2><div class="scroll" id="foldsWrap"></div></section>
<section aria-labelledby="h4a"><h2 id="h4a">Inner evidence for selected fold</h2><p id="evNote"></p><div class="scroll" id="evWrap"></div></section>
<section aria-labelledby="h5a"><h2 id="h5a">Pooled out-of-fold confusion</h2><div class="scroll" id="confWrap"></div></section>
<section aria-labelledby="h6a"><h2 id="h6a">Error drilldown</h2><div class="row">
<div><label for="em">Method</label><select id="em"><option>tuned</option><option>fixed</option><option>majority</option></select></div>
<div><label for="ef">Fold</label><select id="ef"></select></div></div><p id="errNote" role="status"></p><div class="scroll" id="errWrap"></div></section>
</main><footer>Code MIT, written with Claude. Data: Sigillito et al. 1989, UCI Ionosphere, CC BY 4.0, doi:10.24432/C5W01B.</footer></div>
<script>
const $=i=>document.getElementById(i);let R=null,sel=0;
const f3=v=>v==null?'n/a':v.toFixed(3);
function el(t,x){const e=document.createElement(t);if(x!=null)e.textContent=x;return e}
function tbl(cap,head,rows,mark){const t=el('table');t.append(el('caption',cap));const h=el('thead'),hr=el('tr');
head.forEach(x=>{const th=el('th',x);th.scope='col';hr.append(th)});h.append(hr);t.append(h);const b=el('tbody');
rows.forEach(r=>{const tr=el('tr');r.forEach((x,i)=>{const td=el('td');x instanceof Node?td.append(x):td.textContent=x;if(mark&&mark(r,i))td.className='ch';tr.append(td)});b.append(tr)});t.append(b);return t}
async function load(seed){$('resultSummary').textContent='Computing seed '+seed+' (may take a few seconds)...';
try{const r=await fetch('/api/run?seed='+seed);if(!r.ok)throw new Error('HTTP '+r.status);R=await r.json();sel=0;$('seed').value=seed;render()}
catch(e){$('resultSummary').textContent='Failed: '+e.message}}
function cs(c){return c.method==='tuned'?`tuned F=${c.F}, k=${c.k}`:c.method}
function render(){const m=R.meta,p=R.pooled;
$('resultSummary').textContent=`Seed ${m.seed}: pooled balanced accuracy tuned ${f3(p.tuned.balanced_accuracy)}, fixed all-feature k=${m.fixed_k} ${f3(p.fixed.balanced_accuracy)}, majority ${f3(p.majority.balanced_accuracy)}. ${m.rows} rows in ${m.groups} groups; cross-fold group overlap ${R.audit.overlap_groups}. Descriptive only.`;
const a=$('audit');a.replaceChildren();
[['Rows',m.rows],['Unique groups',m.groups],['Duplicate rows',m.duplicate_rows],['Mixed-label groups',m.mixed_label_groups],['Constant columns',m.constant_columns.join(', ')||'none'],['Classes g/b',m.class_counts.g+'/'+m.class_counts.b],['Cross-fold overlap',R.audit.overlap_groups],['OOF exactly once',R.audit.oof_exactly_once?'yes':'NO']].forEach(([k,v])=>{const d=el('div');d.append(el('dt',k),el('dd',String(v)));a.append(d)});
const rows=R.folds.map(f=>{const b=el('button',f.fold===sel?'Selected':'Select');b.className='alt';b.type='button';b.setAttribute('aria-label','Select fold '+(f.fold+1));b.onclick=()=>{sel=f.fold;render()};
return [b,f.fold+1,f.train_rows+' / '+f.test_rows,f.train_groups+' / '+f.test_groups,cs(f.choice),f3(f.ba.tuned),f3(f.ba.fixed),f3(f.ba.majority)]});
rows.push(['','Mean','','','',f3(R.fold_mean_ba.tuned),f3(R.fold_mean_ba.fixed),f3(R.fold_mean_ba.majority)]);
$('foldsWrap').replaceChildren(tbl('Fold balanced accuracy (descriptive)',['','Fold','Train/test rows','Train/test groups','Chosen (inner)','Tuned','Fixed','Majority'],rows));
const f=R.folds[sel],fg=m.fgrid,kg=m.kgrid;
$('evNote').textContent=`Fold ${sel+1}: mean inner balanced accuracy over ${m.inner} inner folds. Fixed all-feature k=${m.fixed_k}: ${f3(f.inner.fixed.mean_ba)}; majority: ${f3(f.inner.majority.mean_ba)}. Chosen: ${cs(f.choice)} (marked *).`;
const g=fg.map(F=>[ 'F='+F,...kg.map(k=>{const c=f.inner.candidates.find(x=>x.F===F&&x.k===k);const ch=f.choice.method==='tuned'&&f.choice.F===F&&f.choice.k===k;return f3(c.mean_ba)+(ch?' *':'')})]);
$('evWrap').replaceChildren(tbl('Inner mean balanced accuracy by feature count and k',['Features',...kg.map(k=>'k='+k)],g,(r,i)=>r[i].endsWith('*')));
const c=[];['tuned','fixed','majority'].forEach(k=>{const x=p[k].confusion;c.push([k,x.tp,x.fn,x.fp,x.tn,f3(p[k].balanced_accuracy)])});
$('confWrap').replaceChildren(tbl('Positive class g (good)',['Method','TP','FN','FP','TN','Balanced acc.'],c));
const ef=$('ef');const cur=ef.value||'all';ef.replaceChildren();const o0=el('option','All folds');o0.value='all';ef.append(o0);
R.folds.forEach(x=>{const o=el('option','Fold '+(x.fold+1));o.value=x.fold;ef.append(o)});ef.value=cur;errs()}
function errs(){if(!R)return;const k=$('em').value,fl=$('ef').value;
const e=R.oof.filter(o=>o[k]!==o.y&&(fl==='all'||o.fold===+fl));
$('errNote').textContent=`${e.length} misclassified row(s) for ${k}${e.some(o=>o.group_size>1)?'; some belong to duplicate groups':''}.`;
$('errWrap').replaceChildren(tbl('Misclassified rows',['Row','Group','Group size','Fold','True','Predicted'],e.map(o=>[o.row,o.group,o.group_size,o.fold+1,o.y,o[k]])))}
$('em').onchange=errs;$('ef').onchange=errs;
$('runSeed').onclick=()=>{const v=$('seed').value;if(/^\\d{1,6}$/.test(v))load(+v);else $('resultSummary').textContent='Seed must be an integer 0-999999.'};
$('demoRun').onclick=()=>load(((R?R.meta.seed:0)+1)%1000000);
$('exportData').onclick=()=>{if(!R){$('resultSummary').textContent='Nothing to export yet.';return}
const u=URL.createObjectURL(new Blob([JSON.stringify(R,null,1)],{type:'application/json'}));const a=el('a');a.href=u;a.download='fold-audit-seed-'+R.meta.seed+'.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),1000)};
load(0);
</script></body></html>"""

_DATA = None
_RESULTS = OrderedDict()


def get_result(seed):
    global _DATA
    if seed in _RESULTS:
        _RESULTS.move_to_end(seed)
        return _RESULTS[seed]
    if _DATA is None:
        _DATA = load_data()
    body = json.dumps(run(_DATA, seed), separators=(",", ":")).encode()
    _RESULTS[seed] = body
    while len(_RESULTS) > 8:
        _RESULTS.popitem(last=False)
    return body


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if len(self.path) > 200:
            return self._send(414, b"URI too long", "text/plain; charset=utf-8")
        u = urlsplit(self.path)
        if u.path == "/":
            return self._send(200, HTML.encode(), "text/html; charset=utf-8")
        if u.path == "/api/run":
            try:
                seed = parse_seed(u.query)
            except ValueError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            try:
                return self._send(200, get_result(seed), "application/json")
            except Exception:
                return self._send(500, b'{"error":"analysis failed"}', "application/json")
        self._send(404, b"Not found", "text/plain; charset=utf-8")

    def log_message(self, *a):
        pass


def main(argv):
    port = int(argv[1]) if len(argv) > 1 else 8765
    if not 1 <= port <= 65535:
        raise SystemExit("port must be 1-65535")
    srv = HTTPServer(("127.0.0.1", port), Handler)
    print(f"Fold Audit at http://127.0.0.1:{port}/ (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main(sys.argv)
