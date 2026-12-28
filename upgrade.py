"""Input hardening for flow.py replay. Written with Claude (Anthropic). Stdlib only.

Pure functions: no I/O except reading the given stream, no imports of flow/lab/verify
(callbacks are passed in). Checks run cheapest first, and nothing trains unless all pass.
"""
import base64, binascii, hashlib, json, math, re

VERSION, MAXB, MAXDEPTH, MAXNODES = "flow-1", 65536, 8, 6000
TOP = ("version", "dataset", "budget", "source", "split", "candidates", "status", "model", "metrics")
HEX = re.compile(r"[0-9a-f]{64}\Z")


class Reject(ValueError):
    pass


def _pairs(p):
    d = {}
    for k, v in p:
        if k in d:
            raise Reject("duplicate JSON key")
        d[k] = v
    return d


def _const(s):
    raise Reject("nonfinite number")


def _float(s):
    v = float(s)
    if not math.isfinite(v):
        raise Reject("number overflow")
    return v


def _int(s):
    if len(s) > 18:
        raise Reject("integer too large")
    return int(s)


def _depth(raw):
    d = m = 0
    s = esc = False
    for c in raw:
        if s:
            esc, s = (False, True) if esc else (c == 92, c != 34 or False) if c != 34 else (False, False)
        elif c == 34:
            s = True
        elif c in b"[{":
            d += 1
            m = max(m, d)
            if m > MAXDEPTH:
                raise Reject("structure too deep")
        elif c in b"]}":
            d -= 1


def parse(raw):
    if type(raw) is not bytes or not 0 < len(raw) <= MAXB:
        raise Reject(f"body must be 1..{MAXB} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise Reject("body is not valid UTF-8")
    _depth(raw)
    try:
        doc = json.loads(text, object_pairs_hook=_pairs, parse_constant=_const,
                         parse_float=_float, parse_int=_int)
    except Reject:
        raise
    except (ValueError, RecursionError):
        raise Reject("malformed JSON")
    todo, n = [doc], 0
    while todo:
        v = todo.pop()
        n += 1
        if n > MAXNODES:
            raise Reject("too many JSON values")
        if isinstance(v, dict):
            todo.extend(v.values())
        elif isinstance(v, list):
            todo.extend(v)
    return doc


def _i(v, lo, hi, what):
    if type(v) is not int or not lo <= v <= hi:
        raise Reject(f"{what} must be an integer {lo}..{hi}")
    return v


def _r(v, what):
    if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1:
        raise Reject(f"{what} must be a finite number in 0..1")


def _d(v, keys, what):
    if type(v) is not dict or set(v) != set(keys):
        raise Reject(f"bad {what} structure")
    return v


def validate(doc, specs, decode, bmax):
    """Schema check for flow-1 records exactly as run() emits them. Returns (dataset, budget)."""
    if type(doc) is not dict or not set(TOP) <= set(doc) <= set(TOP) | {"reason"}:
        raise Reject("unknown or missing top-level keys")
    if type(doc["version"]) is not str or doc["version"] != VERSION:
        raise Reject("unsupported version")
    name = doc["dataset"]
    if type(name) is not str or name not in specs:
        raise Reject("dataset not in allowlist")
    bd = _i(doc["budget"], 0, bmax, "budget")
    s = _d(doc["source"], ("raw_sha256", "selection", "rows", "groups", "features"), "source")
    if type(s["raw_sha256"]) is not str or not HEX.match(s["raw_sha256"]):
        raise Reject("bad source hash")
    for k in ("rows", "groups", "features"):
        _i(s[k], 1, 10**6, k)
    p = _d(doc["split"], ("salt", "fold_roles", "disjoint", "assignment", "rows", "groups"), "split")
    a = p["assignment"]
    if (type(a) is not str or not 0 < len(a) <= 20000 or set(a) - set("fvt")
            or p["disjoint"] is not True or type(p["salt"]) is not str):
        raise Reject("bad split")
    for k in ("rows", "groups"):
        _d(p[k], "fvt", "split." + k)
        for r in "fvt":
            _i(p[k][r], 1, 10**6, "split count")
    if sum(p["rows"].values()) != len(a):
        raise Reject("split rows disagree with assignment")
    c = doc["candidates"]
    if type(c) is not list or not 1 <= len(c) <= 16:
        raise Reject("bad candidates")
    for x in c:
        _d(x, ("kind", "F", "bytes", "val_ba", "fits"), "candidate")
        if x["kind"] not in ("f32", "int8") or type(x["fits"]) is not bool:
            raise Reject("bad candidate")
        _i(x["F"], 1, s["features"], "F")
        _i(x["bytes"], 1, 10**5, "bytes")
        _r(x["val_ba"], "val_ba")
        if x["fits"] != (x["bytes"] <= bd):
            raise Reject("candidate fits flag contradicts budget")
    st, m, mt = doc["status"], doc["model"], doc["metrics"]
    if st == "rejected":
        if (m is not None or mt is not None or any(x["fits"] for x in c)
                or type(doc.get("reason")) is not str or len(doc["reason"]) > 300):
            raise Reject("bad rejected record")
        return name, bd
    if st != "ok" or "reason" in doc:
        raise Reject("bad status")
    _d(m, ("kind", "F", "bytes", "sha256", "b64"), "model")
    _d(mt, ("validation_ba", "test_ba", "test_confusion", "oof_ba", "oof_folds", "oof_note"), "metrics")
    for k in ("validation_ba", "test_ba", "oof_ba"):
        _r(mt[k], k)
    _i(mt["oof_folds"], 1, 10, "oof_folds")
    if (type(mt["test_confusion"]) not in (list, dict) or type(mt["oof_note"]) is not str
            or len(mt["oof_note"]) > 500):
        raise Reject("bad metrics")
    if not any(x["fits"] and (x["kind"], x["F"], x["bytes"]) == (m["kind"], m["F"], m["bytes"]) for x in c):
        raise Reject("model is not a fitting candidate")
    if type(m["b64"]) is not str or len(m["b64"]) > 4000 or type(m["sha256"]) is not str:
        raise Reject("bad model encoding")
    try:
        blob = base64.b64decode(m["b64"].encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError):
        raise Reject("model is not strict base64")
    if len(blob) != m["bytes"] or hashlib.sha256(blob).hexdigest() != m["sha256"]:
        raise Reject("model bytes or hash mismatch")
    d = decode(blob)
    if d["p"] != s["features"] or len(d["idx"]) != m["F"]:
        raise Reject("model shape disagrees with record")
    return name, bd


def _norm(x):
    return json.loads(json.dumps(x))


def lineage(name, load, split, salt, roles):
    """Current local source and grouped split, in the shape run() records them."""
    data, raw, info = load(name)
    part, asg = split(data)
    src = {"raw_sha256": raw, "selection": info, "rows": data.n, "groups": data.ngroups,
           "features": data.p}
    spl = {"salt": salt, "fold_roles": roles, "disjoint": True, "assignment": asg,
           "rows": {r: len(v) for r, v in part.items()},
           "groups": {r: len({data.key[i] for i in v}) for r, v in part.items()}}
    return _norm(src), _norm(spl)


def _same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(_same, a, b))
    return a == b


def check_lineage(doc, cur):
    sd = [k for k in sorted(set(doc["source"]) | set(cur[0])) if not _same(doc["source"].get(k), cur[0].get(k))]
    pd = [k for k in sorted(set(doc["split"]) | set(cur[1])) if not _same(doc["split"].get(k), cur[1].get(k))]
    msg = ("source " + ("matches current local data" if not sd else "differs in " + ", ".join(sd))
           + "; split " + ("matches current grouped split" if not pd else "differs in " + ", ".join(pd))
           + ". Consistency check only, not proof of origin.")
    return {"source_match": not sd, "split_match": not pd, "source_diff": sd, "split_diff": pd, "summary": msg}


def handle(headers, rfile, replay_fn, lineage_fn, specs, decode, bmax):
    """Returns (http_code, json_obj). Training (replay_fn) runs only after every check passes."""
    def err(c, m):
        return c, {"ok": False, "error": m}
    if headers.get("Transfer-Encoding"):
        return err(400, "chunked bodies are not supported")
    cl = headers.get("Content-Length", "")
    if not (cl.isascii() and cl.isdigit() and len(cl) <= 8):
        return err(411, "Content-Length required")
    if not 0 < int(cl) <= MAXB:
        return err(413, f"body must be 1..{MAXB} bytes")
    if headers.get_content_type() != "application/json":
        return err(415, "Content-Type must be application/json")
    try:
        raw = rfile.read(int(cl))
    except OSError:
        return err(408, "body read timed out")
    if len(raw) != int(cl):
        return err(400, "truncated body")
    try:
        doc = parse(raw)
        name, _ = validate(doc, specs, decode, bmax)
        lin = check_lineage(doc, lineage_fn(name))
        if not (lin["source_match"] and lin["split_match"]):
            bad = [k for k, f in (("source", "source_match"), ("split", "split_match")) if not lin[f]]
            return 422, {"ok": False, "error": "lineage mismatch: " + lin["summary"], "mismatch": bad,
                         "lineage": lin}
        r = replay_fn(doc)
        return (200 if r["ok"] else 422), {**r, "lineage": lin}
    except ValueError as e:
        return err(400, str(e))
    except Exception:
        return err(500, "internal error")
