# Replay hardening (upgrade.py)

Written with Claude (Anthropic). Python stdlib only. The module does no writes, subprocess or network calls and never opens paths. Only the request body is read.

## Integrate
Run `python3 -m unittest test_upgrade test_flow`.

## What `POST /api/replay` now checks, in order
1. Headers: Content-Length must be ASCII digits and 1..64 KiB. Transfer-Encoding (chunked) is refused, and Content-Type must be `application/json`. A truncated body is refused. Codes: 411, 413, 415, 400, 408.
2. Body: strict UTF-8, nesting depth at most 8, at most 6000 values, no duplicate keys at any level, no NaN/Infinity, no float overflow, integers of 18 digits or fewer.
3. Schema: exact key sets, `flow-1` only, dataset allowlist, `bool` is never accepted as `int`, and the budget is 0..BMAX. The candidates `fits` flags must match the budget. The model must be one of the fitting candidates, with strict base64, and its length, SHA-256 and decoded shape must agree with the record. Rejected-budget records are accepted in their existing shape.
4. Lineage: the record's `source` and `split` are compared with the current local dataset and grouped split (type-strict). A mismatch returns 422 with `lineage` details, and no training runs.
5. Only then does `flow.replay` run, a fresh retrain with full canonical equality as before. Responses gain a `lineage` summary.

Existing exports stay valid because the record format is unchanged. The UI adds a source/split status line (hash prefix, rows, groups, f/v/t rows) and shows the lineage summary after replay.

## Limitations
- Lineage compares a record only with this machine's current data. It does not establish who produced the record, so it makes no authenticity claim.
- A record passes only if every field equals a fresh run. Library or float differences across platforms can cause a mismatch.
- The lineage check loads data and splits before replay, which is cheaper than training but not free.
- The old `do_POST` body remains as dead `_legacy_post`.
- Content-Type is now enforced, so clients must send `application/json`. The bundled page does.
