# Fold Audit

Interactive, duplicate-grouped nested cross-validation on the UCI Ionosphere data (351 rows, 34 numeric features, class g/b). Single-file stdlib Python 3.11 server bound to 127.0.0.1.

## Usage

Place `ionosphere.data` (headerless CSV) beside `lab.py`, then:

    python3 lab.py 8765        # open http://127.0.0.1:8765/
    python3 -m unittest -v test_lab

The port is positional (default 8765). The page offers a seed input, "Demo: run next seed" (`demoRun`, recomputes with a new deterministic partition and rewrites `resultSummary`), and "Export JSON" (`exportData`, a browser Blob download). The first run takes a few seconds in pure Python; up to 8 results are cached per process. `lab.benchmark()` returns a compact JSON-serializable dict (time, pooled and fold-mean balanced accuracy, chosen configs, audit flags).

## Methodology

- **Grouping**: rows with identical feature vectors form one group. The code reports actual row, group, duplicate, mixed-label and constant-column counts (the task brief expects 350 unique vectors and one constant column; verify in the Data audit panel). Groups are never split across folds.
- **Folds**: groups are sorted by (group label, SHA-256 of seed plus feature vector) and dealt round-robin: 5 outer folds, and 3 inner folds built from the outer-training groups only. Class balance is approximate (per-class fold counts differ by at most one group). Stratification uses labels, so the partition depends on labels, but for a given partition no label outside a fold's training rows enters its inner choice.
- **Preprocessing**: per training scope, features are z-scored with training mean/SD (constant columns map to 0) and ranked by absolute standardized difference of class means.
- **KNN**: Euclidean distance on the top-F ranked features, odd k, ties broken by training-row order. Per validation row, distances are accumulated feature by feature and sorted once per F; the neighbor labels are reused for every k and cached per scope.
- **Selection** (inner mean balanced accuracy): candidates are F in {3,5,8,12,20,33} by k in {1,3,5,9,15}, the prespecified fixed all-feature KNN (all 34 columns, k=5), and the majority class. Majority is the default; fixed replaces it only on strictly higher inner score; the best tuned pair replaces that only on strictly higher score. Ties among tuned pairs prefer smaller F, then smaller k.
- **Outputs**: out-of-fold predictions for tuned, fixed and majority methods; confusion counts (g positive); fold-level and pooled balanced accuracy; inner evidence grid; error drilldown. Fixed and majority outer scores are comparisons, not used for selection.

## Failure modes and limits

- Fail closed: any group crossing a train/test boundary, or OOF coverage other than exactly once per row, raises `AuditError` (HTTP 500 "analysis failed").
- Results come from one partition per seed. Fold scores are small-sample and correlated; there are no confidence intervals or significance tests, and differences between methods should not be read as established. Different seeds can change the chosen configuration.
- Near-duplicates (not exact) are not grouped and may leak. Mixed-label duplicate groups are labeled by majority for stratification only.
- If a fold lacks a class, balanced accuracy uses the defined recalls only.
- Selecting among 30 candidates on small inner folds is noisy; the nested outer score is intended to reflect that, but still carries variance.
- Server: GET only, query strings under 200 chars, seed 0-999999, no file serving, no writes. Computation blocks the single-threaded server.

## Testing status

`test_lab.py` covers grouping, deterministic balanced assignment, overlap fail-closed, group isolation, OOF exactly once, inner selection unchanged when outside-train rows are altered, cache reuse, metrics, seed parsing and page ids, on a small synthetic dataset. These tests were written but not executed when this document was produced; run them yourself. They do not exercise the real data file or browser behavior, and layout at 390px was not tested in a browser.

## License and attribution

Code: MIT License, Copyright (c) 2026 the Fold Audit authors; implementation and documentation written with Claude (Anthropic).

Data: Sigillito, V. G., Wing, S. P., Hutton, L. V., Baker, K. B. (1989), Ionosphere, UCI Machine Learning Repository, CC BY 4.0, doi:10.24432/C5W01B. The data file is not reproduced here; supply it beside `lab.py`.
