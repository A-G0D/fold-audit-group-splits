# Reproducibility audit (verify.py)

Extends the existing `lab.py` nested-CV audit to three datasets. It imports `lab.Data`, `lab.run` and `lab.load_data` unchanged and adds only dataset loading, checks, summaries and a local dashboard.

## Setup and usage

Place `verify.py`, `test_verify.py`, `lab.py`, `ionosphere.data`, `sonar.all-data` and `data_banknote_authentication.txt` in one directory. Python 3.11, stdlib only.

    python3 verify.py 8765        # open http://127.0.0.1:8765/
    python3 test_verify.py        # unit tests

The server binds to 127.0.0.1, serves only the built-in page and two JSON routes (`/api/run?dataset=ionosphere|sonar|banknote`, `/api/benchmark`), and never serves files. Paths over 200 characters are rejected, only whitelisted dataset names are accepted, and nothing is written. The dashboard runs one chosen dataset on demand; results are cached in memory. "Export JSON" saves the current summary through a browser Blob download. In Python, `verify.benchmark()` returns a compact JSON-serializable summary of all three datasets, and `verify.analyze(name)` returns the full summary for one.

## Methodology

- Seeds 0, 1, 2; 3 outer folds, 3 inner folds; `kgrid=(1,5,9)`; the fixed baseline is `lab.FIXED_K=5` using all features. Feature grids: Ionosphere (34 features) `(4,10,20)`, Sonar (60) `(5,15,30)`, Banknote (4) `(1,2,4)`.
- Rows with identical feature vectors form one group, so a group never straddles a train/test boundary (`lab.run` enforces this).
- `verify_run` re-checks each run independently: OOF rows are exactly 1..n once each, every OOF record matches the data, each group appears in exactly one outer fold, and fold sizes sum to n.
- Reported per dataset: pooled BA for tuned, fixed and majority per seed, with mean and min-max over seeds; tuned minus fixed and tuned minus majority; fold BA min, max and population sd over the 9 outer folds; the count of chosen configurations over those 9 folds (modal choice and share).
- The 3 seeds re-partition the same rows, so they are not independent. Ranges are descriptive, not confidence intervals, and nothing here claims significance.

## Datasets and label mapping

- Ionosphere: `g` is `lab.POS`, `b` is `lab.NEG` (as in `lab.py`).
- Sonar (208 rows, 60 features): `M` is POS, `R` is NEG. The choice of positive class is arbitrary and affects only labels, not BA.
- Banknote (1372 rows, 4 features): `1` is POS, `0` is NEG.

**Banknote subset.** To bound CPU, the audit uses 150 rows per class. Within each class, rows are ordered by SHA-256 of `banknote-v1:<line index>:<line text>` and the first 150 are kept, then restored to file order. Selection happens before duplicate grouping and uses only file text and the class label (needed for stratification), never model outcomes. Caveats: the 150/150 balance differs from the full file's class ratio, so BA and the majority baseline are not comparable to full-data results. The hash order is pseudo-random but not a documented RNG, so a different salt would give a different subset. Duplicate groups are formed after subsampling, so duplicate counts describe the subset.

## Replicating the exact digest

Each dataset's `oof_digest` is SHA-256 over canonical JSON (`sort_keys=True`, separators `(",",":")`, ASCII) of: dataset name, seeds, feature and k grids, outer/inner counts, SHA-256 of the raw file bytes, selection info, and the full OOF records (row, group, group_size, fold, y and the three predictions) for each seed. No timings are included. To reproduce:

    shasum -a 256 sonar.all-data
    python3 -c "import verify; a=verify.analyze('sonar'); print(a['raw_sha256'], a['oof_digest'])"

You should get the same digest on every run with the same files and the same `lab.py`. I have not run this code, so no reference digests are published here. Digests change if the raw files, `lab.py` or the configuration change. Floating-point ties in neighbor sorting could in principle differ across platforms; compare digests across machines to find out.

## Failure modes

- A missing or altered data file gives HTTP 500 ("analysis failed") or an exception from `verify.analyze`; a changed file changes `raw_sha256` and the digest.
- Unexpected row widths or labels raise `ValueError`; a violated group or coverage invariant raises `lab.AuditError`.
- Runtime is a few seconds to tens of seconds per dataset on CPU depending on the machine, and the page waits during the first run. Later runs of the same dataset use the cache until the server restarts.
- Tuning is among 3 to 9 candidates (the grids above), with small inner folds, so inner choices are noisy; check the stability counts.

## Testing status

`test_verify.py` covers a duplicate-bearing toy set (boundaries, OOF coverage, reproducibility, tamper detection), the Banknote subset and digest stability, the HTTP routes, and `benchmark` serializability. It was written without being executed here; run it yourself before relying on it. Ionosphere and Sonar full runs are not in the tests, to keep them fast.

## License and attribution

Code: MIT License, Copyright (c) 2026 the Fold Audit authors. Permission is granted, free of charge, to use, copy, modify, merge, publish, distribute, sublicense and sell copies, provided this notice is kept; the software is provided "as is", without warranty. Written with Claude (Anthropic).

Data, all CC BY 4.0 (UCI Machine Learning Repository):
- Ionosphere: Sigillito, V. et al. (1989), doi:10.24432/C5W01B.
- Connectionist Bench (Sonar, Mines vs. Rocks): Sejnowski, T. and Gorman, R., doi:10.24432/C5T01Q.
- Banknote Authentication: Lohweg, V., doi:10.24432/C55P57. The audit uses a derived 300-row subset as described above.
