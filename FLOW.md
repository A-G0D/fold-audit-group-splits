# Flow: byte-budget training lab

Flow joins two earlier pieces: Fold Audit's duplicate-group splitting (`lab.assign`, `lab.check_disjoint`, `lab.fit_rank`) and a byte-budget model comparison. It imports `lab` and `verify` unchanged and uses `verify.load` for all three datasets.

Authorship: written with Claude (Anthropic). License: MIT, Copyright (c) 2026 the Fold Audit authors. Permission is granted, free of charge, to use, copy, modify, merge, publish, distribute, sublicense and sell copies of this software, provided this notice is included. The software is provided "as is", without warranty of any kind.

## Data attribution
Sources are the UCI Machine Learning Repository, and each dataset is credited as CC BY 4.0 in the earlier modules.
- Ionosphere: Sigillito et al., doi:10.24432/C5W01B.
- Sonar: Sejnowski and Gorman, doi:10.24432/C5T01Q.
- Banknote Authentication: Lohweg, doi:10.24432/C55P57. The bundled file is a **300-row subset** (150 per class). Rows are chosen by SHA-256 ordering of index and line text, not random sampling. It is not the full 1372-row dataset.

## Methodology
1. Duplicate feature rows form groups. `lab.assign` deals groups into 5 folds using a salt: folds 0-2 are fit, fold 3 validation, fold 4 test. Disjointness is checked with `lab.check_disjoint` for every pair of parts. Each part must also contain both classes, and the parts must cover every row once.
2. On fit rows only: `lab.fit_rank` gives means, standard deviations and feature order. Class-balanced L2 logistic regression is trained by full-batch gradient descent, with no external libraries.
3. Candidates are the top-F features for F in {1,2,4,8,16,32,p} (those that are at most p). Each F gives an int8 sparse artifact. F=p also gives a full float32 dense artifact.
4. Binary layout, little-endian, magic `FLW1`, then kind, p and m.
   - float32: intercept, mean[p], sd[p], weight[p], total 13+12p bytes.
   - int8: float32 scale, intercept, uint16 indices[m], mean[m], sd[m], int8 weights[m], total 17+11m bytes.
   Scaler, indices, intercept and scale are all serialized.
5. Every metric comes from predictions of the **decoded** artifact. The winner is the highest validation balanced accuracy among artifacts within the byte budget. Ties go to fewer bytes. The test set is used only to report.
6. OOF: 3 grouped folds over fit+validation rows retrain the selected spec. Because that spec was chosen on validation rows, this OOF figure is not a nested estimate.
7. Export is a JSON document with the base64 artifact and its SHA-256, the source fingerprint (raw-file hash, Banknote subset hash), the split (salt, counts, per-row `f`/`v`/`t` assignment string), the candidate table and the metrics.
8. Replay: `#replayFile` sends the file (max 64 KiB) to `POST /api/replay`. The server retrains from scratch without its cache, canonicalizes both documents and compares them. Any difference returns HTTP 422 with the differing top-level keys. No pickle is used.

## Failure modes
- Budget below the smallest artifact (28 B, one feature) returns `status: "rejected"` with no model.
- Replay compares exact float results. A different Python build, libm or CPU could change last digits and cause a false rejection. Same-machine runs are deterministic by construction.
- Replay detects edits to a document, not a document forged by someone running this code. It proves reproducibility, not provenance.
- Small test parts (tens to roughly a hundred rows) give noisy balanced accuracy. One split gives no confidence interval and no significance claim.
- Duplicates are detected by identical feature rows only. Near-duplicates can still leak.
- Training uses fixed hyperparameters (120 epochs, learning rate 1.0, L2 0.01) that were not tuned. Poor convergence is possible on some datasets.
- The server is single-threaded, so a replay blocks other requests while it retrains. It binds to 127.0.0.1 and serves only `/`, `/api/run` and `/api/replay`, never files.

## Usage
- `python3 flow.py 8765`, then open http://127.0.0.1:8765/. Choose a dataset and byte budget, click "Run demo scenario" to step through four examples, use "Export JSON" to download, and pick that file in "Replay exported JSON" to verify.
- `python3 -c "import flow; print(flow.benchmark())"` gives compact metrics.
- `python3 -m unittest test_flow`

## Testing status
The tests cover group leakage, artifact roundtrip and corruption, budget rejection, decoded-metric recomputation, replay, tampering and HTTP bounds. They were written together with the code and **have not been executed by the author**, so no pass result or runtime is claimed. The code also assumes `lab.py` and `verify.py` match the excerpts provided, and the `lab.py` and `verify.py` HTML pages were not shown. Run the tests yourself before relying on any of this.
