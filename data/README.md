# Data

* `samples/fleet_snapshot.csv`: the default dataset for runs. It holds the first 20 engines of NASA's C-MAPSS FD001 test set: 2,435 rows, one per engine per operating cycle. Each engine's history stops before failure.
* `samples/fleet_snapshot.md`: the short description of that dataset that agents are given.
* `eval/fleet_snapshot_rul.csv`: NASA's true remaining useful life for those 20 engines. Agents never see this file; the evaluation scores answers against it.
* `samples/fd001_train_5engines.csv`: engines 1 to 5 of the FD001 *training* set (run to failure), used by the offline tests.

Rebuild everything from NASA's archive (about 12 MB, checked by SHA-256) with:

```
uv run python scripts/fetch_cmapss.py
```

The download is cached in `data/raw/`, which git ignores.
