# Run 20261218T104453Z_5ed74f5

Hypothesis: lightgbm direct multi-horizon beats persistence and climatology at 3-24 h on the test split.

Model: `lightgbm` · horizons [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24] · targets ['cloud_cover'] · 136 features.
Splits: `{"train": "1939-12-31T16:00:00+00:00 .. 2021-12-23T23:00:00+00:00", "val": "2022-01-01T00:00:00+00:00 .. 2023-12-23T23:00:00+00:00", "test": "2024-01-01T00:00:00+00:00 .. 2026-12-05T15:00:00+00:00"}`.

Validation selected early-stopping rounds (and the optional search); the test split was evaluated once. Do not tune on test.

Next: `python -m cloudcast evaluate --site kalimantan_0.18N_117.45E --run 20261218T104453Z_5ed74f5` and review `comparison.md`.
