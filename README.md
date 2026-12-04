# Practical Task 7 — Batch Prediction Pipeline

This project classifies Iris flowers using four measurements. A Python scheduler runs
the prediction batch every five minutes and saves the results in SQLite.

## Run the pipeline

Use Python 3.11 or newer. From the repository directory, install dependencies,
train the model, and run the first batch.

```bash
python -m pip install -r requirements.txt
python pipeline.py setup
python pipeline.py predict
```

Setup uses the 150-row Iris dataset bundled with scikit-learn. It fits a logistic
regression model with standardized features on 120 rows, saves
`iris_model.joblib`, and inserts the 30 holdout feature rows into `iris.sqlite3`.
The holdout accuracy for the fixed split is 93.33%.

## Schedule predictions

```bash
python pipeline.py schedule
```

The scheduler runs its first batch immediately and repeats every five minutes
while the process stays open. Press Ctrl+C to stop it. To see multiple runs
quickly, use `python pipeline.py schedule --interval-minutes 0.05` for a
three-second interval.

Each batch loads the saved model and reads rows that do not yet have a
prediction. The first run on a fresh database writes 30 rows. A repeat run
writes zero unless more rows have been inserted into `input_data`.

## SQLite tables

| Table | Columns |
| --- | --- |
| `input_data` | `id`, `sepal_length`, `sepal_width`, `petal_length`, `petal_width` |
| `predictions` | `id` (matches the input row), `prediction` (species name), `prediction_timestamp` (UTC) |

Run this query in a SQLite client to inspect the saved results.

```sql
SELECT id, prediction, prediction_timestamp
FROM predictions
ORDER BY id
LIMIT 10;
```
