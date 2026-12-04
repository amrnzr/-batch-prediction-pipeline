# Practical Task 7 — Batch Prediction Pipeline

This project predicts customer churn in batches using the
[IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).
It reads customer records from SQLite and writes the predictions back to the same database.

## Set up and run

Use Python 3.11 or newer.

```bash
python -m pip install -r requirements.txt
python pipeline.py setup
python pipeline.py predict
```

Setup downloads the 7,043-row IBM CSV. To use a local copy, run
`python pipeline.py setup --csv path/to/Telco-Customer-Churn.csv`.

The pipeline uses the same 18 features and Gradient Boosting model type as
[Practical Task 6](https://github.com/amrnzr/ml-fastapi-docker) and
[SIS 3](https://github.com/amrnzr/sis3-ml-system). The customer ID is the database
key. Training uses 5,634 rows from a stratified split and saves the trained model
and preprocessing to `telco_model.joblib`. Missing `TotalCharges` values are
filled using the training median. Setup inserts the feature values of the
1,409 held-out customers into `telco.sqlite3`. The holdout accuracy is 80.20%
and the ROC-AUC is 0.8433.

On a fresh database, the first batch writes 1,409 predictions. Subsequent
batches process only customers whose IDs have no saved prediction.

## Schedule batches

```bash
python pipeline.py schedule
```

The first batch runs immediately. Further batches run every five minutes while
the scheduler is running. Press Ctrl+C to stop. For a quick demonstration,
`python pipeline.py schedule --interval-minutes 0.05` runs every three seconds.

## Inspect the database

| Table | Columns |
| --- | --- |
| `input_data` | `id` (IBM customer ID) and one column for each of the 18 model features |
| `predictions` | `id` (same customer ID), `prediction` (1 for churn, 0 for stay), `prediction_timestamp` (UTC) |

```sql
SELECT id, prediction, prediction_timestamp
FROM predictions
ORDER BY prediction_timestamp DESC, id
LIMIT 10;
```
