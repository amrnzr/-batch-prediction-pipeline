import argparse
import math
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from joblib import dump, load
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_DIR / "telco.sqlite3"
MODEL_PATH = PROJECT_DIR / "telco_model.joblib"
DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "1fd6fd70906479be1712e64cfc0ea89f58466629/data/Telco-Customer-Churn.csv"
)

NUMERIC_FEATURES = ("tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL_FEATURES = (
    "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
)
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
FEATURE_COLUMNS = ", ".join(FEATURES)
INPUT_COLUMNS = ", ".join(
    ["tenure INTEGER NOT NULL", "MonthlyCharges REAL NOT NULL", "TotalCharges REAL"]
    + [f"{feature} TEXT NOT NULL" for feature in CATEGORICAL_FEATURES]
)
INPUT_PLACEHOLDERS = ", ".join("?" for _ in range(len(FEATURES) + 1))

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS input_data (
    id TEXT PRIMARY KEY NOT NULL,
    {INPUT_COLUMNS}
);

CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY NOT NULL REFERENCES input_data(id),
    prediction INTEGER NOT NULL CHECK (prediction IN (0, 1)),
    prediction_timestamp TEXT NOT NULL
);
"""


def setup(csv_path):
    data = pd.read_csv(csv_path or DATASET_URL).set_index("customerID")
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["SeniorCitizen"] = data["SeniorCitizen"].map({0: "No", 1: "Yes"})
    features = data.loc[:, list(FEATURES)]
    target = data["Churn"].map({"No": 0, "Yes": 1})
    x_train, x_batch, y_train, y_batch = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )

    numerics = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    preprocess = ColumnTransformer([
        ("numeric", numerics, list(NUMERIC_FEATURES)),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FEATURES)),
    ])
    model = make_pipeline(preprocess, GradientBoostingClassifier(random_state=42))
    model.fit(x_train, y_train)
    accuracy = accuracy_score(y_batch, model.predict(x_batch))
    auc = roc_auc_score(y_batch, model.predict_proba(x_batch)[:, 1])

    with TemporaryDirectory(dir=PROJECT_DIR) as temporary_dir:
        temporary_model = Path(temporary_dir) / MODEL_PATH.name
        dump(model, temporary_model)
        temporary_model.replace(MODEL_PATH)

    with closing(sqlite3.connect(DATABASE_PATH, timeout=30)) as connection:
        connection.executescript(SCHEMA)
        with connection:
            connection.executemany(
                f"""
                INSERT INTO input_data (id, {FEATURE_COLUMNS})
                VALUES ({INPUT_PLACEHOLDERS})
                ON CONFLICT(id) DO NOTHING
                """,
                x_batch.itertuples(name=None),
            )

    print(f"Training rows: {len(x_train):,}. Batch rows: {len(x_batch):,}.")
    print(f"Holdout accuracy: {accuracy:.2%}. ROC-AUC: {auc:.4f}.")


def predict_batch():
    if not DATABASE_PATH.is_file() or not MODEL_PATH.is_file():
        raise SystemExit("Run python pipeline.py setup first.")

    model = load(MODEL_PATH)
    qualified_features = ", ".join(f"i.{feature}" for feature in FEATURES)

    with closing(sqlite3.connect(DATABASE_PATH, timeout=30)) as connection:
        with connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"""
                SELECT i.id, {qualified_features}
                FROM input_data AS i
                LEFT JOIN predictions AS p ON p.id = i.id
                WHERE p.id IS NULL
                ORDER BY i.id
                """
            ).fetchall()

            if not rows:
                return 0

            features = pd.DataFrame([row[1:] for row in rows], columns=FEATURES)
            predictions = model.predict(features)
            timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            connection.executemany(
                "INSERT INTO predictions VALUES (?, ?, ?)",
                [(row[0], int(prediction), timestamp) for row, prediction in zip(rows, predictions)],
            )

    return len(rows)


def run_batch():
    count = predict_batch()
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[{timestamp}] Predictions written: {count}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run the Telco churn batch prediction pipeline.")
    commands = parser.add_subparsers(dest="command", required=True)
    setup_command = commands.add_parser("setup", help="Train the model and seed the SQLite database.")
    setup_command.add_argument("--csv", type=Path, help="Path to a local copy of the IBM dataset.")
    commands.add_parser("predict", help="Run one batch now.")
    scheduler = commands.add_parser("schedule", help="Run batches periodically.")
    scheduler.add_argument("--interval-minutes", type=float, default=5.0)
    args = parser.parse_args()

    if args.command == "setup":
        setup(args.csv)
    elif args.command == "predict":
        run_batch()
    else:
        interval = args.interval_minutes * 60
        if not math.isfinite(interval) or interval <= 0:
            scheduler.error("--interval-minutes must be positive and finite.")

        try:
            while True:
                started_at = time.monotonic()
                run_batch()
                time.sleep(max(0, interval - (time.monotonic() - started_at)))
        except KeyboardInterrupt:
            print("\nScheduler stopped.")


if __name__ == "__main__":
    main()
