import argparse
import math
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from joblib import dump, load
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_DIR / "iris.sqlite3"
MODEL_PATH = PROJECT_DIR / "iris_model.joblib"

SCHEMA = """
CREATE TABLE IF NOT EXISTS input_data (
    id INTEGER PRIMARY KEY,
    sepal_length REAL NOT NULL,
    sepal_width REAL NOT NULL,
    petal_length REAL NOT NULL,
    petal_width REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY REFERENCES input_data(id),
    prediction TEXT NOT NULL,
    prediction_timestamp TEXT NOT NULL
);
"""


def setup():
    iris = load_iris()
    x_train, x_batch, y_train, y_batch = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target,
    )

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(x_train, iris.target_names[y_train])
    with TemporaryDirectory(dir=PROJECT_DIR) as temporary_dir:
        temporary_model = Path(temporary_dir) / MODEL_PATH.name
        dump(model, temporary_model)
        temporary_model.replace(MODEL_PATH)

    with closing(sqlite3.connect(DATABASE_PATH, timeout=30)) as connection:
        connection.executescript(SCHEMA)
        with connection:
            connection.executemany(
                """
                INSERT INTO input_data
                    (id, sepal_length, sepal_width, petal_length, petal_width)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO NOTHING
                """,
                [(row_id, *features) for row_id, features in enumerate(x_batch, 1)],
            )

    accuracy = model.score(x_batch, iris.target_names[y_batch])
    print(f"Seeded {len(x_batch)} holdout rows. Holdout accuracy: {accuracy:.2%}.")


def predict_batch():
    if not DATABASE_PATH.is_file() or not MODEL_PATH.is_file():
        raise SystemExit("Run python pipeline.py setup first.")

    model = load(MODEL_PATH)

    with closing(sqlite3.connect(DATABASE_PATH, timeout=30)) as connection:
        with connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """
                SELECT i.id, i.sepal_length, i.sepal_width,
                       i.petal_length, i.petal_width
                FROM input_data AS i
                LEFT JOIN predictions AS p ON p.id = i.id
                WHERE p.id IS NULL
                ORDER BY i.id
                """
            ).fetchall()

            if not rows:
                return 0

            labels = model.predict([row[1:] for row in rows])
            timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            connection.executemany(
                """
                INSERT INTO predictions (id, prediction, prediction_timestamp)
                VALUES (?, ?, ?)
                """,
                [(row[0], str(label), timestamp) for row, label in zip(rows, labels)],
            )

    return len(rows)


def run_batch():
    count = predict_batch()
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[{timestamp}] Predictions written: {count}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run the Iris batch prediction pipeline.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="Train the model and seed the SQLite database.")
    commands.add_parser("predict", help="Run one batch now.")
    scheduler = commands.add_parser("schedule", help="Run batches periodically.")
    scheduler.add_argument("--interval-minutes", type=float, default=5.0)
    args = parser.parse_args()

    if args.command == "setup":
        setup()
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
