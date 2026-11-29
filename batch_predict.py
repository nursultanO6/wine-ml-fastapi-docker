"""Read unprocessed wine measurements, predict their classes, and save results."""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.datasets import load_wine
from prediction_store import DB_PATH, FEATURE_COLUMNS, database_connection, initialize_database


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_DIR / "model.joblib"))
INTERVAL_SECONDS = 300


def seed_demo_data_if_empty(connection: sqlite3.Connection) -> int:
    """Populate the input table with the public Wine dataset on first run."""
    count = connection.execute("SELECT COUNT(*) FROM input_data").fetchone()[0]
    if count:
        return 0

    wine = load_wine()
    column_names = ", ".join(f'"{column}"' for column in FEATURE_COLUMNS)
    placeholders = ", ".join("?" for _ in FEATURE_COLUMNS)
    connection.executemany(
        f"INSERT INTO input_data ({column_names}) VALUES ({placeholders})",
        wine.data.tolist(),
    )
    connection.commit()
    return len(wine.data)


def run_batch(connection: sqlite3.Connection, model_artifact: dict) -> int:
    """Predict each input row once and commit the results as one transaction."""
    quoted_columns = ", ".join(f'i."{column}"' for column in FEATURE_COLUMNS)
    rows = connection.execute(
        f"""
        SELECT i.id, {quoted_columns}
        FROM input_data AS i
        LEFT JOIN predictions AS p ON p.input_data_id = i.id
        WHERE p.id IS NULL
        ORDER BY i.id
        """
    ).fetchall()

    if not rows:
        return 0

    feature_values = [[row[column] for column in FEATURE_COLUMNS] for row in rows]
    class_ids = model_artifact["model"].predict(feature_values)
    target_names = model_artifact["target_names"]
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    results = [
        (row["id"], str(target_names[int(class_id)]), timestamp)
        for row, class_id in zip(rows, class_ids)
    ]
    connection.executemany(
        """
        INSERT INTO predictions (input_data_id, prediction, prediction_timestamp)
        VALUES (?, ?, ?)
        """,
        results,
    )
    connection.commit()
    return len(results)


def run_once() -> int:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train it first with: python train_model.py"
        )

    model_artifact = joblib.load(MODEL_PATH)
    with database_connection() as connection:
        initialize_database(connection)
        seeded = seed_demo_data_if_empty(connection)
        if seeded:
            logging.info("Added %d demo input rows to %s", seeded, DB_PATH)
        processed = run_batch(connection, model_artifact)

    logging.info("Batch complete: %d new predictions", processed)
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Run one batch and exit")
    mode.add_argument("--schedule", action="store_true", help="Run now, then repeat periodically (default)")
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=INTERVAL_SECONDS,
        help=f"Delay between scheduled runs (default: {INTERVAL_SECONDS})",
    )
    args = parser.parse_args()
    if args.interval_seconds < 1:
        parser.error("--interval-seconds must be at least 1")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.once:
        run_once()
        return

    logging.info("Starting scheduled batch prediction every %d seconds", args.interval_seconds)
    while True:
        try:
            run_once()
        except Exception:
            logging.exception("Batch run failed; it will be retried at the next interval")
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
