"""Shared SQLite storage used by the prediction API and batch pipeline."""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("PREDICTION_DB_PATH", PROJECT_DIR / "data" / "wine_predictions.sqlite"))

FEATURE_COLUMNS = (
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315_of_diluted_wines",
    "proline",
)


def connect_database() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def database_connection() -> Iterator[sqlite3.Connection]:
    """Open a database connection and always close it when the operation ends."""
    connection = connect_database()
    try:
        yield connection
    finally:
        connection.close()


def initialize_database(connection: sqlite3.Connection) -> None:
    feature_definitions = ",\n            ".join(f'"{column}" REAL NOT NULL' for column in FEATURE_COLUMNS)
    connection.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS input_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            {feature_definitions}
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input_data_id INTEGER NOT NULL UNIQUE,
            prediction TEXT NOT NULL,
            prediction_timestamp TEXT NOT NULL,
            FOREIGN KEY (input_data_id) REFERENCES input_data(id)
        );
        CREATE INDEX IF NOT EXISTS idx_predictions_input_data_id
            ON predictions(input_data_id);
        """
    )
    connection.commit()


def add_input_row(features: list[float]) -> int:
    """Save a request as pending batch input and return its database ID."""
    if len(features) != len(FEATURE_COLUMNS):
        raise ValueError(f"Expected {len(FEATURE_COLUMNS)} features, got {len(features)}")
    columns = ", ".join(f'"{column}"' for column in FEATURE_COLUMNS)
    placeholders = ", ".join("?" for _ in FEATURE_COLUMNS)
    with database_connection() as connection:
        initialize_database(connection)
        cursor = connection.execute(
            f"INSERT INTO input_data ({columns}) VALUES ({placeholders})",
            features,
        )
        connection.commit()
        return int(cursor.lastrowid)
