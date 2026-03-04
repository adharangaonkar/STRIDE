"""
duckdb_config.py

Central DuckDB connection module. All scripts and DAGs import from here.
Creates all four schemas on every connection so callers never need to
worry about schema existence.
"""

import os
import duckdb

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "processed", "stride.duckdb")


def get_connection() -> duckdb.DuckDBPyConnection:
    """Return a persistent DuckDB connection with all schemas initialised."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    con = duckdb.connect(DB_PATH)
    con.execute("CREATE SCHEMA IF NOT EXISTS raw")
    con.execute("CREATE SCHEMA IF NOT EXISTS stage")
    con.execute("CREATE SCHEMA IF NOT EXISTS prod")
    con.execute("CREATE SCHEMA IF NOT EXISTS model_input")
    return con


def get_raw_dir() -> str:
    """Absolute path to the raw parquet directory."""
    return os.path.join(os.path.dirname(__file__), "data", "raw")


def get_processed_dir() -> str:
    """Absolute path to the processed data directory."""
    return os.path.join(os.path.dirname(__file__), "data", "processed")


def get_artifacts_dir() -> str:
    """Absolute path to the model artifacts directory."""
    return os.path.join(os.path.dirname(__file__), "models", "artifacts")
