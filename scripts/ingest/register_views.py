"""
scripts/ingest/register_views.py

Registers raw parquet files as DuckDB views in the 'raw' schema.
No data is copied — views read directly from parquet on disk.
"""

import os
import glob
import logging
from duckdb_config import get_connection, get_raw_dir

log = logging.getLogger(__name__)

# Single-file tables: (view_name, parquet_filename)
SINGLE_FILE_TABLES = [
    ("user_profiles",      "user_profiles.parquet"),
    ("activity_records",   "activity_records.parquet"),
    ("credential_history", "credential_history.parquet"),
    ("program_completion", "program_completion.parquet"),
    ("job_transitions",    "job_transitions.parquet"),
    ("benefit_claims",     "benefit_claims.parquet"),
    ("training_programs",  "training_programs.parquet"),
]


def register_single_view(view_name: str, parquet_filename: str) -> int:
    """Register one parquet file as a raw schema view. Returns row count."""
    raw_dir = get_raw_dir()
    parquet_path = os.path.join(raw_dir, parquet_filename)

    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    con = get_connection()
    con.execute(f"""
        CREATE OR REPLACE VIEW raw.{view_name} AS
        SELECT * FROM read_parquet('{parquet_path}')
    """)
    row_count = con.execute(f"SELECT COUNT(*) FROM raw.{view_name}").fetchone()[0]
    con.close()

    log.info("Registered raw.%s — %d rows", view_name, row_count)
    return row_count


def register_income_records_view() -> int:
    """
    Union all yearly income_records_YYYY.parquet files into a single view.
    Returns total row count across all years.
    """
    raw_dir = get_raw_dir()
    pattern = os.path.join(raw_dir, "income_records_*.parquet")
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(f"No income_records parquet files found in: {raw_dir}")

    # Build a UNION ALL of read_parquet calls for each year file
    union_sql = " UNION ALL ".join(
        f"SELECT * FROM read_parquet('{f}')" for f in files
    )

    con = get_connection()
    con.execute(f"""
        CREATE OR REPLACE VIEW raw.income_records AS
        {union_sql}
    """)
    row_count = con.execute("SELECT COUNT(*) FROM raw.income_records").fetchone()[0]
    con.close()

    log.info("Registered raw.income_records — %d rows across %d files", row_count, len(files))
    return row_count


def validate_row_counts() -> dict:
    """Log and return row counts for all raw views."""
    views = [name for name, _ in SINGLE_FILE_TABLES] + ["income_records"]
    counts = {}
    con = get_connection()
    for view in views:
        try:
            count = con.execute(f"SELECT COUNT(*) FROM raw.{view}").fetchone()[0]
            counts[view] = count
            log.info("raw.%-25s %d rows", view, count)
        except Exception as e:
            log.warning("Could not count raw.%s: %s", view, e)
            counts[view] = None
    con.close()
    return counts


def register_all_views() -> dict:
    """Register all raw views and return a dict of {view_name: row_count}."""
    counts = {}
    for view_name, filename in SINGLE_FILE_TABLES:
        counts[view_name] = register_single_view(view_name, filename)
    counts["income_records"] = register_income_records_view()
    return counts
