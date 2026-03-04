"""
dag_01_ingest.py

DAG 1 — Register raw parquet files as DuckDB views in the 'raw' schema.
No data transformation at this stage — views read directly from parquet.

Task order:
  create_schemas
       ↓
  register_user_profiles   ──┐
  register_activity_records  │
  register_credential_history│  (parallel)
  register_program_completion│
  register_job_transitions   │
  register_benefit_claims    │
  register_training_programs ┘
       ↓
  register_income_records
       ↓
  validate_row_counts
"""

import logging
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from duckdb_config import get_connection
from scripts.ingest.register_views import (
    register_single_view,
    register_income_records_view,
    validate_row_counts,
    SINGLE_FILE_TABLES,
)

log = logging.getLogger(__name__)

default_args = {
    "owner": "stride",
    "retries": 1,
}

with DAG(
    dag_id="dag_01_ingest",
    description="Register raw parquet files as DuckDB views",
    start_date=datetime(2024, 1, 1),
    schedule_interval=None,
    catchup=False,
    default_args=default_args,
    tags=["stride", "ingest"],
) as dag:

    def task_create_schemas():
        con = get_connection()
        con.close()
        log.info("All schemas ensured.")

    create_schemas = PythonOperator(
        task_id="create_schemas",
        python_callable=task_create_schemas,
    )

    # One task per single-file table
    register_tasks = []
    for view_name, filename in SINGLE_FILE_TABLES:
        def make_register_task(vn=view_name, fn=filename):
            def _task():
                count = register_single_view(vn, fn)
                log.info("Registered raw.%s — %d rows", vn, count)
            return _task

        t = PythonOperator(
            task_id=f"register_{view_name}",
            python_callable=make_register_task(),
        )
        register_tasks.append(t)

    register_income = PythonOperator(
        task_id="register_income_records",
        python_callable=register_income_records_view,
    )

    validate = PythonOperator(
        task_id="validate_row_counts",
        python_callable=validate_row_counts,
    )

    # Dependencies
    create_schemas >> register_tasks >> register_income >> validate
