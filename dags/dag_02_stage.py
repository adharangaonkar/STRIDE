"""
dag_02_stage.py

DAG 2 — Read from raw schema views and write cleaned, normalized tables
into stage schema. Parallelizes independent staging tasks.

Task order:
  stage_user_profiles   ──┐
  stage_activity_records  │
  stage_credential_history│
  stage_program_completion│  (parallel — no inter-dependencies)
  stage_job_transitions   │
  stage_income_records    │
  stage_benefit_claims    │
  stage_training_programs ─┘
          ↓
  validate_stage_counts
"""

import logging
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.transform.staging import (
    stage_user_profiles,
    stage_activity_records,
    stage_credential_history,
    stage_program_completion,
    stage_job_transitions,
    stage_income_records,
    stage_benefit_claims,
    stage_training_programs,
    validate_stage_counts,
)

log = logging.getLogger(__name__)

default_args = {
    "owner": "stride",
    "retries": 1,
}

with DAG(
    dag_id="dag_02_stage",
    description="Clean and normalize raw views into stage schema",
    start_date=datetime(2024, 1, 1),
    schedule_interval=None,
    catchup=False,
    default_args=default_args,
    tags=["stride", "stage"],
) as dag:

    t_user_profiles = PythonOperator(
        task_id="stage_user_profiles",
        python_callable=stage_user_profiles,
    )

    t_activity_records = PythonOperator(
        task_id="stage_activity_records",
        python_callable=stage_activity_records,
    )

    t_credential_history = PythonOperator(
        task_id="stage_credential_history",
        python_callable=stage_credential_history,
    )

    t_program_completion = PythonOperator(
        task_id="stage_program_completion",
        python_callable=stage_program_completion,
    )

    t_job_transitions = PythonOperator(
        task_id="stage_job_transitions",
        python_callable=stage_job_transitions,
    )

    t_income_records = PythonOperator(
        task_id="stage_income_records",
        python_callable=stage_income_records,
    )

    t_benefit_claims = PythonOperator(
        task_id="stage_benefit_claims",
        python_callable=stage_benefit_claims,
    )

    t_training_programs = PythonOperator(
        task_id="stage_training_programs",
        python_callable=stage_training_programs,
    )

    t_validate = PythonOperator(
        task_id="validate_stage_counts",
        python_callable=validate_stage_counts,
    )

    # All staging tasks run in parallel, then validate
    staging_tasks = [
        t_user_profiles,
        t_activity_records,
        t_credential_history,
        t_program_completion,
        t_job_transitions,
        t_income_records,
        t_benefit_claims,
        t_training_programs,
    ]

    staging_tasks >> t_validate
