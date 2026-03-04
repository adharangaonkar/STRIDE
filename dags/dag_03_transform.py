"""
dag_03_transform.py

DAG 3 — Build enriched prod tables and dimension tables from stage schema.

Task dependency order:
  load_base_tables
        ↓
  load_dim_user_age ──┐
  load_dim_region   ──┼──  (parallel)
  load_dim_employer ──┘
        ↓
  load_role_transitions
        ↓
  load_role_transition_outcomes
        ↓
  load_income_quarterly_aggregate
        ↓
  load_user_features_combined
"""

import logging
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.transform.dimensions import (
    load_base_tables,
    load_dim_user_age,
    load_dim_region,
    load_dim_employer,
    load_income_quarterly_aggregate,
    load_user_features_combined,
)
from scripts.transform.transitions import (
    load_role_transitions,
    load_role_transition_outcomes,
)

log = logging.getLogger(__name__)

default_args = {
    "owner": "stride",
    "retries": 1,
}

with DAG(
    dag_id="dag_03_transform",
    description="Build prod tables, dimension tables, and transition outcomes",
    start_date=datetime(2024, 1, 1),
    schedule_interval=None,
    catchup=False,
    default_args=default_args,
    tags=["stride", "transform"],
) as dag:

    t_base = PythonOperator(
        task_id="load_base_tables",
        python_callable=load_base_tables,
    )

    t_dim_age = PythonOperator(
        task_id="load_dim_user_age",
        python_callable=load_dim_user_age,
    )

    t_dim_region = PythonOperator(
        task_id="load_dim_region",
        python_callable=load_dim_region,
    )

    t_dim_employer = PythonOperator(
        task_id="load_dim_employer",
        python_callable=load_dim_employer,
    )

    t_role_transitions = PythonOperator(
        task_id="load_role_transitions",
        python_callable=load_role_transitions,
    )

    t_transition_outcomes = PythonOperator(
        task_id="load_role_transition_outcomes",
        python_callable=load_role_transition_outcomes,
    )

    t_income_quarterly = PythonOperator(
        task_id="load_income_quarterly_aggregate",
        python_callable=load_income_quarterly_aggregate,
    )

    t_user_features = PythonOperator(
        task_id="load_user_features_combined",
        python_callable=load_user_features_combined,
    )

    # Dependency chain per README
    t_base >> [t_dim_age, t_dim_region, t_dim_employer]
    [t_dim_age, t_dim_region, t_dim_employer] >> t_role_transitions
    t_role_transitions >> t_transition_outcomes
    t_transition_outcomes >> t_income_quarterly
    t_income_quarterly >> t_user_features
