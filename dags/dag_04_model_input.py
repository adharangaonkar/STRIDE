"""
dag_04_model_input.py

DAG 4 — Create final model input tables in model_input schema
and export to parquet for LightFM training.

Task order:
  build_positive_interactions ──┐
  build_negative_interactions   │  (parallel)
  build_user_feature_matrix  ───┤
  build_item_feature_matrix  ───┘
          ↓
  build_model_input_role_transitions
          ↓
  build_model_input_program_outcomes
          ↓
  validate_model_inputs
          ↓
  export_to_parquet
"""

import logging
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.model.feature_builder import (
    build_positive_interactions,
    build_negative_interactions,
    build_user_feature_matrix,
    build_item_feature_matrix,
    build_model_input_role_transitions,
    build_model_input_program_outcomes,
    validate_model_inputs,
    export_to_parquet,
)

log = logging.getLogger(__name__)

default_args = {
    "owner": "stride",
    "retries": 1,
}

with DAG(
    dag_id="dag_04_model_input",
    description="Build model input tables and export to parquet",
    start_date=datetime(2024, 1, 1),
    schedule_interval=None,
    catchup=False,
    default_args=default_args,
    tags=["stride", "model_input"],
) as dag:

    t_positive = PythonOperator(
        task_id="build_positive_interactions",
        python_callable=build_positive_interactions,
    )

    t_negative = PythonOperator(
        task_id="build_negative_interactions",
        python_callable=build_negative_interactions,
    )

    t_user_features = PythonOperator(
        task_id="build_user_feature_matrix",
        python_callable=build_user_feature_matrix,
    )

    t_item_features = PythonOperator(
        task_id="build_item_feature_matrix",
        python_callable=build_item_feature_matrix,
    )

    t_role_transitions = PythonOperator(
        task_id="build_model_input_role_transitions",
        python_callable=build_model_input_role_transitions,
    )

    t_program_outcomes = PythonOperator(
        task_id="build_model_input_program_outcomes",
        python_callable=build_model_input_program_outcomes,
    )

    t_validate = PythonOperator(
        task_id="validate_model_inputs",
        python_callable=validate_model_inputs,
    )

    t_export = PythonOperator(
        task_id="export_to_parquet",
        python_callable=export_to_parquet,
    )

    # First four tasks run in parallel, then chain sequentially
    [t_positive, t_negative, t_user_features, t_item_features] >> t_role_transitions
    t_role_transitions >> t_program_outcomes >> t_validate >> t_export
