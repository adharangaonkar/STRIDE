"""
dag_05_train.py

DAG 5 — Train LightFM models and save all artifacts.

Task dependency order:
  load_model_inputs
        ↓
  feature_engineering
        ↓
  train_positive_model ──┐
                         ├──  (parallel)
  train_negative_model ──┘
        ↓
  evaluate_models
        ↓
  save_artifacts
        ↓
  generate_sample_recommendations
"""

import logging
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.model.trainer import (
    load_model_inputs,
    feature_engineering,
    train_positive_model,
    train_negative_model,
    evaluate_models,
    save_artifacts,
)
from scripts.model.recommender import generate_sample_recommendations

log = logging.getLogger(__name__)

default_args = {
    "owner": "stride",
    "retries": 1,
}

# XCom keys for passing data between tasks
XCOM_DATA_KEY     = "model_data"
XCOM_MATRICES_KEY = "matrices"
XCOM_POS_KEY      = "pos_model_path"
XCOM_NEG_KEY      = "neg_model_path"
XCOM_METRICS_KEY  = "metrics"


with DAG(
    dag_id="dag_05_train",
    description="Train LightFM positive and negative models and save artifacts",
    start_date=datetime(2024, 1, 1),
    schedule_interval=None,
    catchup=False,
    default_args=default_args,
    tags=["stride", "train"],
) as dag:

    # Store shared state in a module-level dict (works within single-process Airflow runs)
    # For distributed Airflow, these would be serialised via XCom or a shared store.
    _state = {}

    def task_load_model_inputs():
        _state["data"] = load_model_inputs()
        log.info("Model inputs loaded.")

    def task_feature_engineering():
        _state["matrices"] = feature_engineering(_state["data"])
        log.info("Feature engineering complete.")

    def task_train_positive_model():
        _state["pos_model"] = train_positive_model(_state["matrices"])
        log.info("Positive model trained.")

    def task_train_negative_model():
        _state["neg_model"] = train_negative_model(_state["matrices"])
        log.info("Negative model trained.")

    def task_evaluate_models():
        _state["metrics"] = evaluate_models(
            _state["pos_model"],
            _state["neg_model"],
            _state["matrices"],
        )
        log.info("Models evaluated: %s", _state["metrics"])

    def task_save_artifacts():
        run_dir = save_artifacts(
            _state["pos_model"],
            _state["neg_model"],
            _state["matrices"],
            _state["metrics"],
        )
        log.info("Artifacts saved to %s", run_dir)

    def task_generate_sample_recommendations():
        recs = generate_sample_recommendations(sample_n_users=20)
        if not recs.empty:
            log.info("Sample recommendations:\n%s", recs.to_string(index=False))
        else:
            log.warning("No recommendations generated.")

    t_load = PythonOperator(
        task_id="load_model_inputs",
        python_callable=task_load_model_inputs,
    )

    t_features = PythonOperator(
        task_id="feature_engineering",
        python_callable=task_feature_engineering,
    )

    t_pos = PythonOperator(
        task_id="train_positive_model",
        python_callable=task_train_positive_model,
    )

    t_neg = PythonOperator(
        task_id="train_negative_model",
        python_callable=task_train_negative_model,
    )

    t_eval = PythonOperator(
        task_id="evaluate_models",
        python_callable=task_evaluate_models,
    )

    t_save = PythonOperator(
        task_id="save_artifacts",
        python_callable=task_save_artifacts,
    )

    t_recs = PythonOperator(
        task_id="generate_sample_recommendations",
        python_callable=task_generate_sample_recommendations,
    )

    # Dependency chain per README
    t_load >> t_features >> [t_pos, t_neg] >> t_eval >> t_save >> t_recs
