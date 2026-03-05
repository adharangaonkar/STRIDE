"""
scripts/model/trainer.py

Trains positive and negative LightFM models from model_input tables.
Saves all artifacts under /models/artifacts/{model_run_id}/.
"""

import os
import json
import pickle
import logging
import datetime

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from lightfm import LightFM
from lightfm.data import Dataset
from lightfm.evaluation import precision_at_k, auc_score

from duckdb_config import get_connection, get_artifacts_dir

log = logging.getLogger(__name__)

# LightFM hyperparameters
HYPERPARAMETERS = {
    "no_components": 32,
    "loss": "warp",
    "learning_rate": 0.05,
    "item_alpha": 1e-6,
    "user_alpha": 1e-6,
    "max_sampled": 10,
    "random_state": 42,
}
NUM_EPOCHS = 20
NUM_THREADS = 4


def _get_run_dir() -> str:
    """Create and return a timestamped artifact directory for this run."""
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    artifacts_dir = get_artifacts_dir()
    run_dir = os.path.join(artifacts_dir, run_id)
    os.makedirs(os.path.join(run_dir, "positive"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "negative"), exist_ok=True)
    return run_dir, run_id


def load_model_inputs() -> dict:
    """Load all model input tables from DuckDB into DataFrames."""
    con = get_connection()
    data = {
        "positive": con.execute("SELECT * FROM model_input.positive_interactions").df(),
        "negative": con.execute("SELECT * FROM model_input.negative_interactions").df(),
        "user_features": con.execute("SELECT * FROM model_input.user_feature_matrix").df(),
        "item_features": con.execute("SELECT * FROM model_input.item_feature_matrix").df(),
    }
    con.close()
    for k, df in data.items():
        log.info("Loaded %s: %d rows", k, len(df))
    return data


def feature_engineering(data: dict) -> dict:
    """
    Build LightFM Dataset and sparse feature matrices from loaded DataFrames.
    Returns the dataset object and sparse matrices.
    """
    pos_df = data["positive"]
    neg_df = data["negative"]
    user_df = data["user_features"]
    item_df = data["item_features"]

    # All users and items seen across both interaction sets
    all_users = set(pos_df["user_id"]) | set(neg_df["user_id"]) | set(user_df["user_id"])
    all_items = set(pos_df["item_id"]) | set(neg_df["item_id"]) | set(item_df["role_code"])

    # User feature tags: one tag per categorical feature value
    user_feature_cols = ["education_level", "age_bucket", "urban_rural", "income_bracket", "employer_size"]
    user_feature_tags = set()
    for col in user_feature_cols:
        user_feature_tags.update(user_df[col].dropna().unique())

    # Item feature tags
    item_feature_cols = ["role_family", "role_category", "typical_education"]
    item_feature_tags = set()
    for col in item_feature_cols:
        item_feature_tags.update(item_df[col].dropna().unique())

    dataset = Dataset()
    dataset.fit(
        users=all_users,
        items=all_items,
        user_features=list(user_feature_tags),
        item_features=list(item_feature_tags),
    )

    # Build user feature list: [(user_id, [feature_tag, ...]), ...]
    user_feature_list = []
    for _, row in user_df.iterrows():
        tags = [row[col] for col in user_feature_cols if pd.notna(row[col]) and row[col] != "unknown"]
        user_feature_list.append((row["user_id"], tags))

    # Build item feature list
    item_feature_list = []
    for _, row in item_df.iterrows():
        tags = [row[col] for col in item_feature_cols if pd.notna(row[col]) and row[col] != "unknown"]
        item_feature_list.append((row["role_code"], tags))

    user_features_matrix = dataset.build_user_features(user_feature_list)
    item_features_matrix = dataset.build_item_features(item_feature_list)

    # Build interaction matrices
    def _build_interactions(df):
        return dataset.build_interactions(
            zip(df["user_id"], df["item_id"], df["weight"].clip(lower=0.01))
        )

    pos_interactions, pos_weights = _build_interactions(pos_df)
    neg_interactions, neg_weights = _build_interactions(neg_df)

    log.info("Dataset: %d users, %d items", *dataset.interactions_shape())
    log.info("User features matrix shape: %s", user_features_matrix.shape)
    log.info("Item features matrix shape: %s", item_features_matrix.shape)
    log.info("Positive interactions: %d", pos_interactions.nnz)
    log.info("Negative interactions: %d", neg_interactions.nnz)

    return {
        "dataset": dataset,
        "user_features_matrix": user_features_matrix,
        "item_features_matrix": item_features_matrix,
        "pos_interactions": pos_interactions,
        "pos_weights": pos_weights,
        "neg_interactions": neg_interactions,
        "neg_weights": neg_weights,
    }


def _train_model(interactions, weights, user_features, item_features, label: str) -> LightFM:
    """Train a single LightFM model and return it."""
    model = LightFM(**HYPERPARAMETERS)
    log.info("Training %s model for %d epochs...", label, NUM_EPOCHS)
    model.fit(
        interactions=interactions,
        sample_weight=weights,
        user_features=user_features,
        item_features=item_features,
        epochs=NUM_EPOCHS,
        num_threads=NUM_THREADS,
        verbose=False,
    )
    log.info("%s model training complete.", label)
    return model


def train_positive_model(matrices: dict) -> LightFM:
    return _train_model(
        interactions=matrices["pos_interactions"],
        weights=matrices["pos_weights"],
        user_features=matrices["user_features_matrix"],
        item_features=matrices["item_features_matrix"],
        label="positive",
    )


def train_negative_model(matrices: dict) -> LightFM:
    return _train_model(
        interactions=matrices["neg_interactions"],
        weights=matrices["neg_weights"],
        user_features=matrices["user_features_matrix"],
        item_features=matrices["item_features_matrix"],
        label="negative",
    )


def evaluate_models(pos_model, neg_model, matrices: dict) -> dict:
    """Evaluate both models with precision@k and AUC."""
    def _eval(model, interactions, label):
        prec = precision_at_k(
            model, interactions,
            user_features=matrices["user_features_matrix"],
            item_features=matrices["item_features_matrix"],
            k=10,
            num_threads=NUM_THREADS,
        ).mean()
        auc = auc_score(
            model, interactions,
            user_features=matrices["user_features_matrix"],
            item_features=matrices["item_features_matrix"],
            num_threads=NUM_THREADS,
        ).mean()
        log.info("%s model — precision@10=%.4f  auc=%.4f", label, prec, auc)
        return {"precision_at_10": round(float(prec), 4), "auc": round(float(auc), 4)}

    return {
        "positive": _eval(pos_model, matrices["pos_interactions"], "positive"),
        "negative": _eval(neg_model, matrices["neg_interactions"], "negative"),
    }


def save_artifacts(pos_model, neg_model, matrices: dict, metrics: dict) -> str:
    """Pickle models, dataset, and feature matrices. Write metadata JSON. Returns run_dir."""
    run_dir, run_id = _get_run_dir()

    def _save(obj, path):
        with open(path, "wb") as f:
            pickle.dump(obj, f)

    # Positive artifacts
    _save(pos_model,                        os.path.join(run_dir, "positive", "model.pickle"))
    _save(matrices["pos_interactions"],     os.path.join(run_dir, "positive", "interactions.pickle"))
    with open(os.path.join(run_dir, "positive", "hyperparameters.json"), "w") as f:
        json.dump(HYPERPARAMETERS, f, indent=2)
    with open(os.path.join(run_dir, "positive", "metrics.json"), "w") as f:
        json.dump(metrics["positive"], f, indent=2)

    # Negative artifacts
    _save(neg_model,                        os.path.join(run_dir, "negative", "model.pickle"))
    _save(matrices["neg_interactions"],     os.path.join(run_dir, "negative", "interactions.pickle"))
    with open(os.path.join(run_dir, "negative", "hyperparameters.json"), "w") as f:
        json.dump(HYPERPARAMETERS, f, indent=2)
    with open(os.path.join(run_dir, "negative", "metrics.json"), "w") as f:
        json.dump(metrics["negative"], f, indent=2)

    # Shared artifacts
    _save(matrices["dataset"],              os.path.join(run_dir, "dataset.pickle"))
    _save(matrices["user_features_matrix"], os.path.join(run_dir, "user_features.pickle"))

    # Run metadata
    con = get_connection()
    pos_rows = con.execute("SELECT COUNT(*) FROM model_input.positive_interactions").fetchone()[0]
    neg_rows = con.execute("SELECT COUNT(*) FROM model_input.negative_interactions").fetchone()[0]
    con.close()

    metadata = {
        "run_id": run_id,
        "timestamp": datetime.datetime.now().isoformat(),
        "positive_interaction_rows": pos_rows,
        "negative_interaction_rows": neg_rows,
        "epochs": NUM_EPOCHS,
        "metrics": metrics,
    }
    with open(os.path.join(run_dir, "run_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    log.info("Artifacts saved to %s", run_dir)
    return run_dir
