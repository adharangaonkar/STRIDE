"""
scripts/model/recommender.py

Generates sample recommendations using trained positive and negative models.
Final score = positive_score - negative_score (penalises bad transitions).
"""

import os
import pickle
import logging

import numpy as np
import pandas as pd

from duckdb_config import get_connection, get_artifacts_dir

log = logging.getLogger(__name__)

# Weight applied to negative model score when computing combined score
NEGATIVE_PENALTY_WEIGHT = 0.5

# Number of top recommendations to return per user
TOP_K = 10


def _load_latest_artifacts() -> dict:
    """Load models and dataset from the most recent run directory."""
    artifacts_dir = get_artifacts_dir()
    runs = sorted(
        [d for d in os.listdir(artifacts_dir) if os.path.isdir(os.path.join(artifacts_dir, d))],
        reverse=True,
    )
    if not runs:
        raise FileNotFoundError(f"No model runs found in {artifacts_dir}")

    run_dir = os.path.join(artifacts_dir, runs[0])
    log.info("Loading artifacts from %s", run_dir)

    def _load(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    return {
        "pos_model":       _load(os.path.join(run_dir, "positive", "model.pickle")),
        "neg_model":       _load(os.path.join(run_dir, "negative", "model.pickle")),
        "dataset":         _load(os.path.join(run_dir, "dataset.pickle")),
        "user_features":   _load(os.path.join(run_dir, "user_features.pickle")),
        "run_dir":         run_dir,
    }


def _load_item_features(dataset) -> object:
    """Rebuild item feature matrix from DuckDB for inference."""
    from scripts.model.trainer import feature_engineering, load_model_inputs
    data = load_model_inputs()
    matrices = feature_engineering(data)
    return matrices["item_features_matrix"]


def generate_sample_recommendations(sample_n_users: int = 20) -> pd.DataFrame:
    """
    Generate top-K recommendations for a sample of users.

    For each user:
      1. Score all items with positive model
      2. Score all items with negative model
      3. combined_score = pos_score - NEGATIVE_PENALTY_WEIGHT * neg_score
      4. Filter out roles the user has already transitioned to
      5. Return top-K by combined_score

    Returns a DataFrame with columns:
      user_id, rank, item_id, pos_score, neg_score, combined_score,
      role_family, role_category
    """
    artifacts = _load_latest_artifacts()
    pos_model = artifacts["pos_model"]
    neg_model = artifacts["neg_model"]
    dataset = artifacts["dataset"]
    user_features = artifacts["user_features"]

    item_features = _load_item_features(dataset)

    # Get user and item mappings from dataset
    user_id_map, _, item_id_map, _ = dataset.mapping()
    all_item_ids = list(item_id_map.keys())
    all_item_indices = np.array([item_id_map[i] for i in all_item_ids])

    # Sample users that exist in the dataset
    con = get_connection()
    known_users = con.execute(
        "SELECT DISTINCT user_id FROM model_input.positive_interactions"
    ).df()["user_id"].tolist()

    # Load already-seen transitions per user to exclude from recommendations
    seen_transitions = (
        con.execute(
            "SELECT user_id, item_id FROM model_input.positive_interactions"
            " UNION SELECT user_id, item_id FROM model_input.negative_interactions"
        )
        .df()
        .groupby("user_id")["item_id"]
        .apply(set)
        .to_dict()
    )

    # Load item metadata for enriching output
    item_meta = con.execute(
        "SELECT role_code, role_family, role_category FROM model_input.item_feature_matrix"
    ).df().set_index("role_code")
    con.close()

    # Restrict sample to known users
    sample_users = known_users[:sample_n_users]
    if not sample_users:
        log.warning("No known users found in positive_interactions. No recommendations generated.")
        return pd.DataFrame()

    results = []
    for user_id in sample_users:
        if user_id not in user_id_map:
            continue

        user_idx = user_id_map[user_id]
        seen = seen_transitions.get(user_id, set())

        # Score all items
        pos_scores = pos_model.predict(
            user_ids=user_idx,
            item_ids=all_item_indices,
            user_features=user_features,
            item_features=item_features,
            num_threads=1,
        )
        neg_scores = neg_model.predict(
            user_ids=user_idx,
            item_ids=all_item_indices,
            user_features=user_features,
            item_features=item_features,
            num_threads=1,
        )

        combined = pos_scores - NEGATIVE_PENALTY_WEIGHT * neg_scores

        # Build candidate DataFrame
        candidates = pd.DataFrame({
            "item_id":        all_item_ids,
            "pos_score":      pos_scores,
            "neg_score":      neg_scores,
            "combined_score": combined,
        })

        # Filter already-seen roles
        candidates = candidates[~candidates["item_id"].isin(seen)]
        top = candidates.nlargest(TOP_K, "combined_score").reset_index(drop=True)
        top.insert(0, "rank", top.index + 1)
        top.insert(0, "user_id", user_id)

        # Enrich with role metadata
        top["role_family"]   = top["item_id"].map(lambda x: item_meta.loc[x, "role_family"]   if x in item_meta.index else None)
        top["role_category"] = top["item_id"].map(lambda x: item_meta.loc[x, "role_category"] if x in item_meta.index else None)

        results.append(top)

    if not results:
        log.warning("No recommendations generated.")
        return pd.DataFrame()

    recommendations = pd.concat(results, ignore_index=True)
    log.info(
        "Generated recommendations for %d users, %d total rows",
        len(sample_users), len(recommendations),
    )
    return recommendations
