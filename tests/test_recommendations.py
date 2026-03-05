"""
tests/test_recommendations.py

Validates the recommendation output from the trained LightFM models.
Assumes DAGs 1–5 have been run and artifacts exist.
"""

import os
import pytest
import pandas as pd

from duckdb_config import get_artifacts_dir


def artifacts_exist() -> bool:
    artifacts_dir = get_artifacts_dir()
    if not os.path.exists(artifacts_dir):
        return False
    runs = [
        d for d in os.listdir(artifacts_dir)
        if os.path.isdir(os.path.join(artifacts_dir, d))
    ]
    return len(runs) > 0


skip_if_no_artifacts = pytest.mark.skipif(
    not artifacts_exist(),
    reason="No model artifacts found — run DAG 5 first",
)


@skip_if_no_artifacts
def test_artifacts_directory_structure():
    """Latest run directory must contain expected files."""
    artifacts_dir = get_artifacts_dir()
    runs = sorted(os.listdir(artifacts_dir), reverse=True)
    run_dir = os.path.join(artifacts_dir, runs[0])

    required = [
        os.path.join("positive", "model.pickle"),
        os.path.join("positive", "metrics.json"),
        os.path.join("positive", "hyperparameters.json"),
        os.path.join("negative", "model.pickle"),
        os.path.join("negative", "metrics.json"),
        os.path.join("negative", "hyperparameters.json"),
        "dataset.pickle",
        "user_features.pickle",
        "run_metadata.json",
    ]
    for f in required:
        path = os.path.join(run_dir, f)
        assert os.path.exists(path), f"Missing artifact: {path}"


@skip_if_no_artifacts
def test_run_metadata_keys():
    import json
    artifacts_dir = get_artifacts_dir()
    runs = sorted(os.listdir(artifacts_dir), reverse=True)
    with open(os.path.join(artifacts_dir, runs[0], "run_metadata.json")) as f:
        meta = json.load(f)
    for key in ["run_id", "timestamp", "epochs", "metrics"]:
        assert key in meta, f"Missing key in run_metadata.json: {key}"


@skip_if_no_artifacts
def test_metrics_auc_reasonable():
    import json
    artifacts_dir = get_artifacts_dir()
    runs = sorted(os.listdir(artifacts_dir), reverse=True)
    run_dir = os.path.join(artifacts_dir, runs[0])
    for model in ["positive", "negative"]:
        with open(os.path.join(run_dir, model, "metrics.json")) as f:
            metrics = json.load(f)
        auc = metrics.get("auc", 0)
        assert auc >= 0.0, f"{model} AUC should be >= 0"
        assert auc <= 1.0, f"{model} AUC should be <= 1"


@skip_if_no_artifacts
def test_generate_recommendations_returns_dataframe():
    from scripts.model.recommender import generate_sample_recommendations
    recs = generate_sample_recommendations(sample_n_users=5)
    assert isinstance(recs, pd.DataFrame)


@skip_if_no_artifacts
def test_recommendations_columns():
    from scripts.model.recommender import generate_sample_recommendations
    recs = generate_sample_recommendations(sample_n_users=5)
    if recs.empty:
        pytest.skip("No recommendations generated (insufficient interaction data)")
    required_cols = {"user_id", "rank", "item_id", "pos_score", "neg_score", "combined_score"}
    assert required_cols.issubset(recs.columns), f"Missing columns: {required_cols - set(recs.columns)}"


@skip_if_no_artifacts
def test_recommendations_rank_starts_at_one(recs=None):
    from scripts.model.recommender import generate_sample_recommendations
    recs = generate_sample_recommendations(sample_n_users=5)
    if recs.empty:
        pytest.skip("No recommendations generated")
    assert recs["rank"].min() == 1


@skip_if_no_artifacts
def test_recommendations_top_k_per_user():
    from scripts.model.recommender import generate_sample_recommendations, TOP_K
    recs = generate_sample_recommendations(sample_n_users=5)
    if recs.empty:
        pytest.skip("No recommendations generated")
    per_user = recs.groupby("user_id")["rank"].max()
    assert (per_user <= TOP_K).all(), f"Some users have more than TOP_K={TOP_K} recommendations"


@skip_if_no_artifacts
def test_recommendations_combined_score_ordered():
    """Within each user, recommendations should be ordered by combined_score descending."""
    from scripts.model.recommender import generate_sample_recommendations
    recs = generate_sample_recommendations(sample_n_users=5)
    if recs.empty:
        pytest.skip("No recommendations generated")
    for user_id, group in recs.groupby("user_id"):
        scores = group.sort_values("rank")["combined_score"].tolist()
        assert scores == sorted(scores, reverse=True), \
            f"Recommendations for {user_id} not sorted by combined_score"


@skip_if_no_artifacts
def test_recommendations_no_duplicate_items_per_user():
    from scripts.model.recommender import generate_sample_recommendations
    recs = generate_sample_recommendations(sample_n_users=5)
    if recs.empty:
        pytest.skip("No recommendations generated")
    dupes = recs.groupby("user_id")["item_id"].apply(lambda x: x.duplicated().sum()).sum()
    assert dupes == 0, f"{dupes} duplicate item recommendations found"
