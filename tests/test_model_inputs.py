"""
tests/test_model_inputs.py

Validates model_input schema tables produced by DAG 4.
Assumes DAGs 1–4 have been run.
"""

import pytest
from duckdb_config import get_connection


@pytest.fixture(scope="module")
def con():
    c = get_connection()
    yield c
    c.close()


# ── positive / negative interactions ─────────────────────────────────────────

def test_positive_interactions_exists(con):
    count = con.execute("SELECT COUNT(*) FROM model_input.positive_interactions").fetchone()[0]
    assert count >= 0  # may be 0 with small dataset but table must exist

def test_negative_interactions_exists(con):
    count = con.execute("SELECT COUNT(*) FROM model_input.negative_interactions").fetchone()[0]
    assert count >= 0

def test_positive_interactions_weight_positive(con):
    neg_weight = con.execute("""
        SELECT COUNT(*) FROM model_input.positive_interactions
        WHERE weight <= 0
    """).fetchone()[0]
    assert neg_weight == 0, "All positive interaction weights should be > 0"

def test_negative_interactions_weight_positive(con):
    """Negative interactions store ABS(income_delta), so weight should be > 0."""
    neg_weight = con.execute("""
        SELECT COUNT(*) FROM model_input.negative_interactions
        WHERE weight <= 0
    """).fetchone()[0]
    assert neg_weight == 0


# ── user feature matrix ───────────────────────────────────────────────────────

def test_user_feature_matrix_exists(con):
    count = con.execute("SELECT COUNT(*) FROM model_input.user_feature_matrix").fetchone()[0]
    assert count > 0

def test_user_feature_matrix_no_null_user_id(con):
    nulls = con.execute(
        "SELECT COUNT(*) FROM model_input.user_feature_matrix WHERE user_id IS NULL"
    ).fetchone()[0]
    assert nulls == 0

def test_user_feature_matrix_no_null_strings(con):
    """NULLs should have been filled with 'unknown' or 0."""
    for col in ["education_level", "age_bucket", "income_bracket", "employer_size"]:
        nulls = con.execute(
            f"SELECT COUNT(*) FROM model_input.user_feature_matrix WHERE {col} IS NULL"
        ).fetchone()[0]
        assert nulls == 0, f"{col} should have no NULLs (filled with 'unknown')"

def test_user_feature_matrix_numeric_counts_non_negative(con):
    for col in ["total_credentials", "total_programs_completed", "total_benefit_claims"]:
        neg = con.execute(
            f"SELECT COUNT(*) FROM model_input.user_feature_matrix WHERE {col} < 0"
        ).fetchone()[0]
        assert neg == 0, f"{col} should be non-negative"


# ── item feature matrix ───────────────────────────────────────────────────────

def test_item_feature_matrix_row_count(con):
    count = con.execute("SELECT COUNT(*) FROM model_input.item_feature_matrix").fetchone()[0]
    assert count == 100, f"Expected 100 role codes in item_feature_matrix, got {count}"

def test_item_feature_matrix_median_income_non_negative(con):
    neg = con.execute("""
        SELECT COUNT(*) FROM model_input.item_feature_matrix
        WHERE median_income_real < 0
    """).fetchone()[0]
    assert neg == 0


# ── combined role transitions table ──────────────────────────────────────────

def test_model_input_role_transitions_interaction_types(con):
    valid = {"positive", "negative"}
    rows = con.execute(
        "SELECT DISTINCT interaction_type FROM model_input.model_input_role_transitions"
    ).fetchall()
    found = {r[0] for r in rows}
    assert found.issubset(valid), f"Unexpected interaction_type values: {found - valid}"

def test_model_input_role_transitions_no_null_user(con):
    nulls = con.execute("""
        SELECT COUNT(*) FROM model_input.model_input_role_transitions
        WHERE user_id IS NULL
    """).fetchone()[0]
    assert nulls == 0


# ── program outcomes table ────────────────────────────────────────────────────

def test_model_input_program_outcomes_pass_flag(con):
    """Only pass_flag = 1 rows should be in this table."""
    bad = con.execute("""
        SELECT COUNT(*) FROM model_input.model_input_program_outcomes
        WHERE pass_flag != 1
    """).fetchone()[0]
    assert bad == 0, "model_input_program_outcomes should only contain completed programs"


# ── class balance check ───────────────────────────────────────────────────────

def test_class_balance_not_extreme(con):
    """Pos/neg ratio should not be more than 20:1 in either direction."""
    pos = con.execute("SELECT COUNT(*) FROM model_input.positive_interactions").fetchone()[0]
    neg = con.execute("SELECT COUNT(*) FROM model_input.negative_interactions").fetchone()[0]
    if pos > 0 and neg > 0:
        ratio = pos / neg
        assert ratio < 20, f"Class imbalance too high: pos/neg = {ratio:.2f}"
        assert ratio > 0.05, f"Class imbalance too high: pos/neg = {ratio:.2f}"


# ── parquet export ────────────────────────────────────────────────────────────

def test_parquet_exports_exist():
    import os
    from duckdb_config import get_processed_dir
    processed = get_processed_dir()
    expected = [
        "positive_interactions.parquet",
        "negative_interactions.parquet",
        "user_feature_matrix.parquet",
        "item_feature_matrix.parquet",
        "model_input_role_transitions.parquet",
        "model_input_program_outcomes.parquet",
    ]
    for fname in expected:
        path = os.path.join(processed, fname)
        assert os.path.exists(path), f"Missing export: {path}"
