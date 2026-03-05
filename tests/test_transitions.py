"""
tests/test_transitions.py

Validates prod schema transition and dimension tables produced by DAG 3.
Assumes DAGs 1–3 have been run.
"""

import pytest
from duckdb_config import get_connection


@pytest.fixture(scope="module")
def con():
    c = get_connection()
    yield c
    c.close()


# ── prod.users ─────────────────────────────────────────────────────────────────

def test_prod_users_exists(con):
    count = con.execute("SELECT COUNT(*) FROM prod.users").fetchone()[0]
    assert count > 0

def test_prod_users_no_null_user_id(con):
    nulls = con.execute("SELECT COUNT(*) FROM prod.users WHERE user_id IS NULL").fetchone()[0]
    assert nulls == 0

def test_prod_users_age_reasonable(con):
    bad = con.execute("""
        SELECT COUNT(*) FROM prod.users
        WHERE age < 15 OR age > 100
    """).fetchone()[0]
    assert bad == 0, f"{bad} users with unreasonable age"


# ── dimension tables ───────────────────────────────────────────────────────────

def test_dim_user_age_buckets_valid(con):
    valid = {"under_18", "18_24", "25_34", "35_44", "45_54", "55_64", "65_plus"}
    rows = con.execute("SELECT DISTINCT age_bucket FROM prod.dim_user_age").fetchall()
    found = {r[0] for r in rows}
    assert found.issubset(valid), f"Unexpected age buckets: {found - valid}"

def test_dim_region_row_count(con):
    count = con.execute("SELECT COUNT(*) FROM prod.dim_region").fetchone()[0]
    assert count == 20, f"Expected 20 regions, got {count}"

def test_dim_region_urban_rural_valid(con):
    invalid = con.execute("""
        SELECT COUNT(*) FROM prod.dim_region
        WHERE urban_rural NOT IN ('urban', 'mixed', 'rural')
    """).fetchone()[0]
    assert invalid == 0

def test_role_category_lookup_row_count(con):
    count = con.execute("SELECT COUNT(*) FROM prod.role_category_lookup").fetchone()[0]
    assert count == 100, f"Expected 100 role codes, got {count}"

def test_program_category_lookup_row_count(con):
    count = con.execute("SELECT COUNT(*) FROM prod.program_category_lookup").fetchone()[0]
    assert count == 500, f"Expected 500 programs, got {count}"


# ── prod.role_transitions ──────────────────────────────────────────────────────

def test_prod_role_transitions_exists(con):
    count = con.execute("SELECT COUNT(*) FROM prod.role_transitions").fetchone()[0]
    assert count > 0

def test_prod_role_transitions_no_same_role(con):
    same = con.execute("""
        SELECT COUNT(*) FROM prod.role_transitions
        WHERE from_role_code = to_role_code
    """).fetchone()[0]
    assert same == 0

def test_prod_role_transitions_has_family(con):
    """Role family should be populated for known role codes."""
    missing = con.execute("""
        SELECT COUNT(*) FROM prod.role_transitions
        WHERE to_role_family IS NULL
    """).fetchone()[0]
    total = con.execute("SELECT COUNT(*) FROM prod.role_transitions").fetchone()[0]
    # Allow up to 5% missing (unknown role codes)
    assert missing / total < 0.05, f"Too many NULL to_role_family: {missing}/{total}"


# ── prod.role_transition_outcomes ─────────────────────────────────────────────

def test_prod_transition_outcomes_income_delta(con):
    """income_delta should equal post_income - pre_income."""
    mismatch = con.execute("""
        SELECT COUNT(*) FROM prod.role_transition_outcomes
        WHERE ABS(income_delta - (post_income - pre_income)) > 0.01
    """).fetchone()[0]
    assert mismatch == 0, f"{mismatch} rows where income_delta != post - pre"

def test_prod_transition_outcomes_no_null_delta(con):
    nulls = con.execute("""
        SELECT COUNT(*) FROM prod.role_transition_outcomes
        WHERE income_delta IS NULL
    """).fetchone()[0]
    assert nulls == 0


# ── prod.income_quarterly ─────────────────────────────────────────────────────

def test_prod_income_quarterly_exists(con):
    count = con.execute("SELECT COUNT(*) FROM prod.income_quarterly").fetchone()[0]
    assert count > 0

def test_prod_income_quarterly_valid_quarters(con):
    invalid = con.execute("""
        SELECT COUNT(*) FROM prod.income_quarterly
        WHERE quarter NOT IN (1, 2, 3, 4)
    """).fetchone()[0]
    assert invalid == 0


# ── prod.user_features ────────────────────────────────────────────────────────

def test_prod_user_features_exists(con):
    count = con.execute("SELECT COUNT(*) FROM prod.user_features").fetchone()[0]
    assert count > 0

def test_prod_user_features_income_bracket_values(con):
    valid = {"low", "lower_mid", "upper_mid", "high", "no_income_data"}
    rows = con.execute("SELECT DISTINCT income_bracket FROM prod.user_features").fetchall()
    found = {r[0] for r in rows if r[0] is not None}
    assert found.issubset(valid), f"Unexpected income brackets: {found - valid}"
