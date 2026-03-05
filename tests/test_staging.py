"""
tests/test_staging.py

Validates that DAG 2 staging functions produce clean, correctly-typed
tables in the stage schema. Assumes DAG 1 has already been run.
"""

import pytest
from duckdb_config import get_connection

VALID_EDUCATION = {
    "less_than_hs", "high_school", "some_college",
    "associate", "bachelor", "master", "doctoral"
}


@pytest.fixture(scope="module")
def con():
    c = get_connection()
    yield c
    c.close()


# ── user_profiles ──────────────────────────────────────────────────────────────

def test_stage_user_profiles_exists(con):
    count = con.execute("SELECT COUNT(*) FROM stage.user_profiles").fetchone()[0]
    assert count > 0

def test_stage_user_profiles_no_null_user_id(con):
    nulls = con.execute(
        "SELECT COUNT(*) FROM stage.user_profiles WHERE user_id IS NULL"
    ).fetchone()[0]
    assert nulls == 0

def test_stage_user_profiles_education_valid(con):
    """All non-null education_level values must be in the valid set."""
    invalid = con.execute("""
        SELECT COUNT(*) FROM stage.user_profiles
        WHERE education_level IS NOT NULL
          AND education_level NOT IN (
            'less_than_hs','high_school','some_college',
            'associate','bachelor','master','doctoral'
          )
    """).fetchone()[0]
    assert invalid == 0, f"{invalid} rows with invalid education_level"

def test_stage_user_profiles_birth_year_type(con):
    """birth_year should cast cleanly to integer range."""
    out_of_range = con.execute("""
        SELECT COUNT(*) FROM stage.user_profiles
        WHERE birth_year < 1900 OR birth_year > 2010
    """).fetchone()[0]
    assert out_of_range == 0


# ── activity_records ───────────────────────────────────────────────────────────

def test_stage_activity_records_exists(con):
    count = con.execute("SELECT COUNT(*) FROM stage.activity_records").fetchone()[0]
    assert count > 0

def test_stage_activity_records_no_null_date(con):
    nulls = con.execute(
        "SELECT COUNT(*) FROM stage.activity_records WHERE activity_date IS NULL"
    ).fetchone()[0]
    assert nulls == 0


# ── job_transitions ────────────────────────────────────────────────────────────

def test_stage_job_transitions_no_same_role(con):
    """Staging must have filtered out from_role == to_role rows."""
    same = con.execute("""
        SELECT COUNT(*) FROM stage.job_transitions
        WHERE from_role_code = to_role_code
    """).fetchone()[0]
    assert same == 0, f"{same} same-role transitions should have been filtered"

def test_stage_job_transitions_no_null_roles(con):
    nulls = con.execute("""
        SELECT COUNT(*) FROM stage.job_transitions
        WHERE from_role_code IS NULL OR to_role_code IS NULL
    """).fetchone()[0]
    assert nulls == 0


# ── income_records ─────────────────────────────────────────────────────────────

def test_stage_income_records_no_negative_income(con):
    neg = con.execute("""
        SELECT COUNT(*) FROM stage.income_records
        WHERE income_amount_nominal < 0
    """).fetchone()[0]
    assert neg == 0

def test_stage_income_records_has_real_column(con):
    cols = [r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema='stage' AND table_name='income_records'"
    ).fetchall()]
    assert "income_amount_real" in cols

def test_stage_income_records_real_gt_zero(con):
    """All real income values should be non-negative."""
    neg = con.execute("""
        SELECT COUNT(*) FROM stage.income_records
        WHERE income_amount_real < 0
    """).fetchone()[0]
    assert neg == 0


# ── program_completion ─────────────────────────────────────────────────────────

def test_stage_program_completion_duration_non_negative(con):
    neg = con.execute("""
        SELECT COUNT(*) FROM stage.program_completion
        WHERE completion_duration_days IS NOT NULL
          AND completion_duration_days < 0
    """).fetchone()[0]
    assert neg == 0, "completion_duration_days should never be negative"


# ── benefit_claims ─────────────────────────────────────────────────────────────

def test_stage_benefit_claims_duration_non_negative(con):
    neg = con.execute("""
        SELECT COUNT(*) FROM stage.benefit_claims
        WHERE claim_duration_days IS NOT NULL
          AND claim_duration_days < 0
    """).fetchone()[0]
    assert neg == 0


# ── null-like strings removed ─────────────────────────────────────────────────

def test_stage_no_null_like_strings(con):
    """None of the stage tables should contain null-like string values."""
    null_like = ("'None'", "'NaT'", "'N/A'", "'nan'", "'NaN'", "''")
    checks = [
        ("stage.user_profiles",    "education_level"),
        ("stage.activity_records", "activity_type"),
        ("stage.training_programs","provider_id"),
    ]
    for table, col in checks:
        for val in null_like:
            count = con.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {col} = {val}"
            ).fetchone()[0]
            assert count == 0, f"{table}.{col} contains null-like value {val}"
