"""
tests/test_synthetic_data.py

Validates that generate_synthetic_data.py produces the expected parquet files
with correct schemas, row counts, and key constraints.
"""

import os
import glob
import pytest
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


def parquet(filename):
    return pd.read_parquet(os.path.join(RAW_DIR, filename))


# ── File existence ─────────────────────────────────────────────────────────────

def test_user_profiles_exists():
    assert os.path.exists(os.path.join(RAW_DIR, "user_profiles.parquet"))

def test_activity_records_exists():
    assert os.path.exists(os.path.join(RAW_DIR, "activity_records.parquet"))

def test_credential_history_exists():
    assert os.path.exists(os.path.join(RAW_DIR, "credential_history.parquet"))

def test_program_completion_exists():
    assert os.path.exists(os.path.join(RAW_DIR, "program_completion.parquet"))

def test_job_transitions_exists():
    assert os.path.exists(os.path.join(RAW_DIR, "job_transitions.parquet"))

def test_benefit_claims_exists():
    assert os.path.exists(os.path.join(RAW_DIR, "benefit_claims.parquet"))

def test_training_programs_exists():
    assert os.path.exists(os.path.join(RAW_DIR, "training_programs.parquet"))

def test_income_records_yearly_files():
    files = glob.glob(os.path.join(RAW_DIR, "income_records_*.parquet"))
    assert len(files) == 15, f"Expected 15 income files, found {len(files)}"


# ── Schema checks ──────────────────────────────────────────────────────────────

def test_user_profiles_columns():
    df = parquet("user_profiles.parquet")
    assert set(["user_id", "birth_year", "region_code", "gender", "education_level"]).issubset(df.columns)

def test_activity_records_columns():
    df = parquet("activity_records.parquet")
    assert set(["user_id", "activity_date", "activity_type", "duration_days"]).issubset(df.columns)

def test_job_transitions_columns():
    df = parquet("job_transitions.parquet")
    assert set(["user_id", "from_role_code", "to_role_code", "transition_date", "employer_id"]).issubset(df.columns)

def test_income_records_columns():
    files = glob.glob(os.path.join(RAW_DIR, "income_records_*.parquet"))
    df = pd.read_parquet(files[0])
    assert set(["user_id", "year", "quarter", "employer_id", "income_amount"]).issubset(df.columns)


# ── Row count checks ───────────────────────────────────────────────────────────

def test_user_profiles_row_count():
    df = parquet("user_profiles.parquet")
    assert len(df) == 5_000, f"Expected 5000 users, got {len(df)}"

def test_user_profiles_unique_ids():
    df = parquet("user_profiles.parquet")
    assert df["user_id"].nunique() == len(df), "user_id should be unique in user_profiles"

def test_activity_records_nonempty():
    df = parquet("activity_records.parquet")
    assert len(df) > 0

def test_job_transitions_nonempty():
    df = parquet("job_transitions.parquet")
    assert len(df) > 0


# ── Data quality edge cases ────────────────────────────────────────────────────

def test_user_profiles_has_null_like_education():
    """Synthetic data should contain intentional null-like education strings."""
    df = parquet("user_profiles.parquet")
    null_like = {"N/A", "nan", "NaT", "", "None"}
    bad = df["education_level"].dropna().isin(null_like).sum()
    assert bad > 0, "Expected some null-like education_level strings for pipeline testing"

def test_job_transitions_has_same_role_rows():
    """Synthetic data should contain some from_role == to_role rows (to be filtered in staging)."""
    df = parquet("job_transitions.parquet")
    same = (df["from_role_code"] == df["to_role_code"]).sum()
    assert same > 0, "Expected some same-role transitions for pipeline edge case testing"

def test_income_records_has_nulls():
    """Some income_amount values should be null."""
    files = glob.glob(os.path.join(RAW_DIR, "income_records_*.parquet"))
    dfs = [pd.read_parquet(f) for f in files]
    combined = pd.concat(dfs)
    assert combined["income_amount"].isna().sum() > 0, "Expected some null income_amount values"

def test_user_id_format():
    df = parquet("user_profiles.parquet")
    assert df["user_id"].str.match(r"^U\d{6}$").all(), "user_id format should be U000001–U005000"
