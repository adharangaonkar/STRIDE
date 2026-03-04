"""
scripts/transform/staging.py

Reads from raw schema views and writes cleaned, normalized tables into stage schema.
All null-like strings ('None', 'NaT', 'N/A', 'nan', 'NaN', '') are coerced to SQL NULL.
"""

import logging
from duckdb_config import get_connection

log = logging.getLogger(__name__)

# Null-like string values to treat as NULL across all string columns
NULL_LIKE = ("'None'", "'NaT'", "'N/A'", "'nan'", "'NaN'", "''", "'  '")


def _null_str(col: str) -> str:
    """SQL expression: return NULL if col matches any null-like string, else TRIM(col)."""
    conditions = " OR ".join(f"TRIM({col}) = {v}" for v in NULL_LIKE)
    return f"CASE WHEN {col} IS NULL OR {conditions} THEN NULL ELSE TRIM({col}) END"


def stage_user_profiles():
    """
    Clean user_profiles into stage.user_profiles.
    - Standardize education_level to known values, set unknown to NULL
    - Cast birth_year to INTEGER
    - Null-clean gender, region_code
    """
    valid_education = (
        "'less_than_hs'", "'high_school'", "'some_college'",
        "'associate'", "'bachelor'", "'master'", "'doctoral'"
    )
    valid_list = ", ".join(valid_education)

    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE stage.user_profiles AS
        SELECT
            user_id,
            TRY_CAST(birth_year AS INTEGER)                         AS birth_year,
            {region}                                                AS region_code,
            {gender}                                                AS gender,
            CASE
                WHEN {edu} IN ({valid})
                THEN {edu}
                ELSE NULL
            END                                                     AS education_level
        FROM raw.user_profiles
        WHERE user_id IS NOT NULL
    """.format(
        region=_null_str("region_code"),
        gender=_null_str("gender"),
        edu=_null_str("education_level"),
        valid=valid_list,
    ))
    count = con.execute("SELECT COUNT(*) FROM stage.user_profiles").fetchone()[0]
    con.close()
    log.info("stage.user_profiles: %d rows", count)
    return count


def stage_activity_records():
    """
    Clean activity_records into stage.activity_records.
    - Trim and null-clean activity_type
    - Parse activity_date as DATE
    - Cast duration_days to INTEGER
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE stage.activity_records AS
        SELECT
            user_id,
            TRY_CAST(activity_date AS DATE)         AS activity_date,
            {activity_type}                         AS activity_type,
            TRY_CAST(duration_days AS INTEGER)      AS duration_days
        FROM raw.activity_records
        WHERE user_id IS NOT NULL
          AND activity_date IS NOT NULL
    """.format(activity_type=_null_str("activity_type")))
    count = con.execute("SELECT COUNT(*) FROM stage.activity_records").fetchone()[0]
    con.close()
    log.info("stage.activity_records: %d rows", count)
    return count


def stage_credential_history():
    """
    Clean credential_history into stage.credential_history.
    - Normalize credential_type and field_code
    - Parse completion_date as DATE
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE stage.credential_history AS
        SELECT
            user_id,
            {credential_type}                           AS credential_type,
            TRY_CAST(completion_date AS DATE)           AS completion_date,
            {field_code}                                AS field_code
        FROM raw.credential_history
        WHERE user_id IS NOT NULL
          AND completion_date IS NOT NULL
    """.format(
        credential_type=_null_str("credential_type"),
        field_code=_null_str("field_code"),
    ))
    count = con.execute("SELECT COUNT(*) FROM stage.credential_history").fetchone()[0]
    con.close()
    log.info("stage.credential_history: %d rows", count)
    return count


def stage_program_completion():
    """
    Clean program_completion into stage.program_completion.
    - Parse start_date and end_date as DATE
    - Derive completion_duration_days (NULL if end < start)
    - Cast pass_flag to INTEGER
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE stage.program_completion AS
        SELECT
            user_id,
            {program_id}                                AS program_id,
            TRY_CAST(start_date AS DATE)                AS start_date,
            TRY_CAST(end_date AS DATE)                  AS end_date,
            CASE
                WHEN TRY_CAST(end_date AS DATE) >= TRY_CAST(start_date AS DATE)
                THEN DATEDIFF('day',
                        TRY_CAST(start_date AS DATE),
                        TRY_CAST(end_date AS DATE))
                ELSE NULL
            END                                         AS completion_duration_days,
            TRY_CAST(pass_flag AS INTEGER)              AS pass_flag
        FROM raw.program_completion
        WHERE user_id IS NOT NULL
          AND start_date IS NOT NULL
    """.format(program_id=_null_str("program_id")))
    count = con.execute("SELECT COUNT(*) FROM stage.program_completion").fetchone()[0]
    con.close()
    log.info("stage.program_completion: %d rows", count)
    return count


def stage_job_transitions():
    """
    Clean job_transitions into stage.job_transitions.
    - Validate from_role_code and to_role_code are non-null
    - Filter rows where from_role == to_role (no real transition)
    - Parse transition_date as DATE
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE stage.job_transitions AS
        SELECT
            user_id,
            {from_role}                                 AS from_role_code,
            {to_role}                                   AS to_role_code,
            TRY_CAST(transition_date AS DATE)           AS transition_date,
            {employer_id}                               AS employer_id
        FROM raw.job_transitions
        WHERE user_id IS NOT NULL
          AND from_role_code IS NOT NULL
          AND to_role_code IS NOT NULL
          AND TRIM(from_role_code) != TRIM(to_role_code)
          AND transition_date IS NOT NULL
    """.format(
        from_role=_null_str("from_role_code"),
        to_role=_null_str("to_role_code"),
        employer_id=_null_str("employer_id"),
    ))
    count = con.execute("SELECT COUNT(*) FROM stage.job_transitions").fetchone()[0]
    con.close()
    log.info("stage.job_transitions: %d rows", count)
    return count


def stage_income_records():
    """
    Clean and inflation-adjust income_records into stage.income_records.
    - Union already handled by raw view
    - Apply inflation multiplier to convert nominal income to 2024 constant dollars
    - Cast types, filter negative income
    """
    # Simple CPI-based multipliers relative to 2024 (approximate)
    inflation_multipliers = {
        2010: 1.35, 2011: 1.31, 2012: 1.28, 2013: 1.26, 2014: 1.24,
        2015: 1.23, 2016: 1.21, 2017: 1.18, 2018: 1.14, 2019: 1.11,
        2020: 1.09, 2021: 1.04, 2022: 1.00, 2023: 0.97, 2024: 1.00,
    }

    # Build a CASE expression for the multiplier
    case_expr = "CASE\n"
    for yr, mult in inflation_multipliers.items():
        case_expr += f"        WHEN year = {yr} THEN {mult}\n"
    case_expr += "        ELSE 1.0\n    END"

    con = get_connection()
    con.execute(f"""
        CREATE OR REPLACE TABLE stage.income_records AS
        SELECT
            user_id,
            TRY_CAST(year AS INTEGER)                   AS year,
            TRY_CAST(quarter AS INTEGER)                AS quarter,
            employer_id,
            TRY_CAST(income_amount AS DOUBLE)           AS income_amount_nominal,
            ROUND(
                TRY_CAST(income_amount AS DOUBLE) * ({case_expr}),
                2
            )                                           AS income_amount_real
        FROM raw.income_records
        WHERE user_id IS NOT NULL
          AND year IS NOT NULL
          AND quarter IS NOT NULL
          AND TRY_CAST(income_amount AS DOUBLE) IS NOT NULL
          AND TRY_CAST(income_amount AS DOUBLE) >= 0
    """)
    count = con.execute("SELECT COUNT(*) FROM stage.income_records").fetchone()[0]
    con.close()
    log.info("stage.income_records: %d rows", count)
    return count


def stage_benefit_claims():
    """
    Clean benefit_claims into stage.benefit_claims.
    - Parse claim_start and claim_end as DATE
    - Derive claim_duration_days
    - Normalize claim_category
    - Cast weekly_benefit to DOUBLE
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE stage.benefit_claims AS
        SELECT
            user_id,
            TRY_CAST(claim_start AS DATE)               AS claim_start,
            TRY_CAST(claim_end AS DATE)                 AS claim_end,
            CASE
                WHEN TRY_CAST(claim_end AS DATE) >= TRY_CAST(claim_start AS DATE)
                THEN DATEDIFF('day',
                        TRY_CAST(claim_start AS DATE),
                        TRY_CAST(claim_end AS DATE))
                ELSE NULL
            END                                         AS claim_duration_days,
            {claim_category}                            AS claim_category,
            TRY_CAST(weekly_benefit AS DOUBLE)          AS weekly_benefit
        FROM raw.benefit_claims
        WHERE user_id IS NOT NULL
          AND claim_start IS NOT NULL
    """.format(claim_category=_null_str("claim_category")))
    count = con.execute("SELECT COUNT(*) FROM stage.benefit_claims").fetchone()[0]
    con.close()
    log.info("stage.benefit_claims: %d rows", count)
    return count


def stage_training_programs():
    """
    Clean training_programs into stage.training_programs.
    - Null-clean provider_id and program_id
    - Parse start_date as DATE
    - Cast completion_flag to INTEGER
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE stage.training_programs AS
        SELECT
            user_id,
            {program_id}                                AS program_id,
            {provider_id}                               AS provider_id,
            TRY_CAST(start_date AS DATE)                AS start_date,
            TRY_CAST(completion_flag AS INTEGER)        AS completion_flag
        FROM raw.training_programs
        WHERE user_id IS NOT NULL
          AND start_date IS NOT NULL
    """.format(
        program_id=_null_str("program_id"),
        provider_id=_null_str("provider_id"),
    ))
    count = con.execute("SELECT COUNT(*) FROM stage.training_programs").fetchone()[0]
    con.close()
    log.info("stage.training_programs: %d rows", count)
    return count


def validate_stage_counts() -> dict:
    """
    Compare raw vs stage row counts for all tables.
    Logs discrepancies and returns a summary dict.
    """
    tables = [
        "user_profiles", "activity_records", "credential_history",
        "program_completion", "job_transitions", "income_records",
        "benefit_claims", "training_programs",
    ]
    con = get_connection()
    results = {}
    for t in tables:
        try:
            raw_count = con.execute(f"SELECT COUNT(*) FROM raw.{t}").fetchone()[0]
        except Exception:
            raw_count = None
        try:
            stage_count = con.execute(f"SELECT COUNT(*) FROM stage.{t}").fetchone()[0]
        except Exception:
            stage_count = None

        dropped = (raw_count - stage_count) if (raw_count and stage_count) else None
        results[t] = {"raw": raw_count, "stage": stage_count, "dropped": dropped}
        log.info(
            "%-25s raw=%-8s stage=%-8s dropped=%s",
            t,
            raw_count,
            stage_count,
            dropped,
        )
    con.close()
    return results
