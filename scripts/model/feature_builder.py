"""
scripts/model/feature_builder.py

Builds final model input tables in model_input schema and exports them
as parquet files for LightFM training. Also constructs the LightFM Dataset
object with user/item feature mappings.
"""

import os
import logging
import pickle

import pandas as pd
from duckdb_config import get_connection, get_processed_dir

log = logging.getLogger(__name__)

# Thresholds for labelling interactions
POSITIVE_INCOME_DELTA = 2000.0   # quarterly income increase threshold (real dollars)
NEGATIVE_INCOME_DELTA = -2000.0  # quarterly income decrease threshold (real dollars)


# ── Interaction tables ────────────────────────────────────────────────────────

def build_positive_interactions():
    """
    Build model_input.positive_interactions — transitions where income_delta
    exceeds POSITIVE_INCOME_DELTA. One row per (user_id, to_role_code).
    Weight = income_delta (used as interaction weight in LightFM).
    """
    con = get_connection()
    con.execute(f"""
        CREATE OR REPLACE TABLE model_input.positive_interactions AS
        SELECT
            user_id,
            to_role_code                        AS item_id,
            income_delta                        AS weight,
            income_delta_pct,
            transition_date
        FROM prod.role_transition_outcomes
        WHERE income_delta > {POSITIVE_INCOME_DELTA}
          AND income_delta IS NOT NULL
    """)
    count = con.execute("SELECT COUNT(*) FROM model_input.positive_interactions").fetchone()[0]
    con.close()
    log.info("model_input.positive_interactions: %d rows (threshold=+%.0f)", count, POSITIVE_INCOME_DELTA)
    return count


def build_negative_interactions():
    """
    Build model_input.negative_interactions — transitions where income_delta
    falls below NEGATIVE_INCOME_DELTA. Weight = abs(income_delta).
    """
    con = get_connection()
    con.execute(f"""
        CREATE OR REPLACE TABLE model_input.negative_interactions AS
        SELECT
            user_id,
            to_role_code                        AS item_id,
            ABS(income_delta)                   AS weight,
            income_delta_pct,
            transition_date
        FROM prod.role_transition_outcomes
        WHERE income_delta < {NEGATIVE_INCOME_DELTA}
          AND income_delta IS NOT NULL
    """)
    count = con.execute("SELECT COUNT(*) FROM model_input.negative_interactions").fetchone()[0]
    con.close()
    log.info("model_input.negative_interactions: %d rows (threshold=%.0f)", count, NEGATIVE_INCOME_DELTA)
    return count


# ── Feature matrices ──────────────────────────────────────────────────────────

def build_user_feature_matrix():
    """
    Build model_input.user_feature_matrix — one row per user with all
    LightFM user features as columns. Features:
      education_level, age_bucket, urban_rural, income_bracket,
      most_recent_employer_size
    NULL values are filled with 'unknown'.
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE model_input.user_feature_matrix AS
        SELECT
            user_id,
            COALESCE(education_level,          'unknown') AS education_level,
            COALESCE(age_bucket,               'unknown') AS age_bucket,
            COALESCE(urban_rural,              'unknown') AS urban_rural,
            COALESCE(income_bracket,           'unknown') AS income_bracket,
            COALESCE(most_recent_employer_size,'unknown') AS employer_size,
            COALESCE(total_credentials,        0)         AS total_credentials,
            COALESCE(total_programs_completed, 0)         AS total_programs_completed,
            COALESCE(total_benefit_claims,     0)         AS total_benefit_claims
        FROM prod.user_features
    """)
    count = con.execute("SELECT COUNT(*) FROM model_input.user_feature_matrix").fetchone()[0]
    con.close()
    log.info("model_input.user_feature_matrix: %d rows", count)
    return count


def build_item_feature_matrix():
    """
    Build model_input.item_feature_matrix — one row per role code with
    LightFM item features:
      role_family, role_category, median_income_real, typical_education
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE model_input.item_feature_matrix AS
        WITH role_income AS (
            -- Median real income per destination role from transition outcomes
            SELECT
                to_role_code                            AS role_code,
                MEDIAN(post_income)                     AS median_income_real
            FROM prod.role_transition_outcomes
            WHERE post_income IS NOT NULL
            GROUP BY to_role_code
        ),
        role_education AS (
            -- Most common education level among users who transitioned TO this role
            SELECT
                rto.to_role_code                        AS role_code,
                MODE() WITHIN GROUP (ORDER BY uf.education_level) AS typical_education
            FROM prod.role_transition_outcomes rto
            JOIN prod.user_features uf
                ON rto.user_id = uf.user_id
            WHERE uf.education_level IS NOT NULL
            GROUP BY rto.to_role_code
        )
        SELECT
            rc.role_code,
            rc.role_family,
            rc.role_category,
            COALESCE(ri.median_income_real, 0)          AS median_income_real,
            COALESCE(re.typical_education, 'unknown')   AS typical_education
        FROM prod.role_category_lookup rc
        LEFT JOIN role_income ri
            ON rc.role_code = ri.role_code
        LEFT JOIN role_education re
            ON rc.role_code = re.role_code
    """)
    count = con.execute("SELECT COUNT(*) FROM model_input.item_feature_matrix").fetchone()[0]
    con.close()
    log.info("model_input.item_feature_matrix: %d rows", count)
    return count


# ── Combined model input tables ───────────────────────────────────────────────

def build_model_input_role_transitions():
    """
    Build model_input.model_input_role_transitions — final combined table
    joining positive/negative interactions with user and item features.
    Includes an interaction_type column: 'positive' or 'negative'.
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE model_input.model_input_role_transitions AS
        SELECT
            p.user_id,
            p.item_id,
            p.weight,
            p.income_delta_pct,
            'positive'                          AS interaction_type,
            uf.education_level,
            uf.age_bucket,
            uf.urban_rural,
            uf.income_bracket,
            uf.employer_size,
            itf.role_family,
            itf.role_category,
            itf.median_income_real,
            itf.typical_education
        FROM model_input.positive_interactions p
        LEFT JOIN model_input.user_feature_matrix uf
            ON p.user_id = uf.user_id
        LEFT JOIN model_input.item_feature_matrix itf
            ON p.item_id = itf.role_code

        UNION ALL

        SELECT
            n.user_id,
            n.item_id,
            n.weight,
            n.income_delta_pct,
            'negative'                          AS interaction_type,
            uf.education_level,
            uf.age_bucket,
            uf.urban_rural,
            uf.income_bracket,
            uf.employer_size,
            itf.role_family,
            itf.role_category,
            itf.median_income_real,
            itf.typical_education
        FROM model_input.negative_interactions n
        LEFT JOIN model_input.user_feature_matrix uf
            ON n.user_id = uf.user_id
        LEFT JOIN model_input.item_feature_matrix itf
            ON n.item_id = itf.role_code
    """)
    count = con.execute("SELECT COUNT(*) FROM model_input.model_input_role_transitions").fetchone()[0]
    con.close()
    log.info("model_input.model_input_role_transitions: %d rows", count)
    return count


def build_model_input_program_outcomes():
    """
    Build model_input.model_input_program_outcomes — program completion
    outcomes table joining user features with program category.
    Only includes users who completed a program (pass_flag = 1).
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE model_input.model_input_program_outcomes AS
        SELECT
            pc.user_id,
            pc.program_id,
            pc.completion_duration_days,
            pc.pass_flag,
            pl.program_type,
            pl.credential_category,
            uf.education_level,
            uf.age_bucket,
            uf.urban_rural,
            uf.income_bracket
        FROM stage.program_completion pc
        LEFT JOIN prod.program_category_lookup pl
            ON pc.program_id = pl.program_id
        LEFT JOIN model_input.user_feature_matrix uf
            ON pc.user_id = uf.user_id
        WHERE pc.pass_flag = 1
          AND pc.program_id IS NOT NULL
    """)
    count = con.execute("SELECT COUNT(*) FROM model_input.model_input_program_outcomes").fetchone()[0]
    con.close()
    log.info("model_input.model_input_program_outcomes: %d rows", count)
    return count


# ── Validation ────────────────────────────────────────────────────────────────

def validate_model_inputs() -> dict:
    """
    Check class balance, null rates, and row counts. Log a report.
    Returns a summary dict.
    """
    con = get_connection()

    pos_count = con.execute("SELECT COUNT(*) FROM model_input.positive_interactions").fetchone()[0]
    neg_count = con.execute("SELECT COUNT(*) FROM model_input.negative_interactions").fetchone()[0]
    total = pos_count + neg_count

    balance_ratio = round(pos_count / neg_count, 3) if neg_count > 0 else None

    # Null rate on user_feature_matrix key columns
    null_checks = {}
    for col in ["education_level", "age_bucket", "income_bracket"]:
        null_count = con.execute(
            f"SELECT COUNT(*) FROM model_input.user_feature_matrix WHERE {col} = 'unknown'"
        ).fetchone()[0]
        total_users = con.execute("SELECT COUNT(*) FROM model_input.user_feature_matrix").fetchone()[0]
        null_checks[col] = round(null_count / total_users, 4) if total_users > 0 else None

    con.close()

    report = {
        "positive_interactions": pos_count,
        "negative_interactions": neg_count,
        "total_interactions": total,
        "pos_neg_ratio": balance_ratio,
        "unknown_rates": null_checks,
    }

    log.info("=== Model Input Validation ===")
    log.info("Positive interactions : %d", pos_count)
    log.info("Negative interactions : %d", neg_count)
    log.info("Total                 : %d", total)
    log.info("Pos/Neg ratio         : %s", balance_ratio)
    for col, rate in null_checks.items():
        log.info("Unknown rate %-20s: %s", col, rate)

    return report


# ── Export to parquet ─────────────────────────────────────────────────────────

def export_to_parquet():
    """
    Export model input tables from DuckDB to parquet files in data/processed/.
    """
    processed_dir = get_processed_dir()
    os.makedirs(processed_dir, exist_ok=True)

    tables = [
        "positive_interactions",
        "negative_interactions",
        "user_feature_matrix",
        "item_feature_matrix",
        "model_input_role_transitions",
        "model_input_program_outcomes",
    ]

    con = get_connection()
    for table in tables:
        out_path = os.path.join(processed_dir, f"{table}.parquet")
        con.execute(f"""
            COPY model_input.{table}
            TO '{out_path}' (FORMAT PARQUET)
        """)
        log.info("Exported model_input.%s → %s", table, out_path)
    con.close()
