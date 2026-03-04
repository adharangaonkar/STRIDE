"""
scripts/transform/transitions.py

Builds role transition tables and income outcome tables in the prod schema.
Key output: prod.role_transition_outcomes — transitions paired with income
delta (pre vs post) used to label positive/negative interactions for LightFM.
"""

import logging
from duckdb_config import get_connection

log = logging.getLogger(__name__)

# Income window in days before/after transition date to compute pre/post income
INCOME_WINDOW_DAYS = 365


def load_role_transitions():
    """
    Build prod.role_transitions — one row per observed role transition per user.
    Enriches with role family/category from lookup.
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE prod.role_transitions AS
        SELECT
            jt.user_id,
            jt.from_role_code,
            jt.to_role_code,
            jt.transition_date,
            jt.employer_id,
            fr.role_family    AS from_role_family,
            fr.role_category  AS from_role_category,
            tr.role_family    AS to_role_family,
            tr.role_category  AS to_role_category
        FROM stage.job_transitions jt
        LEFT JOIN prod.role_category_lookup fr
            ON jt.from_role_code = fr.role_code
        LEFT JOIN prod.role_category_lookup tr
            ON jt.to_role_code = tr.role_code
    """)
    count = con.execute("SELECT COUNT(*) FROM prod.role_transitions").fetchone()[0]
    con.close()
    log.info("prod.role_transitions: %d rows", count)
    return count


def load_role_transition_outcomes():
    """
    Build prod.role_transition_outcomes — each transition joined with:
      - pre_income:  average quarterly real income in the year BEFORE transition
      - post_income: average quarterly real income in the year AFTER transition
      - income_delta: post_income - pre_income
      - income_delta_pct: percentage change

    Only transitions where both pre and post income windows have data are kept.
    """
    con = get_connection()
    con.execute(f"""
        CREATE OR REPLACE TABLE prod.role_transition_outcomes AS
        WITH pre_income AS (
            -- Average real quarterly income in the {INCOME_WINDOW_DAYS} days before transition
            SELECT
                rt.user_id,
                rt.from_role_code,
                rt.to_role_code,
                rt.transition_date,
                AVG(iq.income_amount_real) AS pre_income
            FROM prod.role_transitions rt
            JOIN stage.income_records iq
                ON rt.user_id = iq.user_id
                AND MAKE_DATE(iq.year, iq.quarter * 3, 1)
                    BETWEEN rt.transition_date - INTERVAL '{INCOME_WINDOW_DAYS} days'
                         AND rt.transition_date
            GROUP BY rt.user_id, rt.from_role_code, rt.to_role_code, rt.transition_date
        ),
        post_income AS (
            -- Average real quarterly income in the {INCOME_WINDOW_DAYS} days after transition
            SELECT
                rt.user_id,
                rt.from_role_code,
                rt.to_role_code,
                rt.transition_date,
                AVG(iq.income_amount_real) AS post_income
            FROM prod.role_transitions rt
            JOIN stage.income_records iq
                ON rt.user_id = iq.user_id
                AND MAKE_DATE(iq.year, iq.quarter * 3, 1)
                    BETWEEN rt.transition_date
                         AND rt.transition_date + INTERVAL '{INCOME_WINDOW_DAYS} days'
            GROUP BY rt.user_id, rt.from_role_code, rt.to_role_code, rt.transition_date
        )
        SELECT
            rt.user_id,
            rt.from_role_code,
            rt.to_role_code,
            rt.transition_date,
            rt.employer_id,
            rt.from_role_family,
            rt.from_role_category,
            rt.to_role_family,
            rt.to_role_category,
            pre.pre_income,
            post.post_income,
            ROUND(post.post_income - pre.pre_income, 2)          AS income_delta,
            CASE
                WHEN pre.pre_income > 0
                THEN ROUND(
                    (post.post_income - pre.pre_income) / pre.pre_income * 100,
                    2
                )
                ELSE NULL
            END                                                   AS income_delta_pct
        FROM prod.role_transitions rt
        JOIN pre_income pre
            ON rt.user_id         = pre.user_id
            AND rt.from_role_code  = pre.from_role_code
            AND rt.to_role_code    = pre.to_role_code
            AND rt.transition_date = pre.transition_date
        JOIN post_income post
            ON rt.user_id         = post.user_id
            AND rt.from_role_code  = post.from_role_code
            AND rt.to_role_code    = post.to_role_code
            AND rt.transition_date = post.transition_date
    """)
    count = con.execute("SELECT COUNT(*) FROM prod.role_transition_outcomes").fetchone()[0]
    con.close()
    log.info("prod.role_transition_outcomes: %d rows", count)
    return count
