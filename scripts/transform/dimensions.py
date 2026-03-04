"""
scripts/transform/dimensions.py

Builds dimension tables and base prod tables from stage schema.
All tables land in the 'prod' schema.
"""

import logging
from duckdb_config import get_connection

log = logging.getLogger(__name__)


# ── Lookup tables ─────────────────────────────────────────────────────────────

def load_region_lookup():
    """
    Build prod.region_lookup — maps region codes to names and rural/urban flag.
    Hardcoded since region codes are synthetic.
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE prod.region_lookup AS
        SELECT * FROM (VALUES
            ('R01', 'Northeast',       'urban'),
            ('R02', 'Mid-Atlantic',    'urban'),
            ('R03', 'Southeast',       'mixed'),
            ('R04', 'South',           'rural'),
            ('R05', 'Midwest',         'mixed'),
            ('R06', 'Great Lakes',     'urban'),
            ('R07', 'Plains',          'rural'),
            ('R08', 'Mountain',        'rural'),
            ('R09', 'Southwest',       'mixed'),
            ('R10', 'Pacific Coast',   'urban'),
            ('R11', 'Northwest',       'mixed'),
            ('R12', 'Alaska',          'rural'),
            ('R13', 'Hawaii',          'mixed'),
            ('R14', 'Central',         'rural'),
            ('R15', 'Appalachia',      'rural'),
            ('R16', 'Gulf Coast',      'mixed'),
            ('R17', 'Great Plains',    'rural'),
            ('R18', 'Interior West',   'rural'),
            ('R19', 'New England',     'urban'),
            ('R20', 'Mid-South',       'mixed')
        ) AS t(region_code, region_name, urban_rural)
    """)
    count = con.execute("SELECT COUNT(*) FROM prod.region_lookup").fetchone()[0]
    con.close()
    log.info("prod.region_lookup: %d rows", count)
    return count


def load_role_category_lookup():
    """
    Build prod.role_category_lookup — maps role codes to role families and categories.
    Role codes ROLE001–ROLE100 are assigned to 10 families of 10 roles each.
    """
    role_families = [
        ("Healthcare",      ["clinical", "administrative"]),
        ("Technology",      ["software", "infrastructure"]),
        ("Trades",          ["construction", "manufacturing"]),
        ("Education",       ["teaching", "support"]),
        ("Finance",         ["accounting", "advisory"]),
        ("Logistics",       ["transport", "warehousing"]),
        ("Retail",          ["sales", "management"]),
        ("Public Service",  ["administration", "enforcement"]),
        ("Hospitality",     ["service", "management"]),
        ("Agriculture",     ["production", "operations"]),
    ]

    rows = []
    role_num = 1
    for family, categories in role_families:
        for i, category in enumerate(categories):
            for _ in range(5):  # 5 roles per category
                rows.append(
                    f"('ROLE{str(role_num).zfill(3)}', '{family}', '{category}')"
                )
                role_num += 1

    values_sql = ",\n            ".join(rows)

    con = get_connection()
    con.execute(f"""
        CREATE OR REPLACE TABLE prod.role_category_lookup AS
        SELECT * FROM (VALUES
            {values_sql}
        ) AS t(role_code, role_family, role_category)
    """)
    count = con.execute("SELECT COUNT(*) FROM prod.role_category_lookup").fetchone()[0]
    con.close()
    log.info("prod.role_category_lookup: %d rows", count)
    return count


def load_program_category_lookup():
    """
    Build prod.program_category_lookup — maps program IDs to types and credential categories.
    500 programs across 5 types and 4 credential categories.
    """
    program_types = ["vocational", "academic", "certification", "apprenticeship", "online"]
    credential_categories = ["trade", "professional", "academic", "digital"]

    rows = []
    for i in range(1, 501):
        prog_id = f"PROG{str(i).zfill(4)}"
        ptype = program_types[(i - 1) % len(program_types)]
        cred = credential_categories[(i - 1) % len(credential_categories)]
        rows.append(f"('{prog_id}', '{ptype}', '{cred}')")

    values_sql = ",\n            ".join(rows)

    con = get_connection()
    con.execute(f"""
        CREATE OR REPLACE TABLE prod.program_category_lookup AS
        SELECT * FROM (VALUES
            {values_sql}
        ) AS t(program_id, program_type, credential_category)
    """)
    count = con.execute("SELECT COUNT(*) FROM prod.program_category_lookup").fetchone()[0]
    con.close()
    log.info("prod.program_category_lookup: %d rows", count)
    return count


# ── Base tables ───────────────────────────────────────────────────────────────

def load_base_tables():
    """
    Build prod.users — master user table joining stage.user_profiles
    with region and education enrichment. One row per user.
    Also loads the three lookup tables.
    """
    load_region_lookup()
    load_role_category_lookup()
    load_program_category_lookup()

    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE prod.users AS
        SELECT
            u.user_id,
            u.birth_year,
            DATE_PART('year', CURRENT_DATE) - u.birth_year   AS age,
            u.gender,
            u.education_level,
            u.region_code,
            r.region_name,
            r.urban_rural
        FROM stage.user_profiles u
        LEFT JOIN prod.region_lookup r
            ON u.region_code = r.region_code
    """)
    count = con.execute("SELECT COUNT(*) FROM prod.users").fetchone()[0]
    con.close()
    log.info("prod.users: %d rows", count)
    return count


# ── Dimension tables ──────────────────────────────────────────────────────────

def load_dim_user_age():
    """
    Build prod.dim_user_age — age bucket dimension derived from prod.users.
    Buckets: 18-24, 25-34, 35-44, 45-54, 55-64, 65+
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE prod.dim_user_age AS
        SELECT
            user_id,
            age,
            CASE
                WHEN age < 18             THEN 'under_18'
                WHEN age BETWEEN 18 AND 24 THEN '18_24'
                WHEN age BETWEEN 25 AND 34 THEN '25_34'
                WHEN age BETWEEN 35 AND 44 THEN '35_44'
                WHEN age BETWEEN 45 AND 54 THEN '45_54'
                WHEN age BETWEEN 55 AND 64 THEN '55_64'
                ELSE                           '65_plus'
            END AS age_bucket
        FROM prod.users
        WHERE age IS NOT NULL
    """)
    count = con.execute("SELECT COUNT(*) FROM prod.dim_user_age").fetchone()[0]
    con.close()
    log.info("prod.dim_user_age: %d rows", count)
    return count


def load_dim_region():
    """
    Build prod.dim_region — one row per region code with classification.
    Derived from prod.region_lookup.
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE prod.dim_region AS
        SELECT
            region_code,
            region_name,
            urban_rural,
            CASE urban_rural
                WHEN 'urban' THEN 1
                WHEN 'mixed' THEN 2
                WHEN 'rural' THEN 3
                ELSE NULL
            END AS urban_rural_rank
        FROM prod.region_lookup
    """)
    count = con.execute("SELECT COUNT(*) FROM prod.dim_region").fetchone()[0]
    con.close()
    log.info("prod.dim_region: %d rows", count)
    return count


def load_dim_employer():
    """
    Build prod.dim_employer — employer size and industry dimension.
    Derived from income_records employer distribution (synthetic bucketing).
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE prod.dim_employer AS
        SELECT
            employer_id,
            -- Bucket employer size by numeric suffix of employer_id
            CASE
                WHEN CAST(REGEXP_REPLACE(employer_id, '[^0-9]', '', 'g') AS INTEGER) <= 1000
                    THEN 'small'
                WHEN CAST(REGEXP_REPLACE(employer_id, '[^0-9]', '', 'g') AS INTEGER) <= 3000
                    THEN 'medium'
                ELSE 'large'
            END AS employer_size,
            -- Assign industry by modulo
            CASE (CAST(REGEXP_REPLACE(employer_id, '[^0-9]', '', 'g') AS INTEGER) % 8)
                WHEN 0 THEN 'healthcare'
                WHEN 1 THEN 'technology'
                WHEN 2 THEN 'manufacturing'
                WHEN 3 THEN 'retail'
                WHEN 4 THEN 'finance'
                WHEN 5 THEN 'logistics'
                WHEN 6 THEN 'education'
                WHEN 7 THEN 'public_service'
            END AS industry
        FROM (
            SELECT DISTINCT employer_id
            FROM stage.income_records
            WHERE employer_id IS NOT NULL
        ) t
    """)
    count = con.execute("SELECT COUNT(*) FROM prod.dim_employer").fetchone()[0]
    con.close()
    log.info("prod.dim_employer: %d rows", count)
    return count


# ── Income quarterly aggregate ────────────────────────────────────────────────

def load_income_quarterly_aggregate():
    """
    Build prod.income_quarterly — one row per user per year per quarter.
    Joins with employer dimension to add employer context.
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE prod.income_quarterly AS
        SELECT
            i.user_id,
            i.year,
            i.quarter,
            i.employer_id,
            e.employer_size,
            e.industry,
            i.income_amount_nominal,
            i.income_amount_real,
            CASE WHEN i.income_amount_real > 0 THEN 1 ELSE 0 END AS is_employed
        FROM stage.income_records i
        LEFT JOIN prod.dim_employer e
            ON i.employer_id = e.employer_id
    """)
    count = con.execute("SELECT COUNT(*) FROM prod.income_quarterly").fetchone()[0]
    con.close()
    log.info("prod.income_quarterly: %d rows", count)
    return count


# ── User features combined ────────────────────────────────────────────────────

def load_user_features_combined():
    """
    Build prod.user_features — wide feature table combining all dimensions.
    One row per user. Used as input to LightFM user feature matrix.
    """
    con = get_connection()
    con.execute("""
        CREATE OR REPLACE TABLE prod.user_features AS
        SELECT
            u.user_id,
            u.age,
            a.age_bucket,
            u.education_level,
            u.gender,
            u.region_code,
            r.urban_rural,

            -- Prior income bracket from most recent year of income data
            CASE
                WHEN avg_annual_income IS NULL        THEN 'no_income_data'
                WHEN avg_annual_income < 20000        THEN 'low'
                WHEN avg_annual_income < 50000        THEN 'lower_mid'
                WHEN avg_annual_income < 80000        THEN 'upper_mid'
                ELSE                                       'high'
            END AS income_bracket,

            avg_annual_income,
            most_recent_employer_size,
            total_credentials,
            total_programs_completed,
            total_benefit_claims
        FROM prod.users u
        LEFT JOIN prod.dim_user_age a
            ON u.user_id = a.user_id
        LEFT JOIN prod.dim_region r
            ON u.region_code = r.region_code

        -- Average annual real income (sum of quarterly / years active)
        LEFT JOIN (
            SELECT
                user_id,
                ROUND(SUM(income_amount_real) / NULLIF(COUNT(DISTINCT year), 0), 2) AS avg_annual_income
            FROM prod.income_quarterly
            GROUP BY user_id
        ) inc ON u.user_id = inc.user_id

        -- Most recent employer size
        LEFT JOIN (
            SELECT DISTINCT ON (user_id)
                user_id,
                employer_size AS most_recent_employer_size
            FROM prod.income_quarterly
            WHERE employer_size IS NOT NULL
            ORDER BY user_id, year DESC, quarter DESC
        ) emp ON u.user_id = emp.user_id

        -- Credential count
        LEFT JOIN (
            SELECT user_id, COUNT(*) AS total_credentials
            FROM stage.credential_history
            GROUP BY user_id
        ) cred ON u.user_id = cred.user_id

        -- Programs completed
        LEFT JOIN (
            SELECT user_id, COUNT(*) AS total_programs_completed
            FROM stage.program_completion
            WHERE pass_flag = 1
            GROUP BY user_id
        ) prog ON u.user_id = prog.user_id

        -- Benefit claims
        LEFT JOIN (
            SELECT user_id, COUNT(*) AS total_benefit_claims
            FROM stage.benefit_claims
            GROUP BY user_id
        ) ben ON u.user_id = ben.user_id
    """)
    count = con.execute("SELECT COUNT(*) FROM prod.user_features").fetchone()[0]
    con.close()
    log.info("prod.user_features: %d rows", count)
    return count
