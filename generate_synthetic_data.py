"""
generate_synthetic_data.py

One-time script to generate all raw parquet files for the STRIDE pipeline.
Output lands in /data/raw/. ~100,000 users with sparse coverage across tables.
Includes intentional nulls and edge cases for pipeline robustness testing.
"""

import os
import random
import numpy as np
import pandas as pd
from faker import Faker

fake = Faker()
random.seed(42)
np.random.seed(42)

OUTPUT_DIR = "data/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_USERS = 5_000
USER_IDS = [f"U{str(i).zfill(6)}" for i in range(1, NUM_USERS + 1)]

EDUCATION_LEVELS = ["less_than_hs", "high_school", "some_college", "associate", "bachelor", "master", "doctoral"]
REGION_CODES = [f"R{str(i).zfill(2)}" for i in range(1, 21)]  # 20 regions
GENDERS = ["M", "F", "NB", None]
GENDER_WEIGHTS = [0.48, 0.48, 0.03, 0.01]

ROLE_CODES = [f"ROLE{str(i).zfill(3)}" for i in range(1, 101)]  # 100 role codes
FIELD_CODES = [f"FIELD{str(i).zfill(2)}" for i in range(1, 21)]
CREDENTIAL_TYPES = ["certificate", "license", "degree", "badge", "None", None]
ACTIVITY_TYPES = ["job_search", "skills_training", "resume_update", "counseling", "workshop", "online_course"]
CLAIM_CATEGORIES = ["unemployment", "disability", "retraining", "None"]
PROGRAM_IDS = [f"PROG{str(i).zfill(4)}" for i in range(1, 501)]
PROVIDER_IDS = [f"PROV{str(i).zfill(3)}" for i in range(1, 51)]
EMPLOYER_IDS = [f"EMP{str(i).zfill(5)}" for i in range(1, 5001)]

YEARS = list(range(2010, 2025))


def random_nulls(series, null_rate=0.05):
    """Randomly set values to None to simulate sparse coverage."""
    mask = np.random.random(len(series)) < null_rate
    return series.where(~mask, other=None)


# ── 1. user_profiles ─────────────────────────────────────────────────────────

def generate_user_profiles():
    print("Generating user_profiles...")
    birth_years = np.random.randint(1950, 2005, size=NUM_USERS)
    education = np.random.choice(EDUCATION_LEVELS, size=NUM_USERS)
    region = np.random.choice(REGION_CODES, size=NUM_USERS)
    gender = np.random.choice(GENDERS, size=NUM_USERS, p=GENDER_WEIGHTS)

    df = pd.DataFrame({
        "user_id": USER_IDS,
        "birth_year": birth_years,
        "region_code": region,
        "gender": gender,
        "education_level": education,
    })

    # Intentional nulls
    df["gender"] = random_nulls(df["gender"], null_rate=0.03)
    df["education_level"] = random_nulls(df["education_level"], null_rate=0.02)
    # Edge case: a few invalid education strings
    bad_idx = np.random.choice(df.index, size=200, replace=False)
    df.loc[bad_idx, "education_level"] = np.random.choice(["N/A", "nan", "NaT", ""], size=200)

    df.to_parquet(f"{OUTPUT_DIR}/user_profiles.parquet", index=False)
    print(f"  user_profiles: {len(df):,} rows")


# ── 2. activity_records ───────────────────────────────────────────────────────

def generate_activity_records():
    print("Generating activity_records...")
    # Sparse: ~60% of users have at least one record
    active_users = np.random.choice(USER_IDS, size=int(NUM_USERS * 0.6), replace=False)
    # Each active user gets 1–10 records
    records = []
    for uid in active_users:
        n = np.random.randint(1, 11)
        for _ in range(n):
            activity_date = fake.date_between(start_date="-10y", end_date="today")
            records.append({
                "user_id": uid,
                "activity_date": str(activity_date),
                "activity_type": np.random.choice(ACTIVITY_TYPES),
                "duration_days": np.random.choice([None, 1, 3, 7, 14, 30, 60, 90],
                                                   p=[0.05, 0.15, 0.2, 0.2, 0.15, 0.1, 0.1, 0.05]),
            })

    df = pd.DataFrame(records)
    # Edge case: some blank activity_type strings
    bad_idx = np.random.choice(df.index, size=100, replace=False)
    df.loc[bad_idx, "activity_type"] = np.random.choice(["  ", "None", "nan"], size=100)
    df.to_parquet(f"{OUTPUT_DIR}/activity_records.parquet", index=False)
    print(f"  activity_records: {len(df):,} rows")


# ── 3. credential_history ─────────────────────────────────────────────────────

def generate_credential_history():
    print("Generating credential_history...")
    # ~40% of users have credentials
    cred_users = np.random.choice(USER_IDS, size=int(NUM_USERS * 0.4), replace=False)
    records = []
    for uid in cred_users:
        n = np.random.randint(1, 5)
        for _ in range(n):
            completion_date = fake.date_between(start_date="-15y", end_date="today")
            records.append({
                "user_id": uid,
                "credential_type": np.random.choice(CREDENTIAL_TYPES,
                                                     p=[0.3, 0.25, 0.25, 0.1, 0.05, 0.05]),
                "completion_date": str(completion_date),
                "field_code": np.random.choice(FIELD_CODES + [None], p=[1/21]*20 + [1/21]),
            })

    df = pd.DataFrame(records)
    df.to_parquet(f"{OUTPUT_DIR}/credential_history.parquet", index=False)
    print(f"  credential_history: {len(df):,} rows")


# ── 4. program_completion ─────────────────────────────────────────────────────

def generate_program_completion():
    print("Generating program_completion...")
    prog_users = np.random.choice(USER_IDS, size=int(NUM_USERS * 0.35), replace=False)
    records = []
    for uid in prog_users:
        n = np.random.randint(1, 4)
        for _ in range(n):
            start = fake.date_between(start_date="-8y", end_date="-30d")
            # Some end dates before start (edge case)
            offset = np.random.choice([-5, 0, 30, 60, 90, 180, 365], p=[0.01, 0.02, 0.2, 0.3, 0.25, 0.15, 0.07])
            end = pd.Timestamp(start) + pd.Timedelta(days=int(offset))
            records.append({
                "user_id": uid,
                "program_id": np.random.choice(PROGRAM_IDS),
                "start_date": str(start),
                "end_date": str(end.date()),
                "pass_flag": np.random.choice([0, 1, None], p=[0.15, 0.80, 0.05]),
            })

    df = pd.DataFrame(records)
    df.to_parquet(f"{OUTPUT_DIR}/program_completion.parquet", index=False)
    print(f"  program_completion: {len(df):,} rows")


# ── 5. job_transitions ────────────────────────────────────────────────────────

def generate_job_transitions():
    print("Generating job_transitions...")
    # ~50% of users have at least one transition
    trans_users = np.random.choice(USER_IDS, size=int(NUM_USERS * 0.5), replace=False)
    records = []
    for uid in trans_users:
        n = np.random.randint(1, 6)
        for _ in range(n):
            from_role = np.random.choice(ROLE_CODES)
            to_role = np.random.choice(ROLE_CODES)
            transition_date = fake.date_between(start_date="-12y", end_date="today")
            records.append({
                "user_id": uid,
                "from_role_code": from_role,
                "to_role_code": to_role,
                "transition_date": str(transition_date),
                "employer_id": np.random.choice(EMPLOYER_IDS + [None],
                                                 p=[1/5001]*5000 + [1/5001]),
            })

    df = pd.DataFrame(records)
    # Edge case: some rows with same from/to role
    same_idx = np.random.choice(df.index, size=300, replace=False)
    df.loc[same_idx, "to_role_code"] = df.loc[same_idx, "from_role_code"]
    df.to_parquet(f"{OUTPUT_DIR}/job_transitions.parquet", index=False)
    print(f"  job_transitions: {len(df):,} rows")


# ── 6. income_records (one file per year, 2010–2024) ─────────────────────────

def generate_income_records():
    print("Generating income_records (2010–2024)...")
    # ~70% of users appear in income records, sparse across years
    income_users = np.random.choice(USER_IDS, size=int(NUM_USERS * 0.7), replace=False)
    for year in YEARS:
        # Each year: random 40–60% of income_users have a record
        year_users = np.random.choice(income_users,
                                       size=int(len(income_users) * np.random.uniform(0.4, 0.6)),
                                       replace=False)
        records = []
        for uid in year_users:
            n_quarters = np.random.randint(1, 5)
            quarters = np.random.choice([1, 2, 3, 4], size=n_quarters, replace=False)
            for q in quarters:
                # Base income with some noise; occasional zeros/nulls
                income = np.random.choice(
                    [None, 0, np.random.normal(45000 / 4, 12000)],
                    p=[0.02, 0.03, 0.95]
                )
                if income is not None and income != 0:
                    income = max(0, round(float(income), 2))
                records.append({
                    "user_id": uid,
                    "year": year,
                    "quarter": int(q),
                    "employer_id": np.random.choice(EMPLOYER_IDS),
                    "income_amount": income,
                })
        df = pd.DataFrame(records)
        df.to_parquet(f"{OUTPUT_DIR}/income_records_{year}.parquet", index=False)
        print(f"  income_records_{year}: {len(df):,} rows")


# ── 7. benefit_claims ─────────────────────────────────────────────────────────

def generate_benefit_claims():
    print("Generating benefit_claims...")
    claim_users = np.random.choice(USER_IDS, size=int(NUM_USERS * 0.25), replace=False)
    records = []
    for uid in claim_users:
        n = np.random.randint(1, 4)
        for _ in range(n):
            start = fake.date_between(start_date="-10y", end_date="-7d")
            duration = np.random.choice([4, 8, 12, 16, 26, 52], p=[0.15, 0.2, 0.25, 0.2, 0.15, 0.05])
            end = pd.Timestamp(start) + pd.Timedelta(weeks=int(duration))
            weekly_benefit = np.random.choice(
                [None, round(np.random.uniform(100, 800), 2)],
                p=[0.03, 0.97]
            )
            records.append({
                "user_id": uid,
                "claim_start": str(start),
                "claim_end": str(end.date()),
                "claim_category": np.random.choice(CLAIM_CATEGORIES, p=[0.6, 0.15, 0.2, 0.05]),
                "weekly_benefit": weekly_benefit,
            })

    df = pd.DataFrame(records)
    df.to_parquet(f"{OUTPUT_DIR}/benefit_claims.parquet", index=False)
    print(f"  benefit_claims: {len(df):,} rows")


# ── 8. training_programs ──────────────────────────────────────────────────────

def generate_training_programs():
    print("Generating training_programs...")
    train_users = np.random.choice(USER_IDS, size=int(NUM_USERS * 0.3), replace=False)
    records = []
    for uid in train_users:
        n = np.random.randint(1, 4)
        for _ in range(n):
            start = fake.date_between(start_date="-8y", end_date="-14d")
            records.append({
                "user_id": uid,
                "program_id": np.random.choice(PROGRAM_IDS),
                "provider_id": np.random.choice(PROVIDER_IDS + [None],
                                                  p=[1/51]*50 + [1/51]),
                "start_date": str(start),
                "completion_flag": np.random.choice([0, 1, None], p=[0.2, 0.75, 0.05]),
            })

    df = pd.DataFrame(records)
    # Edge case: some blank provider_id strings
    bad_idx = np.random.choice(df.index, size=150, replace=False)
    df.loc[bad_idx, "provider_id"] = np.random.choice(["NaN", "None", ""], size=150)
    df.to_parquet(f"{OUTPUT_DIR}/training_programs.parquet", index=False)
    print(f"  training_programs: {len(df):,} rows")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Generating synthetic data for {NUM_USERS:,} users...\n")
    generate_user_profiles()
    generate_activity_records()
    generate_credential_history()
    generate_program_completion()
    generate_job_transitions()
    generate_income_records()
    generate_benefit_claims()
    generate_training_programs()
    print("\nDone. All parquet files written to data/raw/")
