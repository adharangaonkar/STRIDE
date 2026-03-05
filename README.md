# STRIDE — Skills & Transition Recommendation Engine

STRIDE is a career transition recommendation system built on synthetic workforce data. It uses a dual [LightFM](https://making.lyst.com/lightfm/docs/home.html) model — one for positive outcomes, one for negative — to recommend role transitions that are likely to increase a user's income while actively avoiding transitions that historically lead to wage drops.

The full data pipeline runs through [Apache Airflow](https://airflow.apache.org/) DAGs, with all data stored and transformed in [DuckDB](https://duckdb.org/) — a fast, embedded columnar database that reads directly from [Parquet](https://parquet.apache.org/) files.

---

## Architecture Overview

```mermaid
flowchart TD
    A[Raw Parquet Files\ndata/raw/] -->|DAG 1 — Ingest| B[DuckDB: raw schema\nViews over parquet files]
    B -->|DAG 2 — Stage| C[DuckDB: stage schema\nCleaned & normalized tables]
    C -->|DAG 3 — Transform| D[DuckDB: prod schema\nDimensions & transitions]
    D -->|DAG 4 — Model Input| E[DuckDB: model_input schema\nSparse matrices & interactions]
    E -->|DAG 5 — Train| F[LightFM Models\nmodels/artifacts/]
    F --> G[Recommendations\nTop-10 roles per user]
```

All data lives in a **single persistent DuckDB file**: `data/processed/stride.duckdb`

---

## Repository Structure

```
STRIDE/
├── dags/                          # Airflow DAGs (one per pipeline phase)
│   ├── dag_01_ingest.py
│   ├── dag_02_stage.py
│   ├── dag_03_transform.py
│   ├── dag_04_model_input.py
│   └── dag_05_train.py
├── scripts/                       # Python modules called by DAGs
│   ├── ingest/
│   │   └── register_views.py
│   ├── transform/
│   │   ├── staging.py
│   │   ├── dimensions.py
│   │   └── transitions.py
│   └── model/
│       ├── feature_builder.py
│       ├── trainer.py
│       └── recommender.py
├── notebooks/                     # Walkthrough notebooks (one per DAG + EDA)
│   ├── eda_raw_data.ipynb
│   ├── run_pipeline.ipynb
│   ├── dag_01_ingest_walkthrough.ipynb
│   ├── dag_02_stage_walkthrough.ipynb
│   ├── dag_03_transform_walkthrough.ipynb
│   ├── dag_04_model_input_walkthrough.ipynb
│   └── dag_05_train_walkthrough.ipynb
├── tests/
│   ├── test_synthetic_data.py
│   ├── test_staging.py
│   ├── test_transitions.py
│   ├── test_model_inputs.py
│   └── test_recommendations.py
├── data/
│   ├── raw/                       # Parquet files (gitignored)
│   └── processed/                 # stride.duckdb (gitignored)
├── models/
│   └── artifacts/                 # Saved model runs (gitignored)
├── images/                        # DAG screenshots
├── logs/                          # Pipeline logs (gitignored)
├── sql/                           # DuckDB SQL reference files
│   ├── staging/
│   ├── transforms/
│   └── model_input/
├── duckdb_config.py               # Central DB connection and schema setup
├── generate_synthetic_data.py     # One-time script to generate raw data
└── requirements.txt
```

---

## Setup

### 1. Install Apache Airflow first (macOS / ARM)

Airflow must be installed separately with its constraint file due to dependency conflicts:

```bash
pip install "apache-airflow==2.9.3" \
  --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.9.3/constraints-3.8.txt"
```

### 2. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate synthetic data (one time only)

```bash
python generate_synthetic_data.py
```

This produces 22 Parquet files in `data/raw/` covering 5,000 synthetic users.

### 4. Run the pipeline

**Option A — Jupyter notebooks (recommended for exploration):**

Open `notebooks/run_pipeline.ipynb` and run all cells. This runs every pipeline step without Airflow.

**Option B — Airflow DAGs:**

```bash
airflow standalone
airflow dags unpause dag_01_ingest dag_02_stage dag_03_transform dag_04_model_input dag_05_train
airflow dags trigger dag_01_ingest
# wait for completion, then trigger each successive DAG
```

---

## Walkthrough Notebooks

Each notebook walks through exactly what its corresponding DAG does, step by step with inline outputs. Run them independently as pipeline runners or for deep inspection.

| Notebook | What it covers |
|---|---|
| `eda_raw_data.ipynb` | Schema inspection, row counts, coverage analysis across all 8 raw tables |
| `run_pipeline.ipynb` | Full end-to-end pipeline runner — all 5 DAGs in one notebook |
| `dag_01_ingest_walkthrough.ipynb` | Registering Parquet files as DuckDB views, schema setup |
| `dag_02_stage_walkthrough.ipynb` | Data cleaning, null handling, CPI inflation adjustment |
| `dag_03_transform_walkthrough.ipynb` | Dimension tables, income delta computation, role transitions |
| `dag_04_model_input_walkthrough.ipynb` | Interaction labelling, sparse matrix construction |
| `dag_05_train_walkthrough.ipynb` | LightFM Dataset, sparse matrices, WARP training, evaluation |

---

## Pipeline Phases

### DAG 1 — Ingest

Registers raw Parquet files as [DuckDB](https://duckdb.org/docs/api/python/overview.html) views in the `raw` schema. No data is copied or transformed — a view is just a pointer to the file on disk.

![DAG 1](images/dag1.png)

**Key tasks:**
- `create_schemas` — ensures all four schemas exist (`raw`, `stage`, `prod`, `model_input`)
- `register_{table}` — one task per raw table, creates `CREATE OR REPLACE VIEW raw.{table} AS SELECT * FROM read_parquet(...)`
- `register_income_records` — unions 15 yearly Parquet files into a single view with `UNION ALL`
- `validate_row_counts` — logs row counts for every raw view as a baseline

**Raw tables registered:**

| View | Rows |
|---|---|
| `raw.user_profiles` | 5,000 |
| `raw.activity_records` | 16,579 |
| `raw.credential_history` | 4,952 |
| `raw.program_completion` | 3,506 |
| `raw.job_transitions` | 7,568 |
| `raw.benefit_claims` | 2,497 |
| `raw.training_programs` | 2,990 |
| `raw.income_records` | 63,646 (15 yearly files) |

---

### DAG 2 — Stage

Reads from `raw` schema views and writes cleaned, normalized tables into the `stage` schema.

![DAG 2](images/dag2.png)

**Key cleaning operations:**
- Null-like strings (`'None'`, `'NaT'`, `'N/A'`, `'nan'`, `''`) treated as `NULL`
- Education levels validated against a fixed enum
- Same-role transitions removed from `job_transitions`
- `completion_duration_days` derived; set to `NULL` if end date precedes start date
- CPI inflation multipliers applied to `income_records` so all income is in **constant 2024 dollars**
- `validate_stage_counts` logs raw vs stage row counts and dropped row counts per table

---

### DAG 3 — Transform

Builds enriched dimension tables and the core `income_delta` signal from the stage schema.

![DAG 3](images/dag3.png)

**Task dependency order:**

```mermaid
flowchart TD
    A[load_base_tables] --> B[load_dim_user_age]
    A --> C[load_dim_region]
    A --> D[load_dim_employer]
    B --> E[load_role_transitions]
    C --> E
    D --> E
    E --> F[load_role_transition_outcomes]
    F --> G[load_income_quarterly_aggregate]
    G --> H[load_user_features_combined]
```

**The income_delta signal:**

`income_delta` is the core training signal for the recommendation model. For every role transition, it measures whether the user's income went up or down.

```
transition_date
      │
  ────┼────────────────────────────────────────────
      │                │                │
  -365 days      transition      +365 days
      │                │                │
  pre_income       (the move)     post_income
  (avg wage here)             (avg wage here)

income_delta = post_income - pre_income
```

- A positive `income_delta` means the transition improved wages
- A negative `income_delta` means the transition hurt wages
- Only transitions with income data in **both** windows are kept (INNER JOIN)

**Key prod tables produced:**

| Table | Description |
|---|---|
| `prod.users` | Master user table with all demographic features |
| `prod.dim_user_age` | Age bucket dimension (under_18, 18_24, 25_34, 35_44, 45_54, 55_64, 65_plus) |
| `prod.dim_region` | 20 regions with rural/urban classification |
| `prod.dim_employer` | Employer size (small/medium/large) and industry |
| `prod.role_transitions` | One row per observed role change per user |
| `prod.role_transition_outcomes` | Transitions joined with `income_delta` |
| `prod.income_quarterly` | One row per user per quarter with employment flag |
| `prod.user_features` | Wide feature table combining all dimensions |

---

### DAG 4 — Model Input

Builds the final sparse matrices for [LightFM](https://making.lyst.com/lightfm/docs/home.html) training in the `model_input` schema.

![DAG 4](images/dag4.png)

**Interaction labelling thresholds:**

| Label | Condition | Weight |
|---|---|---|
| Positive | `income_delta > $2,000` | `income_delta` |
| Negative | `income_delta < -$2,000` | `abs(income_delta)` |

**Feature tags (flat categorical sets):**
- **User features:** `education_level`, `age_bucket`, `region_code`, `income_bracket`, `employer_size`
- **Item features:** `role_family`, `role_category`, `income_bracket` (median post-income for role), `typical_education` (MODE of education among users who completed this transition)

---

### DAG 5 — Train

Trains two [LightFM](https://making.lyst.com/lightfm/docs/home.html) models and saves all artifacts to `models/artifacts/`.

![DAG 5](images/dag5.png)

**Task dependency chain:**

```mermaid
flowchart TD
    A[load_model_inputs] --> B[feature_engineering\nDataset + sparse matrices]
    B --> C[train_positive_model]
    B --> D[train_negative_model]
    C --> E[evaluate_models]
    D --> E
    E --> F[save_artifacts]
    F --> G[generate_sample_recommendations]
```

**Hyperparameters:**

| Parameter | Value |
|---|---|
| `no_components` | 32 |
| `loss` | `warp` |
| `learning_rate` | 0.05 |
| `item_alpha` | 1e-6 |
| `user_alpha` | 1e-6 |
| `max_sampled` | 10 |
| `epochs` | 20 |

**Model results (latest run):**

| Model | AUC Score | Precision@10 |
|---|---|---|
| Positive model | **0.7483** | — |
| Negative model | **0.6816** | — |

**Combined recommendation score:**

```
combined_score = positive_score - 0.5 × negative_score
```

---

## Recommendation Model Design

### Why Two Models?

Rather than a single model, STRIDE trains **two separate LightFM models**:

**Positive model** — trained on transitions where `income_delta > $2,000`
- Learns: which users successfully transition to which roles with better outcomes?
- Used to generate and rank candidate recommendations

**Negative model** — trained on transitions where `income_delta < -$2,000`
- Learns: which transitions historically lead to wage drops for which users?
- Used to penalize recommendations the negative model scores highly

At inference time, both models score the same 100 candidate roles. The combined score rewards high positive scores and penalizes high negative scores, producing more conservative, robust recommendations.

### LightFM and WARP Loss

[LightFM](https://making.lyst.com/lightfm/docs/home.html) learns vector embeddings for users, items (roles), and feature tags jointly. [WARP (Weighted Approximate-Rank Pairwise)](https://making.lyst.com/lightfm/docs/lightfm.html) loss is optimized for ranking — it repeatedly samples random negative items and updates weights until a violating pair is found. This makes it well-suited for recommendation tasks where we care about top-K precision.

---

## Raw Data (Synthetic)

Data is generated by `generate_synthetic_data.py` using [Faker](https://faker.readthedocs.io/) and [numpy](https://numpy.org/). Parameters:

- **5,000 users** with sparse coverage (not every user appears in every table)
- **Income records** split into 15 yearly Parquet files (2010–2024), CPI-adjusted
- Intentional null-like strings, edge case dates, and same-role transitions for pipeline robustness testing

| File | Rows | Key Fields |
|---|---|---|
| `user_profiles.parquet` | 5,000 | user_id, birth_year, region_code, gender, education_level |
| `activity_records.parquet` | ~16,500 | user_id, activity_date, activity_type, duration_days |
| `credential_history.parquet` | ~4,900 | user_id, credential_type, completion_date, field_code |
| `program_completion.parquet` | ~3,500 | user_id, program_id, start_date, end_date, pass_flag |
| `job_transitions.parquet` | ~7,500 | user_id, from_role_code, to_role_code, transition_date |
| `income_records_{year}.parquet` | ~4,000/yr | user_id, year, quarter, employer_id, income_amount |
| `benefit_claims.parquet` | ~2,500 | user_id, claim_start, claim_end, claim_category |
| `training_programs.parquet` | ~3,000 | user_id, program_id, provider_id, start_date |

---

## Key Design Decisions

**Single DuckDB file for all stages** — no separate databases or schemas per environment. All four stages (`raw`, `stage`, `prod`, `model_input`) live in `stride.duckdb`. Views in `raw` point directly at Parquet files on disk — zero copy, zero storage cost.

**Inflation adjustment** — income records span 2010–2024. CPI multipliers convert all values to constant 2024 dollars so comparisons across years are meaningful.

**Dual-model penalty scoring** — a single recommendation model would not distinguish between "this user has never tried this transition" (unknown) and "users like this tried it and got paid less" (known bad). The negative model makes this distinction explicit.

**MODE for `typical_education`** — education is categorical. Median and average don't apply. MODE gives the most common education level among users who successfully completed a given role transition.

**INNER JOIN on income windows** — only transitions with income data in both the pre and post windows contribute to `income_delta`. This keeps the training signal clean at the cost of some coverage.

---

## Tests

```bash
pytest tests/
```

Test files and what they cover:

| File | Coverage |
|---|---|
| `test_synthetic_data.py` | File existence, schemas, row counts, edge cases |
| `test_staging.py` | Education enum validation, no same-role transitions, null-like string handling |
| `test_transitions.py` | Dimension counts, income_delta arithmetic, income brackets |
| `test_model_inputs.py` | Interaction weights, no NULLs in features, class balance, Parquet exports |
| `test_recommendations.py` | Artifact structure, AUC bounds, top-K uniqueness, no seen items in recommendations |

---

## Dependencies

| Package | Purpose |
|---|---|
| [duckdb](https://duckdb.org/docs/api/python/overview.html) | Embedded columnar database, all SQL operations |
| [lightfm](https://making.lyst.com/lightfm/docs/home.html) | Recommendation model training |
| [pandas](https://pandas.pydata.org/) | DataFrame manipulation |
| [numpy](https://numpy.org/) | Numerical operations, sparse matrix construction |
| [scipy](https://scipy.org/) | Sparse matrix format (COO/CSR) |
| [scikit-learn](https://scikit-learn.org/) | Evaluation metrics |
| [pyarrow](https://arrow.apache.org/docs/python/) | Parquet read/write |
| [faker](https://faker.readthedocs.io/) | Synthetic data generation |
| [apache-airflow](https://airflow.apache.org/) | Pipeline orchestration (install separately) |
| [pytest](https://docs.pytest.org/) | Test framework |
| [jupyter](https://jupyter.org/) | Walkthrough notebooks |