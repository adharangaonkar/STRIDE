# sql/

This directory contains reference SQL files for each pipeline phase.

These files document the SQL logic used by the Python scripts. The actual execution happens through the Python modules in `scripts/`, which build and run SQL dynamically via DuckDB's Python API.

## Subdirectories

| Directory | Corresponding script | DuckDB schema |
|---|---|---|
| `staging/` | `scripts/transform/staging.py` | `stage` |
| `transforms/` | `scripts/transform/dimensions.py`, `transitions.py` | `prod` |
| `model_input/` | `scripts/model/feature_builder.py` | `model_input` |

## staging/

SQL for cleaning and normalizing raw tables:

- `stage_user_profiles.sql` — education enum validation, TRY_CAST birth_year, null-like string handling
- `stage_job_transitions.sql` — filter same-role transitions, validate role codes
- `stage_income_records.sql` — CPI inflation multipliers, derive `income_amount_real`
- `stage_program_completion.sql` — derive `completion_duration_days`, null if end < start
- `stage_activity_records.sql`, `stage_credential_history.sql`, etc.

## transforms/

SQL for dimension and fact table construction:

- `load_dim_user_age.sql` — age bucket derivation from birth_year
- `load_dim_region.sql` — region lookup with rural/urban classification
- `load_dim_employer.sql` — employer size and industry classification
- `load_role_transitions.sql` — enriched transition table with role family/category
- `load_role_transition_outcomes.sql` — income_delta using ±365 day windows around transition date

## model_input/

SQL for building model input tables:

- `build_positive_interactions.sql` — `income_delta > 2000`, weight = income_delta
- `build_negative_interactions.sql` — `income_delta < -2000`, weight = ABS(income_delta)
- `build_user_feature_matrix.sql` — user feature tags with NULL filled as 'unknown'
- `build_item_feature_matrix.sql` — role feature tags including MODE(typical_education)