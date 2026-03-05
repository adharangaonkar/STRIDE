# data/processed/

This directory contains the DuckDB database file and exported model input Parquet files.

All files are gitignored.

## Files

| File | Created by | Description |
|---|---|---|
| `stride.duckdb` | `duckdb_config.py` (first import) | Single persistent DuckDB file containing all four schemas |
| `positive_interactions.parquet` | DAG 4 — `export_to_parquet()` | Positive interaction matrix export |
| `negative_interactions.parquet` | DAG 4 — `export_to_parquet()` | Negative interaction matrix export |
| `user_feature_matrix.parquet` | DAG 4 — `export_to_parquet()` | User feature rows for LightFM |
| `item_feature_matrix.parquet` | DAG 4 — `export_to_parquet()` | Item (role) feature rows for LightFM |

## DuckDB Schemas

`stride.duckdb` contains four schemas:

| Schema | Contents |
|---|---|
| `raw` | Views directly over Parquet files in `data/raw/` — no data copied |
| `stage` | Cleaned, normalized tables (nulls handled, types cast, CPI adjustment applied) |
| `prod` | Enriched tables: dimensions, role transitions, income delta, user features |
| `model_input` | Final sparse matrices and interaction tables for LightFM training |

## Connecting

```python
from duckdb_config import get_connection
con = get_connection()
con.execute("SELECT * FROM prod.role_transition_outcomes LIMIT 5").df()
```