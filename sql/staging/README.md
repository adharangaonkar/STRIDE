# sql/staging/

Reference SQL for DAG 2 — Stage.

These queries are executed by `scripts/transform/staging.py` via the DuckDB Python API. Each file corresponds to one staging function.

## Null-like string handling

All staging queries use a consistent pattern to handle null-like strings left over from synthetic data generation:

```sql
CASE
    WHEN col IS NULL OR TRIM(col) IN ('None', 'NaT', 'N/A', 'nan', 'NaN', '')
    THEN NULL
    ELSE TRIM(col)
END AS col
```

## CPI inflation adjustment (income_records)

Income records span 2010–2024. A CPI multiplier is applied to convert each year's income to constant 2024 dollars:

```sql
income_amount * CASE year
    WHEN 2010 THEN 1.40
    WHEN 2011 THEN 1.35
    ...
    WHEN 2024 THEN 1.00
END AS income_amount_real
```

This makes `income_delta` comparisons meaningful across years.