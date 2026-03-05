# sql/model_input/

Reference SQL for DAG 4 — Model Input.

These queries are executed by `scripts/model/feature_builder.py`.

## Interaction labelling

Positive interactions (income improved):

```sql
SELECT user_id, to_role_code AS item_id, income_delta AS weight
FROM prod.role_transition_outcomes
WHERE income_delta > 2000
```

Negative interactions (income dropped):

```sql
SELECT user_id, to_role_code AS item_id, ABS(income_delta) AS weight
FROM prod.role_transition_outcomes
WHERE income_delta < -2000
```

The weight is the magnitude of income change. LightFM uses this as a confidence score when building the interaction matrix.

## Item feature matrix — why MODE?

`typical_education` is the most common education level among users who completed a transition into a given role. Education is categorical — median and average don't apply to text values. MODE gives the most frequently observed category:

```sql
SELECT to_role_code,
       MODE() WITHIN GROUP (ORDER BY u.education_level) AS typical_education,
       MEDIAN(post_income) AS median_post_income
FROM prod.role_transition_outcomes o
JOIN prod.users u ON u.user_id = o.user_id
GROUP BY to_role_code
```

## Feature tag format

LightFM expects features as flat lists of `(entity_id, tag_string)` tuples:

```python
user_features = [
    ("U000001", "education_level:bachelor"),
    ("U000001", "age_bucket:35_44"),
    ("U000001", "region_code:R05"),
    ...
]
```

The `build_user_features()` call on the LightFM `Dataset` object converts these into a sparse indicator matrix (5,000 users × ~5,025 feature tags).
