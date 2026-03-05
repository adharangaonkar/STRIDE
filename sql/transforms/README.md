# sql/transforms/

Reference SQL for DAG 3 — Transform.

These queries are executed by `scripts/transform/dimensions.py` and `scripts/transform/transitions.py`.

## income_delta computation

The core training signal. For every role transition, we compute the average income in a ±365 day window around the transition date:

```sql
WITH pre_income AS (
    SELECT t.transition_id,
           AVG(i.income_amount_real) AS avg_pre_income
    FROM prod.role_transitions t
    JOIN stage.income_records i ON i.user_id = t.user_id
    WHERE MAKE_DATE(i.year, i.quarter * 3, 1)
          BETWEEN t.transition_date - INTERVAL '365 days'
              AND t.transition_date
    GROUP BY t.transition_id
),
post_income AS (
    SELECT t.transition_id,
           AVG(i.income_amount_real) AS avg_post_income
    FROM prod.role_transitions t
    JOIN stage.income_records i ON i.user_id = t.user_id
    WHERE MAKE_DATE(i.year, i.quarter * 3, 1)
          BETWEEN t.transition_date
              AND t.transition_date + INTERVAL '365 days'
    GROUP BY t.transition_id
)
SELECT t.*,
       post.avg_post_income - pre.avg_pre_income AS income_delta
FROM prod.role_transitions t
INNER JOIN pre_income pre  ON pre.transition_id  = t.transition_id
INNER JOIN post_income post ON post.transition_id = t.transition_id
```

The INNER JOIN means only transitions with income data in **both** windows are kept.

## MAKE_DATE

`MAKE_DATE(year, month, day)` constructs a date from integer components. Used here to convert `(year, quarter)` pairs into a date that can be compared against `transition_date`:

- Quarter 1 → month 3 (March)
- Quarter 2 → month 6 (June)
- Quarter 3 → month 9 (September)
- Quarter 4 → month 12 (December)