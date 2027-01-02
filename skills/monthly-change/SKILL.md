---
name: monthly-change
description: Compute month-over-month or period-over-period change correctly. Use whenever an answer compares months or quarters, or describes a trend.
---
# Monthly change

1. Order months by date, never by label.
2. Leave out an incomplete latest month, or label it "partial".
3. Dollars and counts: sum DF by month, then take the change with the helper below.
4. Rates and averages: get each month's figure from metric_by, and compute the change from those, not from DF.
5. Print every figure you will quote. Do no arithmetic in the answer text.

```python
def month_change(df, month_col, value_col):
    out = df.groupby(month_col, as_index=False)[value_col].sum().sort_values(month_col)
    out["change"] = out[value_col].diff()
    out["change_pct"] = out[value_col].pct_change() * 100
    return out
```
